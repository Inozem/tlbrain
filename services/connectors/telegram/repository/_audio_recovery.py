"""Fenced, source-specific recovery for interrupted Telegram audio previews."""

from __future__ import annotations

from datetime import datetime
from datetime import timedelta
import hashlib
import secrets
from typing import Any, Mapping

from google.cloud import firestore

from core.integrations.firestore.outbox import (
    OUTBOX_COLLECTION, OutboxTargetKind, prepare_outbox_record_in_transaction,
    write_prepared_outbox_record,
)
from services.connectors.telegram.audio_formats import normalize_audio_extension
from services.connectors.telegram.repository._audio_preview import (
    AUDIO_LEASE_CHECKS,
    _check_id, _processing, _slot_ref, _source_refs, _stage_ref, _text_checkpoint_state,
    audio_source_operation_id,
)
from services.connectors.telegram.repository._common import (
    NOTIFICATIONS, SESSIONS, _aware, _document_ref, _identifier, _integer,
)


AUDIO_RECOVERY_REQUESTS = "telegram_audio_recovery_requests"
AUDIO_RECOVERY_CONTROLS = "telegram_audio_recovery_controls"
AUDIO_RECOVERY_FORWARD_TASKS = "telegram_audio_recovery_forward_tasks"


def _stable_id(prefix: str, *parts: Any) -> str:
    raw = "\0".join(str(part) for part in parts).encode("utf-8")
    return prefix + hashlib.sha256(raw).hexdigest()


def _request_token() -> str:
    return secrets.token_urlsafe(18)


def _source_position(draft: Mapping[str, Any], source_id: int) -> tuple[int, int]:
    ids = draft.get("ordered_message_ids")
    if not isinstance(ids, list) or source_id not in ids:
        return 1, 1
    return ids.index(source_id) + 1, len(ids)


def _source_time(source: Mapping[str, Any]) -> str:
    value = source.get("original_date")
    if not isinstance(value, datetime):
        return "unknown time"
    try:
        return _aware(value, "original_date").strftime("%Y-%m-%d %H:%M UTC")
    except ValueError:
        return "unknown time"


def _numbered_retry_binding_is_current(
    draft: Mapping[str, Any], *, context_id: str, draft_id: str,
) -> bool:
    binding = draft.get("numbered_retry_preview_requirement")
    return bool(
        isinstance(binding, Mapping)
        and binding.get("context_id") == context_id
        and binding.get("draft_id") == draft_id
        and binding.get("manifest_digest") == draft.get("manifest_digest")
        and binding.get("ordered_message_ids") == draft.get("ordered_message_ids")
        and binding.get("save_intent_id") == draft.get("immutable_save_intent_id")
        and binding.get("retry_operation_id") == draft.get("active_save_operation_id")
        and binding.get("state") in {"awaiting_preview", "ready"}
    )


def _numbered_retry_absence_projection(source: Mapping[str, Any]) -> dict[str, Any]:
    """Treat a known legacy empty sentinel as absent without mutating source data."""
    projection = dict(source)
    epoch = projection.get("input_epoch", 1)
    if type(epoch) is not int or epoch < 1:
        epoch = 1
    if projection.get("input_epoch") is None:
        projection["input_epoch"] = epoch
    if (projection.get("transcription_text") == ""
            and projection.get("transcription_ref") is None
            and projection.get("transcription_state") in {None, "pending", "failed"}):
        projection["transcription_text"] = None
    return projection


def _lease_deadlines(data: Mapping[str, Any]) -> tuple[datetime, datetime] | None:
    expiry, rpc_deadline = data.get("lease_expires_at"), data.get("rpc_deadline_at")
    if not isinstance(expiry, datetime) or not isinstance(rpc_deadline, datetime):
        return None
    try:
        expiry = _aware(expiry, "lease_expires_at")
        rpc_deadline = _aware(rpc_deadline, "rpc_deadline_at")
    except ValueError:
        return None
    if rpc_deadline < expiry:
        return None
    return expiry, rpc_deadline


def _source_link(chat_id: Any, source_id: int) -> str | None:
    if type(chat_id) is not int or chat_id >= 0:
        return None
    value = str(abs(chat_id))
    if value.startswith("100") and len(value) > 3:
        return f"https://t.me/c/{value[3:]}/{source_id}"
    return None


def _safe_failure_reason(source: Mapping[str, Any]) -> str:
    processing = _processing(source)
    reason = processing.get("safe_failure_reason")
    if reason in {"audio input validation", "audio download", "transcription service"}:
        return reason
    failure = processing.get("safe_failure")
    failure = failure if isinstance(failure, Mapping) else {}
    stage = failure.get("stage")
    return {
        "download": "audio download",
        "audio_download": "audio download",
        "input": "audio input validation",
        "validate_audio": "audio input validation",
        "transcribe": "transcription",
    }.get(stage, "audio processing")


def _prompt(kind: str, *, dialog: int, source_id: int, time_label: str,
            position: int, count: int, link: str | None,
            reason: str = "audio processing") -> tuple[str, str]:
    if kind == "awaiting_resend":
        button = "Resend audio"
        body = (
            "Audio processing was interrupted before the transcript was saved. "
            "Press Resend audio to retry the original message. If it is unavailable, "
            "send the audio again as a reply to this request. Its original time and "
            "position will be preserved."
        )
    else:
        button = "Retry transcription"
        body = (f"The {reason} failed. Press Retry transcription to try the original "
                "message again.")
    reference = f"Dialog #{dialog}; audio {time_label}; message {source_id}; position {position} of {count}."
    if link:
        reference += f" Original audio: {link}"
    fallback = f"{reference} The original message is unavailable; reply with suitable audio to retry."
    if kind == "retry_transcription":
        fallback += f" The {reason} failed."
    return f"{body}\n\n{reference}", fallback


def _notification_markup(token: str, button: str) -> dict[str, Any]:
    return {"inline_keyboard": [[{
        "text": button, "callback_data": f"ar:{token}",
    }]]}


def _recovery_callback_button(markup: Any, token: str, label: str) -> bool:
    if not isinstance(markup, Mapping):
        return False
    keyboard = markup.get("inline_keyboard")
    if not isinstance(keyboard, list):
        return False
    expected_data = f"ar:{token}"
    return any(
        isinstance(button, Mapping)
        and button.get("callback_data") == expected_data
        and button.get("text") == label
        for row in keyboard if isinstance(row, list) for button in row
    )


class _TelegramAudioRecoveryMixin:
    """Own transactional lease-check recovery and durable request prompts."""

    def get_audio_lease_check(self, outbox_id: str) -> dict[str, Any] | None:
        outbox_id = _identifier(outbox_id, "outbox_id")
        snapshot = self.client.collection(AUDIO_LEASE_CHECKS).document(outbox_id).get()
        return snapshot.to_dict() if snapshot.exists else None

    def _request_outbox_ids(self, request_id: Any) -> tuple[str, ...]:
        if not isinstance(request_id, str):
            return ()
        snapshot = self.client.collection(AUDIO_RECOVERY_REQUESTS).document(request_id).get()
        row = snapshot.to_dict() or {} if snapshot.exists else {}
        outbox_id = row.get("notification_outbox_id")
        return (outbox_id,) if isinstance(outbox_id, str) else ()

    def audio_recovery_request_outbox_ids(self, request_id: str) -> tuple[str, ...]:
        """Public bounded lookup used to repair the request's same outbox task."""
        return self._request_outbox_ids(_identifier(request_id, "request_id"))

    def accept_audio_recovery_reply(
        self, update_id: int, *, chat_id: int, user_id: int,
        thread_id: int | None, reply_to_message_id: int,
        message: Mapping[str, Any] | None, transport_timestamp: int | None,
        now: datetime,
    ) -> dict[str, Any]:
        """Bind one manual audio reply to its confirmed recovery prompt and source."""
        update_id = _integer(update_id, "update_id")
        chat_id = _integer(chat_id, "chat_id", minimum=1)
        user_id = _integer(user_id, "user_id", minimum=1)
        reply_to_message_id = _integer(reply_to_message_id, "reply_to_message_id", minimum=1)
        if thread_id is not None:
            thread_id = _integer(thread_id, "thread_id", minimum=1)
        now = _aware(now, "now")

        # Telegram message IDs are unique within a chat, including across
        # forum topics. Resolve one delivered prompt ledger row, then bind its
        # exact request ID. A topic mismatch is consumed and rejected below.
        notifications = list(
            self.client.collection(NOTIFICATIONS)
            .where("chat_id", "==", chat_id)
            .where("message_id", "==", reply_to_message_id)
            .where("state", "==", "delivered")
            .limit(2)
            .stream()
        )
        recovery_notifications = [
            snapshot for snapshot in notifications
            if isinstance((snapshot.to_dict() or {}).get("audio_recovery_request_id"), str)
        ]
        if not recovery_notifications:
            return {"matched": False, "accepted": False}
        if len(recovery_notifications) != 1:
            return {"matched": True, "accepted": False}
        notification_snapshot = recovery_notifications[0]
        prompt_notification = notification_snapshot.to_dict() or {}
        request_id = prompt_notification.get("audio_recovery_request_id")
        if not isinstance(request_id, str) or not request_id:
            return {"matched": True, "accepted": False}
        request_ref = self.client.collection(AUDIO_RECOVERY_REQUESTS).document(request_id)
        request_snapshot = request_ref.get()
        candidate = request_snapshot.to_dict() or {} if request_snapshot.exists else {}
        context_id, draft_id, source_id = (
            candidate.get("context_id"), candidate.get("draft_id"), candidate.get("source_id"),
        )
        if (not isinstance(context_id, str) or not isinstance(draft_id, str)
                or type(source_id) is not int or source_id < 1
                or candidate.get("request_id") != request_id):
            return {"matched": True, "accepted": False}
        context_ref = self.client.collection(SESSIONS).document(context_id)
        draft_ref, source_ref = _source_refs(self.client, context_id, draft_id, source_id)
        notification_id = notification_snapshot.id
        notification_ref = self.client.collection(NOTIFICATIONS).document(notification_id)
        carrier: dict[str, Any] | None = None
        if isinstance(message, Mapping):
            file_id = message.get("audio_file_id")
            unique_id = message.get("audio_file_unique_id")
            sent_at = transport_timestamp
            if (type(message.get("message_id")) is int and message["message_id"] > 0
                    and type(sent_at) is int and sent_at > 0
                    and isinstance(file_id, str) and file_id
                    and isinstance(unique_id, str) and unique_id):
                carrier = {
                    "message_id": message["message_id"], "file_id": file_id,
                    "file_unique_id": unique_id, "date": sent_at,
                    "mime_type": message.get("audio_mime_type"),
                    "file_extension": message.get("audio_file_extension"),
                    "file_size": message.get("audio_file_size"),
                    "replace_metadata": True,
                }

        @firestore.transactional
        def _txn(transaction: Any) -> dict[str, Any]:
            request_snap = request_ref.get(transaction=transaction)
            notification_snap = notification_ref.get(transaction=transaction)
            context_snap = context_ref.get(transaction=transaction)
            draft_snap = draft_ref.get(transaction=transaction)
            source_snap = source_ref.get(transaction=transaction)
            if not all(snap.exists for snap in (
                request_snap, notification_snap, context_snap, draft_snap, source_snap,
            )):
                return {"matched": True, "accepted": False}
            request = request_snap.to_dict() or {}
            notification = notification_snap.to_dict() or {}
            context, draft, source = (
                context_snap.to_dict() or {}, draft_snap.to_dict() or {}, source_snap.to_dict() or {},
            )
            binding = request.get("source_binding")
            binding = binding if isinstance(binding, Mapping) else {}
            numbered_retry = draft.get("numbered_retry_preview_requirement")
            numbered_retry = (numbered_retry if isinstance(numbered_retry, Mapping)
                              and numbered_retry.get("context_id") == context_id
                              and numbered_retry.get("draft_id") == draft_id
                              and numbered_retry.get("dialog_number") == draft.get("dialog_number")
                              and numbered_retry.get("ordered_message_ids") == draft.get("ordered_message_ids")
                              and numbered_retry.get("manifest_digest") == draft.get("manifest_digest")
                              and numbered_retry.get("save_intent_id") == draft.get("immutable_save_intent_id")
                              and numbered_retry.get("retry_operation_id") == draft.get("active_save_operation_id")
                              and numbered_retry.get("state") in {"awaiting_preview", "ready"}
                              else None)
            valid_binding = (
                request.get("request_id") == request_id
                and request.get("context_id") == context_id
                and request.get("draft_id") == draft_id
                and request.get("source_id") == source_id
                and request.get("kind") in {"awaiting_resend", "retry_transcription"}
                and notification.get("state") == "delivered"
                and notification.get("message_id") == reply_to_message_id
                and notification.get("chat_id") == chat_id
                and notification.get("thread_id") == thread_id
                and notification.get("context_id") == context_id
                and notification.get("audio_recovery_request_id") == request_id
                and notification_id in {
                    request.get("notification_id"), request.get("manual_notification_id"),
                }
                and notification.get("draft_id", draft_id) == draft_id
                and notification.get("source_id", source_id) == source_id
                and context.get("chat_id") == chat_id
                and context.get("thread_id") == thread_id
                and binding.get("chat_id") == chat_id
                and binding.get("thread_id") == thread_id
                and binding.get("owner_user_id") == user_id
                and draft.get("draft_id") == draft_id
                and draft.get("state") == "collecting"
                and (draft.get("audio_preview_version") == 1 or (
                    numbered_retry is not None
                    and numbered_retry.get("owner_user_id") == user_id
                    and source_id in numbered_retry.get("ordered_message_ids", ())
                ))
                and source.get("message_id") == source_id
                and (source.get("intake_user_id") == user_id or (
                    numbered_retry is not None
                    and numbered_retry.get("owner_user_id") == user_id
                ))
                and source_id in draft.get("ordered_message_ids", ())
            )
            if not valid_binding:
                return {"matched": True, "accepted": False}

            # Webhook retries with a fresh update ID must repair the same source
            # outbox, not create another carrier epoch.
            if (request.get("manual_accepted_carrier_id") is not None
                    and request.get("manual_accepted_carrier_id") == (
                        carrier.get("message_id") if carrier is not None else None
                    )
                    and source.get("latest_input_message_id") == request.get(
                        "manual_accepted_carrier_id")
                    and source.get("input_epoch") == request.get("accepted_epoch")):
                return {"matched": True, "accepted": True, "outbox_id":
                        request.get("source_work_outbox_id"), "request_id": request_id}

            state = request.get("state")
            if state not in {"waiting", "forwarding", "awaiting_manual"} or carrier is None:
                return {"matched": True, "accepted": False}
            current_epoch = request.get("accepted_epoch")
            if type(current_epoch) is not int or current_epoch < 1:
                current_epoch = request.get("input_epoch")
            checkpoint_source = (
                _numbered_retry_absence_projection(source)
                if numbered_retry is not None else dict(source)
            )
            if (type(current_epoch) is not int or current_epoch < 1
                    or source.get("input_epoch") != current_epoch
                    or source.get("audio_recovery_request_id") != request_id
                    or (source.get("transcription_text") not in (None, "")
                        and not (numbered_retry is not None
                                 and source.get("transcription_state") == "failed"))
                    or _text_checkpoint_state(
                        self.client, transaction, checkpoint_source, context_id=context_id,
                        draft_id=draft_id, source_id=source_id, input_epoch=current_epoch,
                    ) != "absent"):
                return {"matched": True, "accepted": False}
            kind = request.get("kind")
            if (kind == "awaiting_resend"
                    and source.get("audio_input_state") != "awaiting_resend"):
                return {"matched": True, "accepted": False}
            local_handoff_waiting = (
                kind == "retry_transcription"
                and state == "awaiting_manual"
                and request.get("local_input_reuse_abandoned") is True
                and source.get("audio_input_state") == "awaiting_resend"
                and source.get("transcription_state") == "pending"
            )
            if (kind == "retry_transcription"
                    and source.get("transcription_state") != "failed"
                    and not local_handoff_waiting):
                return {"matched": True, "accepted": False}

            known_file_unique_id = (
                source.get("latest_input_file_unique_id") or source.get("audio_file_unique_id")
                or (source.get("file_unique_id") if numbered_retry is not None else None)
            )
            known_file_id = (source.get("latest_input_file_id") or source.get("audio_file_id")
                             or (source.get("file_id") if numbered_retry is not None else None))
            correction_requested = (
                request.get("manual_reason") == "known_invalid"
                and request.get("forward_stage") == "known_invalid"
            )
            if correction_requested:
                # A new Telegram file_id can still name the same invalid bytes;
                # only a genuinely different stable identity is a correction.
                invalid_unique_ids = {
                    value for value in (
                        known_file_unique_id, source.get("audio_file_unique_id"),
                    ) if isinstance(value, str) and value
                }
                invalid_file_ids = {
                    value for value in (
                        source.get("latest_input_file_id"), source.get("audio_file_id"),
                    ) if isinstance(value, str) and value
                }
                if (carrier["file_unique_id"] in invalid_unique_ids
                        or carrier["file_id"] in invalid_file_ids):
                    return {"matched": True, "accepted": False}
            elif (isinstance(known_file_unique_id, str) and known_file_unique_id
                  and carrier["file_unique_id"] != known_file_unique_id):
                return {"matched": True, "accepted": False}
            elif not isinstance(known_file_unique_id, str) or not known_file_unique_id:
                if not isinstance(known_file_id, str) or carrier["file_id"] != known_file_id:
                    return {"matched": True, "accepted": False}

            work_id = self._reserve_recovery_source_epoch(
                transaction, request, source_ref, source,
                context_id=context_id, draft_id=draft_id, source_id=source_id,
                previous_epoch=current_epoch, now=now, carrier=carrier,
            )
            request.update({
                "state": "accepted", "manual_accepted_update_id": update_id,
                "manual_accepted_carrier_id": carrier["message_id"],
                "accepted_carrier_id": carrier["message_id"],
                "accepted_epoch": request["accepted_epoch"],
                "source_work_outbox_id": work_id, "updated_at": now,
            })
            # Preserve forward_stage, including an unknown result. The manual
            # carrier resolves input availability, not the earlier RPC outcome.
            transaction.set(request_ref, request)
            return {"matched": True, "accepted": True, "outbox_id": work_id,
                    "request_id": request_id}

        return _txn(self.client.transaction(max_attempts=5))

    def accept_audio_recovery_callback(
        self, update_id: int, *, callback_id: str, control_token: str, user_id: int,
        chat_id: int, thread_id: int | None, message_id: int, bot_id: int | None,
        markup: Any, now: datetime,
    ) -> dict[str, Any]:
        """Bind one visible recovery button to one durable forward action."""
        update_id = _integer(update_id, "update_id")
        user_id = _integer(user_id, "user_id", minimum=1)
        chat_id = _integer(chat_id, "chat_id", minimum=1)
        message_id = _integer(message_id, "message_id", minimum=1)
        if (not isinstance(callback_id, str) or not callback_id or len(callback_id) > 256
                or not isinstance(control_token, str) or not 1 <= len(control_token.encode()) <= 64):
            return {"accepted": False}
        now = _aware(now, "now")
        control_ref = self.client.collection(AUDIO_RECOVERY_CONTROLS).document(control_token)
        control_snap = control_ref.get()
        control = control_snap.to_dict() or {} if control_snap.exists else {}
        request_id = control.get("request_id")
        if not isinstance(request_id, str) or not request_id:
            return {"accepted": False}
        request_ref = self.client.collection(AUDIO_RECOVERY_REQUESTS).document(request_id)
        notification_ref = self.client.collection(NOTIFICATIONS).document(
            control.get("notification_id", "_missing"),
        )
        context_id, draft_id = control.get("context_id"), control.get("draft_id")
        source_id, epoch = control.get("source_id"), control.get("input_epoch")
        if (not isinstance(context_id, str) or not isinstance(draft_id, str)
                or type(source_id) is not int or type(epoch) is not int):
            return {"accepted": False}
        draft_ref, source_ref = _source_refs(self.client, context_id, draft_id, source_id)
        context_ref = self.client.collection(SESSIONS).document(context_id)
        outbox_id = _stable_id("tgaudioforward-", request_id, update_id)

        @firestore.transactional
        def _txn(transaction: Any) -> dict[str, Any]:
            request_snap = request_ref.get(transaction=transaction)
            notification_snap = notification_ref.get(transaction=transaction)
            draft_snap = draft_ref.get(transaction=transaction)
            source_snap = source_ref.get(transaction=transaction)
            context_snap = context_ref.get(transaction=transaction)
            if not all(snap.exists for snap in (
                request_snap, notification_snap, draft_snap, source_snap, context_snap,
            )):
                return {"accepted": False}
            request = request_snap.to_dict() or {}
            notification = notification_snap.to_dict() or {}
            draft, source = draft_snap.to_dict() or {}, source_snap.to_dict() or {}
            context = context_snap.to_dict() or {}
            binding = request.get("source_binding")
            binding = binding if isinstance(binding, Mapping) else {}
            kind = request.get("kind")
            numbered_retry = draft.get("numbered_retry_preview_requirement")
            numbered_retry = (numbered_retry if isinstance(numbered_retry, Mapping)
                              and numbered_retry.get("context_id") == context_id
                              and numbered_retry.get("draft_id") == draft_id
                              and numbered_retry.get("dialog_number") == draft.get("dialog_number")
                              and numbered_retry.get("manifest_digest") == draft.get("manifest_digest")
                              and numbered_retry.get("ordered_message_ids") == draft.get("ordered_message_ids")
                              and numbered_retry.get("save_intent_id") == draft.get("immutable_save_intent_id")
                              and numbered_retry.get("retry_operation_id") == draft.get("active_save_operation_id")
                              and numbered_retry.get("state") in {"awaiting_preview", "ready"}
                              and numbered_retry.get("owner_user_id") == user_id
                              else None)
            expected_button = "Resend audio" if kind == "awaiting_resend" else "Retry transcription"
            valid_markup = _recovery_callback_button(markup, control_token, expected_button)
            confirmed_id = notification.get("message_id")
            sent = notification.get("state") == "delivered" and type(confirmed_id) is int
            send_evidence = notification.get("recovery_send_evidence")
            has_dispatch_evidence = isinstance(send_evidence, list) and any(
                isinstance(entry, Mapping)
                and entry.get("request_id") == request_id
                and isinstance(entry.get("attempt_id"), str)
                and type(entry.get("revision")) is int
                and isinstance(entry.get("dispatched_at"), datetime)
                for entry in send_evidence
            )
            lost_receipt = (
                has_dispatch_evidence and notification.get("message_id") is None
                and notification.get("state") in {
                    "sending", "retry", "delivery_unknown", "failed",
                }
            )
            proof = (
                lost_receipt and bot_id is not None and type(bot_id) is int
                and valid_markup and markup.get("_from_id") == bot_id
                and markup.get("_from_is_bot") is True
            )
            if (request.get("accepted_update_id") == update_id
                    and request.get("callback_id") == callback_id
                    and request.get("control_token") == control_token
                    and request.get("request_id") == request_id
                    and request.get("context_id") == context_id
                    and request.get("draft_id") == draft_id
                    and request.get("source_id") == source_id
                    and request.get("input_epoch") == epoch
                    and request.get("state") in {"forwarding", "accepted", "awaiting_manual"}
                    and request.get("confirmed_notification_message_id") == message_id
                    and binding.get("chat_id") == chat_id
                    and binding.get("thread_id") == thread_id
                    and binding.get("owner_user_id") == user_id
                    and context.get("chat_id") == chat_id
                    and context.get("thread_id") == thread_id
                    and draft.get("draft_id") == draft_id
                    and draft.get("state") == "collecting"
                    and source.get("message_id") == source_id
                    and (source.get("intake_user_id") == user_id
                         or numbered_retry is not None)):
                stage = request.get("forward_stage")
                if (stage in {"reserved", "dispatched"}
                        and source.get("input_epoch") != (
                            request.get("accepted_epoch")
                            if request.get("local_input_reuse_abandoned") is True else epoch
                        )):
                    return {"accepted": False}
                if (stage == "confirmed"
                        and (type(request.get("accepted_epoch")) is not int
                             or source.get("input_epoch") != request.get("accepted_epoch"))):
                    return {"accepted": False}
                repair_id = (
                    request.get("forward_outbox_id") if stage in {"reserved", "dispatched"}
                    else request.get("source_work_outbox_id") if stage == "confirmed"
                    else request.get("manual_notification_outbox_id")
                    if stage in {"unknown", "failed", "known_invalid"} else None
                )
                return {"accepted": isinstance(repair_id, str), "context_id": context_id,
                        "outbox_id": repair_id, "request_id": request_id}
            if (request.get("request_id") != request_id
                    or request.get("control_token") != control_token
                    or request.get("state") != "waiting"
                    or request.get("context_id") != context_id
                    or request.get("draft_id") != draft_id
                    or request.get("source_id") != source_id
                    or request.get("input_epoch") != epoch
                    or notification.get("audio_recovery_request_id") != request_id
                    or notification.get("context_id") != context_id
                    or notification.get("draft_id") != draft_id
                    or notification.get("source_id") != source_id
                    or notification.get("input_epoch") != epoch
                    or binding.get("chat_id") != chat_id
                    or binding.get("thread_id") != thread_id
                    or binding.get("owner_user_id") != user_id
                    or context.get("chat_id") != chat_id
                    or context.get("thread_id") != thread_id
                    or draft.get("draft_id") != draft_id or draft.get("state") != "collecting"
                    or source.get("message_id") != source_id
                    or source.get("input_epoch") != epoch
                    or source_id not in draft.get("ordered_message_ids", ())
                    or (not sent and not proof)
                    or (sent and confirmed_id != message_id)
                    or (proof and markup.get("_message_id") != message_id)
                    or (source.get("intake_user_id") != user_id
                        and numbered_retry is None)):
                return {"accepted": False}
            if type(confirmed_id) is int and confirmed_id != message_id:
                return {"accepted": False}
            if kind == "awaiting_resend":
                if source.get("audio_input_state") != "awaiting_resend":
                    return {"accepted": False}
            elif (kind == "retry_transcription"
                  and (source.get("transcription_state") != "failed"
                       or _text_checkpoint_state(
                           self.client, transaction, source, context_id=context_id,
                           draft_id=draft_id, source_id=source_id, input_epoch=epoch,
                       ) != "absent")):
                return {"accepted": False}
            prepared = prepare_outbox_record_in_transaction(
                self.client, transaction, outbox_id,
                target_kind=OutboxTargetKind.TELEGRAM_DISPATCH, generation=1,
                schedule_at=now, now=now, context_id=context_id,
            )
            request.update({
                "state": "forwarding", "accepted_update_id": update_id,
                "callback_id": callback_id,
                "confirmed_notification_message_id": message_id,
                "forward_stage": "reserved", "forward_outbox_id": outbox_id,
                "updated_at": now,
            })
            if proof and confirmed_id is None:
                notification.update({"message_id": message_id, "delivered_at": now,
                                     "state": "delivered", "delivery_unknown": False,
                                     "unknown_send_outcome": False,
                                     "in_flight_attempt_id": None,
                                     "attempt_expires_at": None,
                                     "last_outcome": "callback_confirmed"})
                request["notification_message_id"] = message_id
                transaction.set(notification_ref, notification)
            transaction.set(request_ref, request)
            transaction.set(
                self.client.collection(AUDIO_RECOVERY_FORWARD_TASKS).document(outbox_id),
                {"outbox_id": outbox_id, "request_id": request_id},
            )
            write_prepared_outbox_record(transaction, prepared)
            return {"accepted": True, "context_id": context_id,
                    "outbox_id": outbox_id, "request_id": request_id}

        return _txn(self.client.transaction(max_attempts=5))

    def get_audio_recovery_forward_task(self, outbox_id: str) -> dict[str, Any] | None:
        outbox_id = _identifier(outbox_id, "outbox_id")
        snap = self.client.collection(AUDIO_RECOVERY_FORWARD_TASKS).document(outbox_id).get()
        return snap.to_dict() if snap.exists else None

    def record_audio_recovery_notification_dispatch(
        self, notification_id: str, *, attempt_id: str, revision: int, now: datetime,
    ) -> bool:
        """Record positive send authority immediately before a recovery prompt RPC."""
        notification_id = _identifier(notification_id, "notification_id")
        attempt_id = _identifier(attempt_id, "attempt_id")
        revision = _integer(revision, "revision", minimum=1)
        now = _aware(now, "now")
        ref = self.client.collection(NOTIFICATIONS).document(notification_id)
        @firestore.transactional
        def _txn(transaction: Any) -> bool:
            snap = ref.get(transaction=transaction)
            if not snap.exists:
                return False
            row = snap.to_dict() or {}
            request_id = row.get("audio_recovery_request_id")
            if (not isinstance(request_id, str) or not request_id
                    or row.get("message_id") is not None
                    or row.get("state") != "sending"
                    or row.get("in_flight_attempt_id") != attempt_id
                    or row.get("attempt_revision") != revision):
                return False
            evidence = row.get("recovery_send_evidence")
            evidence = list(evidence) if isinstance(evidence, list) else []
            evidence = [entry for entry in evidence if not (
                isinstance(entry, Mapping) and entry.get("attempt_id") == attempt_id
            )]
            evidence.append({"request_id": request_id, "attempt_id": attempt_id,
                             "revision": revision, "dispatched_at": now})
            row["recovery_send_evidence"] = evidence[-3:]
            row["recovery_rpc_dispatched_at"] = now
            transaction.set(ref, row)
            return True
        return _txn(self.client.transaction(max_attempts=5))

    def reserve_audio_recovery_local_fallback(
        self, context_id: str, draft_id: str, source_id: int, input_epoch: int, *, now: datetime,
    ) -> str | None:
        """Use the accepted Retry action for one forward if its local bytes vanished."""
        context_id = _identifier(context_id, "context_id")
        draft_id = _identifier(draft_id, "draft_id")
        source_id = _integer(source_id, "source_id", minimum=1)
        input_epoch = _integer(input_epoch, "input_epoch", minimum=1)
        now = _aware(now, "now")
        draft_ref, source_ref = _source_refs(self.client, context_id, draft_id, source_id)

        @firestore.transactional
        def _txn(transaction: Any) -> str | None:
            draft_snap = draft_ref.get(transaction=transaction)
            source_snap = source_ref.get(transaction=transaction)
            if not draft_snap.exists or not source_snap.exists:
                return None
            draft, source = draft_snap.to_dict() or {}, source_snap.to_dict() or {}
            request_id = source.get("audio_recovery_request_id")
            if not isinstance(request_id, str) or not request_id:
                return None
            request_ref = self.client.collection(AUDIO_RECOVERY_REQUESTS).document(request_id)
            request_snap = request_ref.get(transaction=transaction)
            if not request_snap.exists:
                return None
            request = request_snap.to_dict() or {}
            authorization = source.get("audio_local_retry_authorization")
            authorization = authorization if isinstance(authorization, Mapping) else {}
            expected_fallback_id = _stable_id(
                "tgaudioforwardlocal-", request_id, request.get("accepted_update_id"),
            )
            if (request.get("local_input_reuse_abandoned") is True
                    and request.get("state") == "forwarding"
                    and request.get("forward_stage") in {"reserved", "dispatched"}
                    and request.get("forward_outbox_id") == expected_fallback_id
                    and source.get("audio_local_retry_forwarding_request_id") == request_id
                    and source.get("input_epoch") == input_epoch):
                return expected_fallback_id
            if (draft.get("draft_id") != draft_id or draft.get("state") != "collecting"
                    or draft.get("audio_preview_version") != 1
                    or source.get("message_id") != source_id
                    or source.get("input_epoch") != input_epoch
                    or source.get("input_started_epoch") == input_epoch
                    or isinstance(source.get("input_started_at"), datetime)
                    or request.get("request_id") != request_id
                    or request.get("kind") != "retry_transcription"
                    or request.get("state") != "accepted"
                    or request.get("forward_stage") != "confirmed"
                    or request.get("accepted_epoch") != input_epoch
                    or not isinstance(request.get("source_work_outbox_id"), str)
                    or authorization.get("to_epoch") != input_epoch
                    or type(authorization.get("from_epoch")) is not int
                    or authorization.get("from_epoch") >= input_epoch
                    or type(authorization.get("carrier_message_id")) is not int
                    or not isinstance(authorization.get("file_id"), str)
                    or not authorization.get("file_id")
                    or not isinstance(authorization.get("file_unique_id"), str)
                    or not authorization.get("file_unique_id")
                    or authorization.get("carrier_message_id") != (
                        source.get("latest_input_message_id") or source_id
                    )
                    or authorization.get("file_id") != (
                        source.get("latest_input_file_id") or source.get("audio_file_id")
                    )
                    or authorization.get("file_unique_id") != (
                        source.get("latest_input_file_unique_id")
                        or source.get("audio_file_unique_id")
                    )
                    or source_id not in draft.get("ordered_message_ids", ())
                    or _text_checkpoint_state(
                        self.client, transaction, source, context_id=context_id,
                        draft_id=draft_id, source_id=source_id, input_epoch=input_epoch,
                    ) != "absent"):
                return None
            processing = _processing(source)
            slot_id = processing.get("slot_id")
            slot_ref = _slot_ref(self.client, slot_id) if isinstance(slot_id, str) else None
            slot_snap = slot_ref.get(transaction=transaction) if slot_ref is not None else None
            expiry, deadline = processing.get("expires_at"), processing.get("rpc_deadline_at")
            if (processing.get("owner") is not None
                    and ((isinstance(expiry, datetime) and expiry > now)
                         or (isinstance(deadline, datetime) and deadline > now))):
                return None
            slot = slot_snap.to_dict() or {} if slot_snap is not None and slot_snap.exists else {}
            slot_expiry, slot_deadline = slot.get("lease_expires_at"), slot.get("rpc_deadline_at")
            slot_matches_source = bool(
                slot.get("context_id") == context_id
                and slot.get("draft_id") == draft_id
                and slot.get("source_id") == source_id
                and slot.get("input_epoch") == input_epoch
                and processing.get("owner") is not None
                and slot.get("owner") == processing.get("owner")
                and slot.get("fence") == processing.get("fence")
            )
            if (slot_matches_source
                    and ((isinstance(slot_expiry, datetime) and slot_expiry > now)
                         or (isinstance(slot_deadline, datetime) and slot_deadline > now))):
                return None
            update_id = request.get("accepted_update_id")
            if type(update_id) is not int:
                return None
            fallback_outbox_id = _stable_id(
                "tgaudioforwardlocal-", request_id, update_id,
            )
            task_ref = self.client.collection(OUTBOX_COLLECTION).document(fallback_outbox_id)
            metadata_ref = self.client.collection(AUDIO_RECOVERY_FORWARD_TASKS).document(
                fallback_outbox_id,
            )
            task_snap = task_ref.get(transaction=transaction)
            metadata_snap = metadata_ref.get(transaction=transaction)
            if task_snap.exists or metadata_snap.exists:
                return fallback_outbox_id if task_snap.exists and metadata_snap.exists else None
            prepared = prepare_outbox_record_in_transaction(
                self.client, transaction, fallback_outbox_id,
                target_kind=OutboxTargetKind.TELEGRAM_DISPATCH, generation=1,
                schedule_at=now, now=now, context_id=context_id,
            )
            request.update({
                "state": "forwarding", "forward_stage": "reserved",
                "forward_outbox_id": fallback_outbox_id,
                "local_input_reuse_abandoned": True, "updated_at": now,
            })
            processing.update({
                "owner": None, "expires_at": None, "rpc_deadline_at": None,
                "lease_check_outbox_id": None, "active_attempt_id": None,
                "fence": _integer(processing.get("fence", 0), "fence") + 1,
            })
            source["audio_processing"] = processing
            source["audio_local_retry_forwarding_request_id"] = request_id
            transaction.set(request_ref, request)
            transaction.set(source_ref, source)
            if slot_matches_source and slot_ref is not None and slot_snap is not None:
                transaction.set(slot_ref, {"slot_id": slot_id, "released_at": now})
            transaction.set(metadata_ref, {
                "outbox_id": fallback_outbox_id, "request_id": request_id,
            })
            write_prepared_outbox_record(transaction, prepared)
            return fallback_outbox_id

        return _txn(self.client.transaction(max_attempts=5))

    def _prepare_manual_fallback_in_transaction(
        self, transaction: Any, request: dict[str, Any], *, reason: str, now: datetime,
    ) -> str:
        """Create or reuse the one durable manual-input notification for a request."""
        request_id = request["request_id"]
        context_id = request["context_id"]
        context_ref = self.client.collection(SESSIONS).document(context_id)
        context_snap = context_ref.get(transaction=transaction)
        context = context_snap.to_dict() or {} if context_snap.exists else {}
        local_source_ref = None
        local_source = None
        if request.get("local_input_reuse_abandoned") is True:
            local_source_ref = _source_refs(
                self.client, context_id, request["draft_id"], request["source_id"],
            )[1]
            local_source_snap = local_source_ref.get(transaction=transaction)
            local_source = local_source_snap.to_dict() or {} if local_source_snap.exists else None
        binding = request.get("source_binding")
        binding = binding if isinstance(binding, Mapping) else {}
        bodies = {
            "unavailable": (
                "Telegram could not access the original audio. Please send the audio again "
                "as a reply to this request. Its original time and position will be preserved."
            ),
            "unconfirmed": (
                "Telegram could not confirm whether the original audio was forwarded. "
                "Please send the audio again as a reply to this request. Its original time "
                "and position will be preserved."
            ),
            "known_invalid": (
                "This audio could not be used. Please send suitable audio as a reply to this "
                "request. Its original time and position will be preserved."
            ),
        }
        body = bodies.get(reason, bodies["unconfirmed"])
        notification_id = _stable_id("tgaudiorecoverymanual-", request_id, reason)
        outbox_id = _stable_id("tgaudiorecoverymanualtask-", request_id, reason)
        notification_ref = self.client.collection(NOTIFICATIONS).document(notification_id)
        existing = notification_ref.get(transaction=transaction)
        row = self.prepare_notification_in_transaction(
            notification_id, context_id=context_id, kind="error", body=body, now=now,
            dialog_number=request.get("dialog_number"), context_data=context,
            existing_data=existing.to_dict() or {} if existing.exists else None,
        )
        prepared = prepare_outbox_record_in_transaction(
            self.client, transaction, outbox_id,
            target_kind=OutboxTargetKind.TELEGRAM_DISPATCH, generation=1,
            schedule_at=now, now=now, context_id=context_id,
            notification_id=notification_id,
        )
        if not existing.exists:
            row.update({
                "audio_recovery_request_id": request_id,
                "audio_recovery_kind": request.get("kind"),
                "recovery_reply_to_message_id": request.get("confirmed_notification_message_id"),
                "recovery_fallback_body": (
                    f"{body} Reply with suitable audio to continue recovery."
                ),
                "recovery_reply_target_missing": False,
                "recovery_source_binding": dict(binding),
            })
            transaction.set(notification_ref, row)
        if (local_source_ref is not None and isinstance(local_source, dict)
                and local_source.get("input_epoch") == request.get("accepted_epoch")):
            processing = _processing(local_source)
            processing.update({
                "stage": "awaiting_resend", "owner": None, "expires_at": None,
                "rpc_deadline_at": None, "lease_check_outbox_id": None,
                "active_attempt_id": None,
                "fence": _integer(processing.get("fence", 0), "fence") + 1,
            })
            local_source.update({
                "audio_input_state": "awaiting_resend",
                "audio_processing": processing,
            })
            local_source.pop("audio_local_retry_authorization", None)
            local_source.pop("audio_local_retry_forwarding_request_id", None)
            transaction.set(local_source_ref, local_source)
        write_prepared_outbox_record(transaction, prepared)
        request.update({"state": "awaiting_manual", "manual_fallback": True,
                        "manual_reason": reason, "manual_notification_id": notification_id,
                        "manual_notification_outbox_id": outbox_id})
        return outbox_id

    def begin_audio_recovery_forward(
        self, request_id: str, outbox_id: str, *, now: datetime,
    ) -> dict[str, Any]:
        """Validate and claim the only forward RPC for the accepted callback task."""
        request_id = _identifier(request_id, "request_id")
        outbox_id = _identifier(outbox_id, "outbox_id")
        now = _aware(now, "now")
        request_ref = self.client.collection(AUDIO_RECOVERY_REQUESTS).document(request_id)
        forward_meta_ref = self.client.collection(AUDIO_RECOVERY_FORWARD_TASKS).document(outbox_id)
        task_ref = self.client.collection(OUTBOX_COLLECTION).document(outbox_id)

        @firestore.transactional
        def _txn(transaction: Any) -> dict[str, Any]:
            request_snap = request_ref.get(transaction=transaction)
            metadata_snap = forward_meta_ref.get(transaction=transaction)
            task_snap = task_ref.get(transaction=transaction)
            if not request_snap.exists or not metadata_snap.exists or not task_snap.exists:
                return {"status": "stale"}
            request = request_snap.to_dict() or {}
            metadata = metadata_snap.to_dict() or {}
            task = task_snap.to_dict() or {}
            update_id = request.get("accepted_update_id")
            expected_outbox_ids = (
                {_stable_id("tgaudioforward-", request_id, update_id)}
                if type(update_id) is int else set()
            )
            if request.get("local_input_reuse_abandoned") is True and type(update_id) is int:
                expected_outbox_ids.add(
                    _stable_id("tgaudioforwardlocal-", request_id, update_id),
                )
            context_id, draft_id = request.get("context_id"), request.get("draft_id")
            source_id, epoch = request.get("source_id"), request.get("input_epoch")
            active_epoch = (request.get("accepted_epoch")
                            if request.get("local_input_reuse_abandoned") is True else epoch)
            if (request.get("request_id") != request_id
                    or request.get("kind") not in {"awaiting_resend", "retry_transcription"}
                    or request.get("state") not in {"forwarding", "accepted", "awaiting_manual"}
                    or request.get("forward_outbox_id") != outbox_id
                    or outbox_id not in expected_outbox_ids
                    or metadata != {"outbox_id": outbox_id, "request_id": request_id}
                    or task.get("outbox_id") != outbox_id
                    or task.get("target_kind") != OutboxTargetKind.TELEGRAM_DISPATCH.value
                    or task.get("generation") != 1 or task.get("context_id") != context_id
                    or task.get("operation_id") is not None
                    or task.get("notification_id") is not None
                    or not isinstance(context_id, str) or not isinstance(draft_id, str)
                    or type(source_id) is not int or type(epoch) is not int
                    or type(active_epoch) is not int):
                return {"status": "stale"}
            stage = request.get("forward_stage")
            if stage == "confirmed":
                if (request.get("state") != "accepted"
                        or type(request.get("accepted_epoch")) is not int
                        or type(source_id) is not int or type(epoch) is not int):
                    return {"status": "stale"}
                return {"status": "confirmed", "request": request,
                        "outbox_id": request.get("source_work_outbox_id")}
            if stage in {"unknown", "failed", "known_invalid"}:
                if request.get("state") != "awaiting_manual":
                    return {"status": "stale"}
                return {"status": stage, "request": request,
                        "outbox_id": request.get("manual_notification_outbox_id")}
            draft_ref, source_ref = _source_refs(self.client, context_id, draft_id, source_id)
            draft_snap = draft_ref.get(transaction=transaction)
            source_snap = source_ref.get(transaction=transaction)
            if not draft_snap.exists or not source_snap.exists:
                return {"status": "stale"}
            draft, source = draft_snap.to_dict() or {}, source_snap.to_dict() or {}
            numbered_retry = _numbered_retry_binding_is_current(
                draft, context_id=context_id, draft_id=draft_id,
            )
            numbered_binding = draft.get("numbered_retry_preview_requirement")
            numbered_request_bound = bool(
                numbered_retry and isinstance(numbered_binding, Mapping)
                and (request_id in numbered_binding.get("recovery_request_ids", ())
                     or request_id == numbered_binding.get("recovery_request_id"))
            )
            checkpoint_source = (
                _numbered_retry_absence_projection(source)
                if numbered_request_bound else source
            )
            if (request.get("state") != "forwarding"
                    or draft.get("draft_id") != draft_id
                    or (draft.get("state") != "collecting" and not numbered_request_bound)
                    or (draft.get("audio_preview_version") != 1 and not numbered_request_bound)
                    or (numbered_request_bound and numbered_binding.get("owner_user_id")
                        != request.get("source_binding", {}).get("owner_user_id"))
                    or source.get("message_id") != source_id
                    or source.get("input_epoch") != active_epoch
                    or (request.get("local_input_reuse_abandoned") is True
                        and source.get("audio_local_retry_forwarding_request_id") != request_id)
                    or source_id not in draft.get("ordered_message_ids", ())
                    or (request.get("kind") == "awaiting_resend"
                        and source.get("audio_input_state") != "awaiting_resend")
                    or (request.get("kind") == "retry_transcription"
                        and request.get("local_input_reuse_abandoned") is not True
                        and source.get("transcription_state") != "failed")
                    or _text_checkpoint_state(
                        self.client, transaction, checkpoint_source, context_id=context_id,
                        draft_id=draft_id, source_id=source_id, input_epoch=active_epoch,
                    ) != "absent"):
                return {"status": "stale"}
            if stage == "dispatched":
                deadline = request.get("forward_deadline_at")
                if not isinstance(deadline, datetime) or deadline > now:
                    return {"status": "in_flight"}
                manual_outbox = self._prepare_manual_fallback_in_transaction(
                    transaction, request, reason="unconfirmed", now=now,
                )
                request.update({"forward_stage": "unknown", "forward_settled_at": now,
                                "updated_at": now})
                transaction.set(request_ref, request)
                return {"status": "unknown", "request": request,
                        "outbox_id": manual_outbox}
            if stage != "reserved":
                return {"status": "stale"}
            request.update({
                "forward_stage": "dispatched", "forward_started_at": now,
                "forward_deadline_at": now + timedelta(seconds=180),
                "forward_dispatch_evidence": {
                    "outbox_id": outbox_id,
                    "attempt_id": _stable_id("tgaudioforwardattempt-", request_id, outbox_id),
                    "dispatched_at": now,
                },
                "updated_at": now,
            })
            transaction.set(request_ref, request)
            return {"status": "dispatch", "request": request}

        return _txn(self.client.transaction(max_attempts=5))

    def settle_audio_recovery_forward(
        self, request_id: str, *, outcome: str, carrier: Mapping[str, Any] | None,
        now: datetime,
    ) -> dict[str, Any]:
        """Persist a forward result once and enqueue source work for its new epoch."""
        if outcome not in {"confirmed", "local", "failed", "unknown", "known_invalid"}:
            raise ValueError("forward outcome is invalid")
        if outcome == "confirmed" and not isinstance(carrier, Mapping):
            outcome = "failed"
        request_id = _identifier(request_id, "request_id")
        now = _aware(now, "now")
        request_ref = self.client.collection(AUDIO_RECOVERY_REQUESTS).document(request_id)
        request_snapshot = request_ref.get()
        request = request_snapshot.to_dict() or {} if request_snapshot.exists else {}
        context_id, draft_id, source_id = (
            request.get("context_id"), request.get("draft_id"), request.get("source_id"),
        )
        if (not isinstance(context_id, str) or not isinstance(draft_id, str)
                or type(source_id) is not int):
            return {"status": "stale"}
        epoch = request.get("input_epoch")
        if type(epoch) is not int:
            return {"status": "stale"}
        draft_ref, source_ref = _source_refs(self.client, context_id, draft_id, source_id)
        @firestore.transactional
        def _txn(transaction: Any) -> dict[str, Any]:
            request_snap = request_ref.get(transaction=transaction)
            draft_snap = draft_ref.get(transaction=transaction)
            source_snap = source_ref.get(transaction=transaction)
            if not request_snap.exists or not draft_snap.exists or not source_snap.exists:
                return {"status": "stale"}
            request_row = request_snap.to_dict() or {}
            draft, source = draft_snap.to_dict() or {}, source_snap.to_dict() or {}
            numbered_retry = _numbered_retry_binding_is_current(
                draft, context_id=context_id, draft_id=draft_id,
            )
            numbered_binding = draft.get("numbered_retry_preview_requirement")
            numbered_request_bound = bool(
                numbered_retry and isinstance(numbered_binding, Mapping)
                and (request_id in numbered_binding.get("recovery_request_ids", ())
                     or request_id == numbered_binding.get("recovery_request_id"))
            )
            stage = request_row.get("forward_stage")
            active_epoch = (request_row.get("accepted_epoch")
                            if request_row.get("local_input_reuse_abandoned") is True
                            else epoch)
            if stage not in {"dispatched", "unknown"}:
                return {"status": request_row.get("forward_stage", "stale")}
            if (request_row.get("kind") not in {"awaiting_resend", "retry_transcription"}
                    or (stage == "dispatched" and request_row.get("state") != "forwarding")
                    or (stage == "unknown" and request_row.get("state") != "awaiting_manual")):
                return {"status": "stale"}
            dispatch_evidence = request_row.get("forward_dispatch_evidence")
            if (not isinstance(dispatch_evidence, Mapping)
                    or dispatch_evidence.get("outbox_id") != request_row.get("forward_outbox_id")
                    or not isinstance(dispatch_evidence.get("attempt_id"), str)
                    or not isinstance(dispatch_evidence.get("dispatched_at"), datetime)):
                return {"status": "stale"}
            if stage == "unknown" and outcome != "confirmed":
                return {"status": "unknown",
                        "outbox_id": request_row.get("source_work_outbox_id"),
                        "manual_notification_outbox_id": request_row.get(
                            "manual_notification_outbox_id",
                        )}
            checkpoint_source = (
                _numbered_retry_absence_projection(source)
                if numbered_request_bound else source
            )
            if (draft.get("draft_id") != draft_id
                    or (draft.get("state") != "collecting" and not numbered_request_bound)
                    or source.get("message_id") != source_id
                    or source.get("input_epoch") != active_epoch
                    or source_id not in draft.get("ordered_message_ids", ())
                    or (request_row.get("kind") == "awaiting_resend"
                        and source.get("audio_input_state") != "awaiting_resend")
                    or (request_row.get("kind") == "retry_transcription"
                        and request_row.get("local_input_reuse_abandoned") is not True
                        and source.get("transcription_state") != "failed")
                    or _text_checkpoint_state(
                        self.client, transaction, checkpoint_source, context_id=context_id,
                        draft_id=draft_id, source_id=source_id, input_epoch=active_epoch,
                    ) != "absent"):
                return {"status": "stale"}
            request_row.update({"forward_stage": outcome, "forward_settled_at": now,
                                "updated_at": now})
            if outcome == "local":
                work_id = self._reserve_recovery_source_epoch(
                    transaction, request_row, source_ref, source,
                    context_id=context_id, draft_id=draft_id, source_id=source_id,
                    previous_epoch=epoch, now=now, local_reuse=True,
                )
                next_epoch = request_row["accepted_epoch"]
                request_row.update({"state": "accepted", "forward_stage": "confirmed",
                                    "accepted_epoch": next_epoch,
                                    "source_work_outbox_id": work_id,
                                    "local_input_reused": True})
            elif outcome == "confirmed" and isinstance(carrier, Mapping):
                message_id = carrier.get("message_id")
                sent = carrier.get("date")
                media = carrier.get("voice") or carrier.get("audio")
                file_id = media.get("file_id") if isinstance(media, Mapping) else None
                file_unique_id = media.get("file_unique_id") if isinstance(media, Mapping) else None
                expected_unique = (
                    source.get("latest_input_file_unique_id")
                    or source.get("audio_file_unique_id")
                )
                if (type(message_id) is not int or message_id < 1 or type(sent) is not int
                        or sent <= 0 or not isinstance(file_id, str) or not file_id
                        or not isinstance(file_unique_id, str) or not file_unique_id
                        or not isinstance(carrier.get("chat"), Mapping)
                        or carrier["chat"].get("id") != request_row.get("source_binding", {}).get("chat_id")
                        or (carrier.get("message_thread_id") not in (None, 0)
                            and carrier.get("message_thread_id")
                            != request_row.get("source_binding", {}).get("thread_id"))
                        or (isinstance(expected_unique, str) and expected_unique
                            and expected_unique != file_unique_id)):
                    manual_outbox = self._prepare_manual_fallback_in_transaction(
                        transaction, request_row, reason="unavailable", now=now,
                    )
                    request_row.update({"forward_stage": "failed", "forward_settled_at": now})
                    transaction.set(request_ref, request_row)
                    return {"status": "failed", "manual_notification_outbox_id": manual_outbox}
                preserve_epoch = request_row.get("local_input_reuse_abandoned") is True
                next_epoch = active_epoch if preserve_epoch else active_epoch + 1
                work_id = self._reserve_recovery_source_epoch(
                    transaction, request_row, source_ref, source,
                    context_id=context_id, draft_id=draft_id, source_id=source_id,
                    previous_epoch=active_epoch, now=now, carrier={
                        "message_id": message_id, "file_id": file_id,
                        "file_unique_id": file_unique_id, "date": sent,
                        "mime_type": media.get("mime_type") if isinstance(media, Mapping) else None,
                        "file_extension": normalize_audio_extension(
                            media.get("file_name") if isinstance(media, Mapping) else None,
                        ),
                        "file_size": media.get("file_size") if isinstance(media, Mapping) else None,
                    }, preserve_epoch=preserve_epoch,
                )
                request_row.update({"state": "accepted", "accepted_epoch": next_epoch,
                                    "accepted_carrier_id": message_id,
                                    "source_work_outbox_id": work_id})
            elif outcome in {"unknown", "failed", "known_invalid"}:
                reason = ("known_invalid" if outcome == "known_invalid" else
                          "unavailable" if outcome == "failed" else "unconfirmed")
                request_row["forward_stage"] = (
                    "known_invalid" if outcome == "known_invalid" else outcome
                )
                manual_outbox = self._prepare_manual_fallback_in_transaction(
                    transaction, request_row, reason=reason, now=now,
                )
            transaction.set(request_ref, request_row)
            return {"status": request_row["forward_stage"],
                    "outbox_id": request_row.get("source_work_outbox_id"),
                    "manual_notification_outbox_id": request_row.get(
                        "manual_notification_outbox_id",
                    )}
        return _txn(self.client.transaction(max_attempts=5))

    def _reserve_recovery_source_epoch(
        self, transaction: Any, request: dict[str, Any], source_ref: Any,
        source: dict[str, Any], *, context_id: str, draft_id: str, source_id: int,
        previous_epoch: int, now: datetime, carrier: Mapping[str, Any] | None = None,
        local_reuse: bool = False, preserve_epoch: bool = False,
    ) -> str:
        """Reset one logical source to its next input epoch and prepare its task."""
        next_epoch = previous_epoch if preserve_epoch else previous_epoch + 1
        if carrier is not None:
            source.update({
                "latest_input_message_id": carrier["message_id"],
                "latest_input_file_id": carrier["file_id"],
                "latest_input_file_unique_id": carrier["file_unique_id"],
                "latest_input_sent_at": datetime.fromtimestamp(carrier["date"], tz=now.tzinfo),
            })
            metadata_fields = (
                ("mime_type", "latest_input_mime_type"),
                ("file_extension", "latest_input_file_extension"),
                ("file_size", "latest_input_file_size"),
            )
            for carrier_field, source_field in metadata_fields:
                if carrier.get("replace_metadata") or carrier.get(carrier_field) is not None:
                    source[source_field] = carrier.get(carrier_field)
        if local_reuse:
            carrier_message_id = source.get("latest_input_message_id") or source_id
            file_id = source.get("latest_input_file_id") or source.get("audio_file_id")
            file_unique_id = (source.get("latest_input_file_unique_id")
                              or source.get("audio_file_unique_id"))
            if (type(carrier_message_id) is not int or not isinstance(file_id, str)
                    or not file_id or not isinstance(file_unique_id, str) or not file_unique_id):
                raise ValueError("local audio retry authorization is incomplete")
            source["audio_local_retry_authorization"] = {
                "from_epoch": previous_epoch, "to_epoch": next_epoch,
                "carrier_message_id": carrier_message_id,
                "file_id": file_id, "file_unique_id": file_unique_id,
            }
        else:
            source.pop("audio_local_retry_authorization", None)
        source.pop("audio_local_retry_forwarding_request_id", None)
        processing = _processing(source)
        processing.update({
            "stage": "pending", "owner": None, "expires_at": None,
            "rpc_deadline_at": None, "lease_check_outbox_id": None,
            "active_attempt_id": None,
        })
        source.update({
            "input_epoch": next_epoch, "input_started_epoch": None,
            "input_started_at": None, "audio_input_state": "pending",
            "transcription_state": "pending", "transcription_text": None,
            "transcription_ref": None, "transcription_response_manifest": None,
            "transcription_delivery_outbox_id": None,
            "audio_recovery_request_id": (
                request.get("request_id") if local_reuse else None
            ),
            "audio_processing": processing,
        })
        operation_id = audio_source_operation_id(context_id, draft_id, source_id, next_epoch)
        outbox_id = (
            "tg-preview-source-" + _stable_id("local-fallback-", request["request_id"], next_epoch)
            if preserve_epoch else
            "tg-preview-source-" + operation_id.removeprefix("tgaudio-")
        )
        prepared = prepare_outbox_record_in_transaction(
            self.client, transaction, outbox_id,
            target_kind=OutboxTargetKind.TELEGRAM_DISPATCH, generation=next_epoch,
            schedule_at=now, now=now, context_id=context_id, operation_id=operation_id,
        )
        write_prepared_outbox_record(transaction, prepared)
        transaction.set(source_ref, source)
        request["accepted_epoch"] = next_epoch
        request["source_work_outbox_id"] = outbox_id
        return outbox_id

    def _schedule_successor_check(
        self, transaction: Any, *, outbox_id: str, context_id: str,
        draft_id: str, source_id: int, epoch: int, owner: str, fence: int,
        slot_id: str, expiry: datetime, rpc_deadline: datetime, due_at: datetime,
        now: datetime,
    ) -> str | None:
        """Create/replay one deadline successor without changing its predecessor."""
        successor_of = outbox_id
        successor_id = _stable_id(
            "tgaudiocheck-next-", successor_of, due_at.isoformat(),
        )
        prepared = prepare_outbox_record_in_transaction(
            self.client, transaction, successor_id,
            target_kind=OutboxTargetKind.TELEGRAM_DISPATCH, generation=1,
            schedule_at=due_at, now=now, context_id=context_id,
        )
        successor_ref = self.client.collection(AUDIO_LEASE_CHECKS).document(successor_id)
        successor = {
            "outbox_id": successor_id, "context_id": context_id,
            "draft_id": draft_id, "source_id": source_id, "input_epoch": epoch,
            "owner": owner, "fence": fence, "slot_id": slot_id,
            "lease_expires_at": expiry, "rpc_deadline_at": rpc_deadline,
            "successor_of": successor_of, "effective_at": due_at,
        }
        existing = successor_ref.get(transaction=transaction)
        if existing.exists and existing.to_dict() != successor:
            return None
        write_prepared_outbox_record(transaction, prepared)
        if not existing.exists:
            transaction.set(successor_ref, successor)
        return successor_id

    def _reserve_first_download(
        self, transaction: Any, *, source_ref: Any, slot_ref: Any,
        source: dict[str, Any], processing: dict[str, Any], owns_slot: bool,
        context_id: str, draft_id: str, source_id: int, epoch: int,
        owner: str, fence: int, slot_id: str, active_attempt_id: Any,
        now: datetime,
    ) -> str | None:
        """Release only the expired source fence and reserve its same-epoch work."""
        attempt_ref = _stage_ref(
            self.client, context_id, draft_id, source_id, epoch, "transcribe",
        )
        attempt_snapshot = attempt_ref.get(transaction=transaction)
        attempt_data = attempt_snapshot.to_dict() or {} if attempt_snapshot.exists else None
        if active_attempt_id is not None:
            if not isinstance(active_attempt_id, str) or not active_attempt_id:
                return None
            if (not attempt_snapshot.exists
                    or attempt_data.get("state") != "running"
                    or attempt_data.get("in_flight_attempt_id") != active_attempt_id):
                return None
            attempt_data.update({
                "state": "pending", "in_flight_attempt_id": None,
                "retry_not_before": None, "updated_at": now,
            })
        elif (isinstance(attempt_data, Mapping)
              and (attempt_data.get("state") == "running"
                   or attempt_data.get("in_flight_attempt_id") is not None)):
            return None
        restart_id = _stable_id(
            "tgaudiorestart-", context_id, draft_id, source_id, epoch, owner, fence,
        )
        processing.update({"owner": None, "expires_at": None, "rpc_deadline_at": None,
                           "lease_check_outbox_id": None, "active_attempt_id": None})
        source["audio_processing"] = processing
        source["audio_input_state"] = "pending"
        source["audio_recovery_restart"] = {
            "outbox_id": restart_id, "owner": owner,
            "fence": fence, "input_epoch": epoch,
        }
        operation_id = audio_source_operation_id(context_id, draft_id, source_id, epoch)
        prepared = prepare_outbox_record_in_transaction(
            self.client, transaction, restart_id,
            target_kind=OutboxTargetKind.TELEGRAM_DISPATCH, generation=epoch,
            schedule_at=now, now=now, context_id=context_id,
            operation_id=operation_id,
        )
        if active_attempt_id is not None and attempt_data is not None:
            transaction.set(attempt_ref, attempt_data)
        write_prepared_outbox_record(transaction, prepared)
        transaction.set(source_ref, source)
        if owns_slot:
            transaction.set(slot_ref, {"slot_id": slot_id, "released_at": now})
        return restart_id

    def process_audio_lease_check(self, outbox_id: str, *, now: datetime) -> dict[str, Any]:
        """Apply one authenticated named lease check and return its disposition."""
        outbox_id = _identifier(outbox_id, "outbox_id")
        now = _aware(now, "now")
        metadata_ref = self.client.collection(AUDIO_LEASE_CHECKS).document(outbox_id)
        metadata_snapshot = metadata_ref.get()
        metadata = metadata_snapshot.to_dict() or {} if metadata_snapshot.exists else {}
        context_id, draft_id, source_id, epoch = (
            metadata.get("context_id"), metadata.get("draft_id"),
            metadata.get("source_id"), metadata.get("input_epoch"),
        )
        owner, fence, slot_id = metadata.get("owner"), metadata.get("fence"), metadata.get("slot_id")
        metadata_deadlines = _lease_deadlines(metadata)
        if (metadata.get("outbox_id") != outbox_id
                or not all(isinstance(x, str) and x for x in (context_id, draft_id, owner, slot_id))
                or type(source_id) is not int or type(epoch) is not int or type(fence) is not int
                or metadata_deadlines is None):
            return {"status": "invalid"}
        successor_of = metadata.get("successor_of")
        effective_at = metadata.get("effective_at")
        if isinstance(successor_of, str):
            try:
                effective_at = _aware(effective_at, "effective_at")
            except ValueError:
                return {"status": "invalid"}
            if effective_at != max(metadata_deadlines):
                return {"status": "invalid"}
        expected_check_id = (
            _stable_id("tgaudiocheck-next-", successor_of, effective_at.isoformat())
            if isinstance(successor_of, str) and isinstance(effective_at, datetime)
            else _check_id(
                context_id, draft_id, source_id, epoch, fence,
                *metadata_deadlines,
            )
        )
        if outbox_id != expected_check_id:
            return {"status": "invalid"}
        draft_ref, source_ref = _source_refs(self.client, context_id, draft_id, source_id)
        slot_ref = _slot_ref(self.client, slot_id)
        task_ref = self.client.collection(OUTBOX_COLLECTION).document(outbox_id)

        @firestore.transactional
        def _txn(transaction: Any) -> dict[str, Any]:
            task_snap = task_ref.get(transaction=transaction)
            draft_snap = draft_ref.get(transaction=transaction)
            source_snap = source_ref.get(transaction=transaction)
            slot_snap = slot_ref.get(transaction=transaction)
            if not task_snap.exists or not draft_snap.exists or not source_snap.exists:
                return {"status": "stale"}
            task = task_snap.to_dict() or {}
            draft = draft_snap.to_dict() or {}
            source = source_snap.to_dict() or {}
            processing = _processing(source)
            if (task.get("target_kind") != OutboxTargetKind.TELEGRAM_DISPATCH.value
                    or task.get("context_id") != context_id or task.get("operation_id") is not None
                    or task.get("notification_id") is not None or task.get("generation") != 1
                    or task.get("schedule_at") != (
                        effective_at if isinstance(successor_of, str)
                        else metadata_deadlines[0]
                    )
                    or draft.get("draft_id") != draft_id or draft.get("state") != "collecting"
                    or draft.get("audio_preview_version") != 1
                    or source.get("message_id") != source_id or source.get("input_epoch") != epoch
                    or source_id not in draft.get("ordered_message_ids", ())):
                return {"status": "stale"}
            text_state = _text_checkpoint_state(
                self.client, transaction, source, context_id=context_id,
                draft_id=draft_id, source_id=source_id, input_epoch=epoch,
            )
            if text_state == "verified":
                return {"status": "transcript_ready", "context_id": context_id,
                        "draft_id": draft_id}
            if text_state != "absent":
                return {"status": "invalid_checkpoint"}
            if source.get("transcription_state") == "failed" or processing.get("stage") == "failed":
                return {"status": "terminal_failure"}
            if source.get("audio_input_state") == "awaiting_resend":
                request_id = source.get("audio_recovery_request_id")
                request_ref = self.client.collection(AUDIO_RECOVERY_REQUESTS).document(
                    request_id if isinstance(request_id, str) else "_missing",
                )
                request_snap = request_ref.get(transaction=transaction)
                request = request_snap.to_dict() or {} if request_snap.exists else {}
                if (request.get("context_id") != context_id or request.get("draft_id") != draft_id
                        or request.get("source_id") != source_id
                        or request.get("input_epoch") != epoch):
                    return {"status": "stale"}
                return {"status": "awaiting_resend", "request_id": request_id,
                        "outbox_id": request.get("notification_outbox_id")}
            current_owner, current_fence = processing.get("owner"), processing.get("fence")
            expiry, rpc_deadline = processing.get("expires_at"), processing.get("rpc_deadline_at")
            same_owner = current_owner == owner and current_fence == fence
            restart = source.get("audio_recovery_restart")
            if (isinstance(restart, Mapping)
                    and restart.get("owner") == owner and restart.get("fence") == fence
                    and restart.get("input_epoch") == epoch
                    and isinstance(restart.get("outbox_id"), str)):
                return {"status": "restart_download", "outbox_id": restart["outbox_id"]}
            if current_owner and not same_owner:
                return {"status": "stale"}
            if not same_owner:
                return {"status": "stale"}
            if processing.get("slot_id") != slot_id:
                return {"status": "stale"}
            current_deadlines = _lease_deadlines({
                "lease_expires_at": expiry, "rpc_deadline_at": rpc_deadline,
            })
            if current_deadlines is None:
                return {"status": "invalid_deadline"}
            expiry, rpc_deadline = current_deadlines
            safe_slot = {}
            if slot_snap.exists:
                safe_slot = slot_snap.to_dict() or {}
            owns_slot = (
                safe_slot.get("context_id") == context_id
                and safe_slot.get("draft_id") == draft_id
                and safe_slot.get("source_id") == source_id
                and safe_slot.get("input_epoch") == epoch
                and safe_slot.get("owner") == owner
                and safe_slot.get("fence") == fence
            )
            if isinstance(expiry, datetime) and isinstance(rpc_deadline, datetime):
                due_at = max(expiry, rpc_deadline)
                if due_at > now:
                    if not owns_slot:
                        return {"status": "ownership_lost"}
                    successor_parent = processing.get("lease_check_outbox_id") or outbox_id
                    successor_id = self._schedule_successor_check(
                        transaction, outbox_id=successor_parent, context_id=context_id,
                        draft_id=draft_id, source_id=source_id, epoch=epoch,
                        owner=owner, fence=fence, slot_id=slot_id, expiry=expiry,
                        rpc_deadline=rpc_deadline, due_at=due_at, now=now,
                    )
                    if successor_id is None:
                        return {"status": "invalid_successor"}
                    return {"status": "successor", "outbox_id": successor_id}
            started = source.get("input_started_epoch") == epoch and isinstance(
                source.get("input_started_at"), datetime,
            )
            if not started:
                active_attempt_id = processing.get("active_attempt_id")
                restart_id = self._reserve_first_download(
                    transaction, source_ref=source_ref, slot_ref=slot_ref,
                    source=source, processing=processing, owns_slot=owns_slot,
                    context_id=context_id, draft_id=draft_id, source_id=source_id,
                    epoch=epoch, owner=owner, fence=fence, slot_id=slot_id,
                    active_attempt_id=active_attempt_id, now=now,
                )
                if restart_id is None:
                    return {"status": "invalid_attempt"}
                return {"status": "restart_download", "outbox_id": restart_id}
            processing.update({"owner": None, "expires_at": None, "rpc_deadline_at": None,
                               "lease_check_outbox_id": None, "active_attempt_id": None})
            request_id = _stable_id("tgaudiorecovery-", context_id, draft_id, source_id, epoch,
                                    "awaiting_resend")
            request = self._prepare_request_in_transaction(
                transaction, request_id=request_id, kind="awaiting_resend",
                context_id=context_id, draft_id=draft_id, source_id=source_id,
                epoch=epoch, draft=draft, source=source, now=now,
            )
            processing["stage"] = "awaiting_resend"
            source.update({"audio_processing": processing,
                           "audio_input_state": "awaiting_resend",
                           "audio_recovery_request_id": request_id})
            transaction.set(source_ref, source)
            if owns_slot:
                transaction.set(slot_ref, {"slot_id": slot_id, "released_at": now})
            return {"status": "awaiting_resend", "request_id": request_id,
                    "outbox_id": request["notification_outbox_id"]}

        return _txn(self.client.transaction(max_attempts=5))

    def ensure_audio_failure_request(
        self, context_id: str, draft_id: str, source_id: int, epoch: int, *, now: datetime,
    ) -> str | None:
        """Persist one retry-transcription request bound to a failed source epoch."""
        context_id, draft_id = _identifier(context_id, "context_id"), _identifier(draft_id, "draft_id")
        source_id, epoch = _integer(source_id, "source_id", minimum=1), _integer(epoch, "input_epoch", minimum=1)
        now = _aware(now, "now")
        draft_ref, source_ref = _source_refs(self.client, context_id, draft_id, source_id)
        @firestore.transactional
        def _txn(transaction: Any) -> str | None:
            draft_snap = draft_ref.get(transaction=transaction)
            source_snap = source_ref.get(transaction=transaction)
            if not draft_snap.exists or not source_snap.exists:
                return None
            draft, source = draft_snap.to_dict() or {}, source_snap.to_dict() or {}
            if (draft.get("audio_preview_version") != 1 or draft.get("state") != "collecting"
                    or source.get("message_id") != source_id or source.get("input_epoch") != epoch
                    or source.get("transcription_state") != "failed"
                    or _text_checkpoint_state(
                        self.client, transaction, source, context_id=context_id,
                        draft_id=draft_id, source_id=source_id, input_epoch=epoch,
                    ) != "absent"):
                return None
            request_id = _stable_id("tgaudiorecovery-", context_id, draft_id, source_id,
                                    epoch, "retry_transcription")
            self._prepare_request_in_transaction(
                transaction, request_id=request_id, kind="retry_transcription",
                context_id=context_id, draft_id=draft_id, source_id=source_id,
                epoch=epoch, draft=draft, source=source, now=now,
            )
            source["audio_recovery_request_id"] = request_id
            transaction.set(source_ref, source)
            return request_id
        return _txn(self.client.transaction(max_attempts=5))

    def ensure_numbered_retry_resend_request(
        self, context_id: str, draft_id: str, source_id: int, *, owner_user_id: int,
        now: datetime,
    ) -> str | None:
        """Ask the accepted retry actor to resend a failed legacy audio input."""
        context_id = _identifier(context_id, "context_id")
        draft_id = _identifier(draft_id, "draft_id")
        source_id = _integer(source_id, "source_id", minimum=1)
        owner_user_id = _integer(owner_user_id, "owner_user_id", minimum=1)
        now = _aware(now, "now")
        draft_ref, source_ref = _source_refs(self.client, context_id, draft_id, source_id)

        @firestore.transactional
        def _txn(transaction: Any) -> str | None:
            draft_snap = draft_ref.get(transaction=transaction)
            source_snap = source_ref.get(transaction=transaction)
            if not draft_snap.exists or not source_snap.exists:
                return None
            draft, source = draft_snap.to_dict() or {}, source_snap.to_dict() or {}
            requirement = draft.get("numbered_retry_preview_requirement")
            if (not isinstance(requirement, Mapping)
                    or requirement.get("context_id") != context_id
                    or requirement.get("draft_id") != draft_id
                    or requirement.get("dialog_number") != draft.get("dialog_number")
                    or requirement.get("ordered_message_ids") != draft.get("ordered_message_ids")
                    or requirement.get("manifest_digest") != draft.get("manifest_digest")
                    or requirement.get("save_intent_id") != draft.get("immutable_save_intent_id")
                    or requirement.get("retry_operation_id") != draft.get("active_save_operation_id")
                    or requirement.get("owner_user_id") != owner_user_id
                    or requirement.get("state") not in {"awaiting_preview", "ready"}
                    or draft.get("state") not in {"processing", "collecting"}
                    or source.get("message_id") != source_id
                    or source_id not in requirement.get("ordered_message_ids", ())
                    or source.get("transcription_state") not in {None, "pending", "failed"}
                    or not (
                        (isinstance(source.get("audio_mime_type") or source.get("mime_type"), str)
                         and (source.get("audio_mime_type") or source.get("mime_type")).lower().startswith("audio/"))
                        or any(isinstance(source.get(key), str) and source.get(key)
                               for key in ("audio_file_id", "file_id", "file_unique_id",
                                           "audio_file_unique_id"))
                    )):
                return None
            epoch = source.get("input_epoch", 1)
            if epoch is None:
                epoch = 1
            if type(epoch) is not int or epoch < 1:
                return None
            processing = _processing(source)
            expires_at = processing.get("expires_at")
            processing_owner = processing.get("owner")
            if source.get("transcription_state") != "failed" and processing_owner is not None:
                if not isinstance(expires_at, datetime) or expires_at > now:
                    return None
            if (source.get("transcription_state") != "failed"
                    and (source.get("audio_input_state") in {"awaiting_resend", "transcribed"}
                         or processing.get("stage") in {"awaiting_resend", "transcribed"})):
                return None
            # Verify only the absence projection; retain the legacy empty
            # sentinel until an accepted carrier replaces the source input.
            checkpoint_source = _numbered_retry_absence_projection(source)
            if _text_checkpoint_state(
                self.client, transaction, checkpoint_source,
                context_id=context_id, draft_id=draft_id, source_id=source_id,
                input_epoch=epoch,
            ) != "absent":
                return None
            # Legacy receipts can predate source epochs. Establish epoch 1 for
            # this bounded recovery request without changing the audio preview
            # version or replacing the original source identity.
            source["input_epoch"] = epoch
            processing.update({"stage": "awaiting_resend", "owner": None,
                               "expires_at": None, "rpc_deadline_at": None,
                               "lease_check_outbox_id": None, "active_attempt_id": None})
            source.update({"audio_processing": processing,
                           "audio_input_state": "awaiting_resend"})
            request_id = _stable_id(
                "tgaudiorecovery-", context_id, draft_id, source_id, epoch,
                "numbered_retry_resend",
            )
            request_data = self._prepare_request_in_transaction(
                transaction, request_id=request_id, kind="awaiting_resend",
                context_id=context_id, draft_id=draft_id, source_id=source_id,
                epoch=epoch, draft=draft, source=source, now=now,
            )
            source["audio_recovery_request_id"] = request_id
            transaction.set(source_ref, source)
            request_ids = list(requirement.get("recovery_request_ids", ()))
            if request_id not in request_ids:
                request_ids.append(request_id)
            requirement["recovery_request_ids"] = request_ids
            requirement["recovery_request_id"] = request_id
            if isinstance(request_data.get("notification_id"), str):
                requirement["recovery_notification_id"] = request_data["notification_id"]
            draft["numbered_retry_preview_requirement"] = dict(requirement)
            draft["state"] = "collecting"
            draft["updated_at"] = now
            transaction.set(draft_ref, draft)
            return request_id

        return _txn(self.client.transaction(max_attempts=5))

    def _prepare_request_in_transaction(
        self, transaction: Any, *, request_id: str, kind: str, context_id: str,
        draft_id: str, source_id: int, epoch: int, draft: Mapping[str, Any],
        source: Mapping[str, Any], now: datetime,
    ) -> dict[str, Any]:
        request_ref = self.client.collection(AUDIO_RECOVERY_REQUESTS).document(request_id)
        existing_request = request_ref.get(transaction=transaction)
        if existing_request.exists:
            return existing_request.to_dict() or {}
        context_ref = self.client.collection(SESSIONS).document(context_id)
        context_snap = context_ref.get(transaction=transaction)
        if not context_snap.exists:
            raise ValueError("audio recovery context does not exist")
        context = context_snap.to_dict() or {}
        dialog_number = draft.get("dialog_number")
        if type(dialog_number) is not int or dialog_number < 1:
            dialog_number = 1
        position, count = _source_position(draft, source_id)
        time_label = _source_time(source)
        link = _source_link(context.get("chat_id"), source_id)
        body, fallback_body = _prompt(
            kind, dialog=dialog_number, source_id=source_id, time_label=time_label,
            position=position, count=count, link=link,
            reason=_safe_failure_reason(source),
        )
        original_date = source.get("original_date")
        original_chat_id = source.get("source_chat_id")
        original_message_id = source.get("source_message_id")
        thread_id = context.get("thread_id")
        if thread_id == 0:
            thread_id = None
        binding = {
            "context_id": context_id, "draft_id": draft_id, "source_id": source_id,
            "input_epoch": epoch, "original_message_id": (
                original_message_id if type(original_message_id) is int else source_id
            ),
            "bot_chat_message_id": (
                source.get("latest_input_message_id")
                if type(source.get("latest_input_message_id")) is int else source_id
            ),
            "original_source_chat_id": original_chat_id,
            "original_time": original_date, "position": position,
            "position_count": count, "chat_id": context.get("chat_id"),
            "thread_id": thread_id, "reply_to_message_id": source_id,
            "owner_user_id": (
                source.get("intake_user_id")
                if type(source.get("intake_user_id")) is int
                else (draft.get("numbered_retry_preview_requirement") or {}).get("owner_user_id")
            ),
        }
        token = _request_token()
        notification_id = _stable_id("tgaudiorecoverymsg-", request_id)
        outbox_id = _stable_id("tgaudiorecoverytask-", request_id)
        row = self.prepare_notification_in_transaction(
            notification_id, context_id=context_id, kind="error", body=body,
            now=now, dialog_number=dialog_number, context_data=context,
        )
        row.update({
            "draft_id": draft_id, "source_id": source_id, "input_epoch": epoch,
            "reply_markup": _notification_markup(token, "Resend audio" if kind == "awaiting_resend"
                                                 else "Retry transcription"),
            "audio_recovery_request_id": request_id,
            "audio_recovery_kind": kind,
            "recovery_reply_to_message_id": source_id,
            "recovery_fallback_body": fallback_body,
            "recovery_reply_target_missing": False,
            "recovery_source_binding": binding,
        })
        notification_ref = self.client.collection(NOTIFICATIONS).document(notification_id)
        if notification_ref.get(transaction=transaction).exists:
            raise ValueError("audio recovery notification already exists")
        prepared = prepare_outbox_record_in_transaction(
            self.client, transaction, outbox_id,
            target_kind=OutboxTargetKind.TELEGRAM_DISPATCH, generation=1,
            schedule_at=now, now=now, context_id=context_id,
            notification_id=notification_id,
        )
        transaction.set(notification_ref, row)
        write_prepared_outbox_record(transaction, prepared)
        request = {
            "request_id": request_id, "kind": kind, "context_id": context_id,
            "draft_id": draft_id, "source_id": source_id, "input_epoch": epoch,
            "dialog_number": dialog_number,
            "source_binding": binding,
            "failed_generation": epoch if kind == "retry_transcription" else None,
            "failed_processing_fence": (
                _processing(source).get("fence") if kind == "retry_transcription" else None
            ),
            "state": "waiting", "notification_id": notification_id,
            "notification_outbox_id": outbox_id, "control_token": token,
            "created_at": now,
        }
        transaction.set(request_ref, request)
        control_ref = self.client.collection(AUDIO_RECOVERY_CONTROLS).document(token)
        transaction.set(control_ref, {
            "request_id": request_id, "notification_id": notification_id,
            "context_id": context_id, "draft_id": draft_id,
            "source_id": source_id, "input_epoch": epoch,
        })
        return request


__all__ = ["AUDIO_RECOVERY_REQUESTS", "_TelegramAudioRecoveryMixin"]

"""Fenced, source-specific recovery for interrupted Telegram audio previews."""

from __future__ import annotations

from datetime import datetime
import hashlib
import secrets
from typing import Any, Mapping

from google.cloud import firestore

from core.integrations.firestore.outbox import (
    OUTBOX_COLLECTION, OutboxTargetKind, prepare_outbox_record_in_transaction,
    write_prepared_outbox_record,
)
from services.connectors.telegram.repository._audio_preview import (
    AUDIO_LEASE_CHECKS,
    _check_id, _processing, _slot_ref, _source_refs, _stage_ref, _text_checkpoint_state,
    audio_source_operation_id,
)
from services.connectors.telegram.repository._common import (
    NOTIFICATIONS, SESSIONS, _aware, _document_ref, _identifier, _integer,
)


AUDIO_RECOVERY_REQUESTS = "telegram_audio_recovery_requests"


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
            ), "original_source_chat_id": original_chat_id,
            "original_time": original_date, "position": position,
            "position_count": count, "chat_id": context.get("chat_id"),
            "thread_id": thread_id, "reply_to_message_id": source_id,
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
        return request


__all__ = ["AUDIO_RECOVERY_REQUESTS", "_TelegramAudioRecoveryMixin"]

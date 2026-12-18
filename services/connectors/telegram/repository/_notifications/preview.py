"""Preview part creation, reply binding, and retry rounds."""

from __future__ import annotations

from datetime import datetime
import hashlib
import json
from typing import Any, Mapping

from google.cloud import firestore
from core.integrations.firestore.outbox import (
    OutboxTargetKind,
    prepare_outbox_record_in_transaction,
    write_prepared_outbox_record,
)
from services.connectors.telegram.audio_preview import (
    FALLBACK_PREFIX_ALLOWANCE,
    MAX_PREPARED_REPLY_LENGTH,
)
from services.connectors.telegram.repository._common import (
    NOTIFICATIONS,
    NOTIFICATION_MAX_SENDS,
    SESSIONS,
    _document_ref,
    _identifier,
    _integer,
    _aware,
)


_PREVIEW_FALLBACK_PREFIX_LIMIT = FALLBACK_PREFIX_ALLOWANCE - 2


def _preview_retry_eligible(row: Mapping[str, Any], *, old_round: Mapping[str, Any] | None = None) -> bool:
    """Mirror T016's bounded-round gate for deciding whether a card can offer retry."""
    attempts = _integer(row.get("send_attempts_started", 0), "send_attempts_started")
    evidence = row.get("preview_attempt_evidence")
    outcome = row.get("preview_initial_round_terminal_outcome")
    if outcome is None and isinstance(evidence, list) and evidence:
        latest = evidence[-1]
        outcome = latest.get("outcome") if isinstance(latest, Mapping) else None
    if outcome is None:
        outcome = row.get("last_outcome")
    initial_closed = (
        attempts >= NOTIFICATION_MAX_SENDS
        or (row.get("state") in {"failed", "delivery_unknown"} and outcome == "rejected")
    )
    if (row.get("preview_part") is not True or row.get("message_id") is not None
            or row.get("in_flight_attempt_id") is not None or not initial_closed
            or row.get("state") not in {"failed", "delivery_unknown", "retry", "pending"}):
        return False
    if old_round is None:
        return True
    round_attempts = _integer(old_round.get("attempts_started", 0), "preview attempts")
    return bool(
        old_round.get("in_flight_attempt_id") is None
        and (round_attempts >= NOTIFICATION_MAX_SENDS
             or (row.get("state") in {"failed", "delivery_unknown"}
                 and old_round.get("last_outcome") == "rejected"))
    )


def _read_preview_source(
    repository: Any, transaction: Any, *, context_id: str, draft_id: str, source_id: int,
) -> tuple[Mapping[str, Any] | None, Mapping[str, Any] | None, bool | None]:
    """Read one source and verify the canonical manifest against committed text."""
    source_ref = _document_ref(
        repository.client,
        f"{SESSIONS}/{context_id}/drafts/{draft_id}/messages/{source_id}",
    )
    snapshot = source_ref.get(transaction=transaction)
    if not snapshot.exists:
        return None, None, None
    source = snapshot.to_dict() or {}
    state = source.get("transcription_state")
    is_audio = bool(
        source.get("audio_file_id") is not None
        or source.get("latest_input_file_id") is not None
        or source.get("audio_input_state") not in (None, "not_required")
        or state not in (None, "not_required")
    )
    if not is_audio:
        return source, None, False
    if state != "completed" or source.get("audio_input_state") == "awaiting_resend":
        return source, None, True
    epoch = source.get("input_epoch")
    if type(epoch) is not int or epoch < 1:
        return source, None, True
    from services.connectors.telegram.repository._audio_preview import _accepted_audio_carrier
    carrier_id = _accepted_audio_carrier(source)
    if carrier_id is None:
        return source, None, True
    stored_manifest = source.get("transcription_response_manifest")
    if not isinstance(stored_manifest, Mapping):
        return source, None, True
    try:
        from services.connectors.telegram.audio_preview import prepare_transcript_manifest
        from services.connectors.telegram.repository._audio_preview import _read_source_transcript

        transcript = _read_source_transcript(
            repository.client, transaction, source, context_id=context_id,
            draft_id=draft_id, source_id=source_id, input_epoch=epoch,
            require_committed=True,
        )
        canonical = prepare_transcript_manifest(
            transcript, context_id=context_id, draft_id=draft_id,
            source_id=source_id, input_epoch=epoch, accepted_audio_message_id=carrier_id,
            original_time_label=stored_manifest.get("original_time_label"),
        ).to_dict()
    except (LookupError, TypeError, UnicodeError, ValueError):
        return source, None, True
    if dict(stored_manifest) != canonical:
        return source, None, True
    return source, canonical, True


def _read_preview_part(
    repository: Any, transaction: Any, *, context_id: str, draft_id: str,
    context: Mapping[str, Any], source: Mapping[str, Any], manifest: Mapping[str, Any],
    part: Mapping[str, Any],
) -> tuple[Mapping[str, Any], bool]:
    """Verify the delivered ledger row against the exact committed part proof."""
    notification_id = part.get("notification_id")
    source_id, epoch = source.get("message_id"), source.get("input_epoch")
    carrier_id = manifest.get("accepted_audio_message_id")
    number, expected_digest = part.get("part_number"), part.get("body_sha256")
    if (not isinstance(notification_id, str) or type(source_id) is not int
            or type(epoch) is not int or type(number) is not int
            or not isinstance(expected_digest, str) or type(carrier_id) is not int):
        return {}, False
    snapshot = repository.client.collection(NOTIFICATIONS).document(notification_id).get(
        transaction=transaction,
    )
    row = snapshot.to_dict() or {} if snapshot.exists else {}
    body = row.get("body")
    body_digest = hashlib.sha256(body.encode("utf-8")).hexdigest() if isinstance(body, str) else None
    thread_id = context.get("thread_id")
    if thread_id == 0:
        thread_id = None
    exact = bool(
        snapshot.exists and row.get("notification_id") == notification_id
        and row.get("preview_part") is True and row.get("context_id") == context_id
        and row.get("draft_id") == draft_id and row.get("source_id") == source_id
        and row.get("input_epoch") == epoch and row.get("part_number") == number
        and body_digest == expected_digest and row.get("body_sha256") == expected_digest
        and row.get("preview_reply_to_message_id") == carrier_id
        and row.get("chat_id") == context.get("chat_id") and row.get("thread_id") == thread_id
    )
    delivered = bool(
        exact and row.get("state") == "delivered"
        and type(row.get("message_id")) is int and row.get("message_id") > 0
    )
    return (row, delivered) if exact else ({}, False)


def _preview_groups_are_settled(
    repository: Any, transaction: Any, *, context_id: str, draft_id: str,
    context: Mapping[str, Any], just_closed_group_id: str | None,
    just_closed_group: Mapping[str, Any] | None,
) -> bool:
    """Check indexed draft groups by transactional point reads and closure override."""
    if context.get("pending_receipt_groups", 0) != 0:
        return False
    groups = repository.client.collection(SESSIONS).document(context_id).collection(
        "receipt_groups",
    ).where("draft_id", "==", draft_id).stream()
    group_ids = {snapshot.id for snapshot in groups}
    for key in ("latest_receipt_group_id", "open_text_receipt_group_id"):
        value = context.get(key)
        if isinstance(value, str):
            group_ids.add(value)
    media = context.get("open_media_receipt_groups")
    if isinstance(media, Mapping):
        group_ids.update(value for value in media.values() if isinstance(value, str))
    for group_id in group_ids:
        ref = _document_ref(repository.client, f"{SESSIONS}/{context_id}/receipt_groups/{group_id}")
        snapshot = ref.get(transaction=transaction)
        group = snapshot.to_dict() or {} if snapshot.exists else {}
        if group_id == just_closed_group_id and just_closed_group is not None:
            group = dict(just_closed_group)
        if not snapshot.exists:
            return False
        if group.get("draft_id") not in (None, draft_id):
            continue
        if group.get("state") != "closed":
            return False
    return True


def _read_audio_preview_readiness_in_transaction(
    repository: Any, transaction: Any, *, context_id: str, draft_id: str,
    context: Mapping[str, Any], draft: Mapping[str, Any],
    just_closed_group_id: str | None = None,
    just_closed_group: Mapping[str, Any] | None = None,
    allow_numbered_recovery: bool = False,
) -> dict[str, Any]:
    """Verify current ordered audio text, canonical parts, deliveries and groups."""
    recovery = draft.get("numbered_retry_preview_requirement")
    recovery_enabled = bool(
        allow_numbered_recovery and isinstance(recovery, Mapping)
        and recovery.get("context_id") == context_id
        and recovery.get("draft_id") == draft_id
        and recovery.get("manifest_digest") == draft.get("manifest_digest")
        and recovery.get("ordered_message_ids") == draft.get("ordered_message_ids")
        and recovery.get("save_intent_id") == draft.get("immutable_save_intent_id")
        and recovery.get("state") in {"awaiting_preview", "ready"}
    )
    if draft.get("audio_preview_version") != 1 and not recovery_enabled:
        return {"enabled": False, "ready": True, "retry_notification_ids": (),
                "composition_sha256": None}
    raw_ids = draft.get("ordered_message_ids")
    if not isinstance(raw_ids, list) or not raw_ids:
        return {"enabled": True, "ready": False, "retry_notification_ids": (),
                "composition_sha256": None}
    from services.connectors.telegram.source_order import order_message_ids

    ordered_ids = order_message_ids(raw_ids, order_version=draft.get("order_version"))
    sources, expected_parts, retry_ids = [], [], []
    all_ready = True
    for source_id in ordered_ids:
        source, manifest, source_status = _read_preview_source(
            repository, transaction, context_id=context_id, draft_id=draft_id,
            source_id=source_id,
        )
        if source is None:
            all_ready = False
            sources.append([source_id, "missing"])
            continue
        if source_status is False:
            sources.append([source_id, "text"])
            continue
        if manifest is None or source_status is not True:
            all_ready = False
            sources.append([source_id, source.get("input_epoch"), "uncommitted"])
            continue
        part_rows, source_ready = [], True
        for part in manifest["parts"]:
            row, delivered = _read_preview_part(
                repository, transaction, context_id=context_id, draft_id=draft_id,
                context=context, source=source, manifest=manifest, part=part,
            )
            notification_id = part["notification_id"]
            expected_parts.append((notification_id, source_id, source.get("input_epoch"),
                                   part["part_number"], part["body_sha256"]))
            part_rows.append([notification_id, part["part_number"], part["body_sha256"], delivered])
            if not delivered:
                source_ready = False
                if row and _preview_retry_eligible(row):
                    active_action = row.get("preview_authorized_retry_action_id")
                    old_round = None
                    if isinstance(active_action, str):
                        old_ref = repository.client.collection(NOTIFICATIONS).document(
                            notification_id,
                        ).collection("preview_delivery_rounds").document(
                            _preview_retry_action_doc_id(active_action),
                        )
                        old_snapshot = old_ref.get(transaction=transaction)
                        old_round = old_snapshot.to_dict() or {} if old_snapshot.exists else {}
                    if active_action is None or _preview_retry_eligible(row, old_round=old_round):
                        retry_ids.append(notification_id)
        all_ready = all_ready and source_ready
        sources.append([source_id, source.get("input_epoch"), source.get("transcription_digest"), part_rows])
    readiness_context = context
    if recovery_enabled and context.get("pending_receipt_groups", 0) != 0:
        readiness_context = dict(context)
        readiness_context["pending_receipt_groups"] = 0
    groups_ready = _preview_groups_are_settled(
        repository, transaction, context_id=context_id, draft_id=draft_id,
        context=readiness_context, just_closed_group_id=just_closed_group_id,
        just_closed_group=just_closed_group,
    )
    composition = {
        "context_id": context_id, "draft_id": draft_id,
        "ordered_message_ids": ordered_ids, "sources": sources,
        "expected_parts": expected_parts,
    }
    fingerprint = hashlib.sha256(json.dumps(
        composition, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
    ).encode("ascii")).hexdigest()
    return {
        "enabled": True, "ready": bool(all_ready and groups_ready),
        "retry_notification_ids": tuple(dict.fromkeys(retry_ids)) if groups_ready else (),
        "composition_sha256": fingerprint,
    }



def _preview_fallback_prefix(
    *, dialog_number: int, source_id: int, original_time_label: str | None, position: int,
) -> str:
    time_label = " ".join(original_time_label.split()) if isinstance(original_time_label, str) else "unknown time"
    time_label = "".join(char for char in time_label if ord(char) >= 32)[:48] or "unknown time"
    prefix = (f"Dialog #{dialog_number} · Voice #{source_id} · {time_label} · "
              f"Reply unavailable · Position in this preview: {position}")
    if len(prefix) > _PREVIEW_FALLBACK_PREFIX_LIMIT:
        raise ValueError("preview fallback prefix exceeds its prepared allowance")
    return prefix



def _preview_retry_action_doc_id(action_id: str) -> str:
    return hashlib.sha256(action_id.encode("utf-8")).hexdigest()


def _preview_attempt_evidence(
    entries: Any, *, attempt_id: str, outcome: str, message_id: int | None = None,
) -> list[dict[str, Any]]:
    """Update one of the three bounded physical-send records for this round."""
    result = [dict(item) for item in entries if isinstance(item, Mapping)] if isinstance(entries, list) else []
    for item in result:
        if item.get("attempt_id") == attempt_id:
            item["outcome"] = outcome
            if message_id is not None:
                item["message_id"] = message_id
            return result
    if len(result) < NOTIFICATION_MAX_SENDS:
        item = {"attempt_id": attempt_id, "outcome": outcome}
        if message_id is not None:
            item["message_id"] = message_id
        result.append(item)
    return result


def _audio_preview_notification_is_current(
    repository: Any, transaction: Any, notification: Mapping[str, Any],
) -> bool:
    """Recheck immutable transcript, current membership, and native target proof."""
    context_id, draft_id = notification.get("context_id"), notification.get("draft_id")
    source_id, epoch = notification.get("source_id"), notification.get("input_epoch")
    if (not isinstance(context_id, str) or not isinstance(draft_id, str)
            or type(source_id) is not int or type(epoch) is not int):
        return False
    context_ref = _document_ref(repository.client, f"{SESSIONS}/{context_id}")
    draft_ref = _document_ref(repository.client, f"{SESSIONS}/{context_id}/drafts/{draft_id}")
    source_ref = _document_ref(
        repository.client, f"{SESSIONS}/{context_id}/drafts/{draft_id}/messages/{source_id}",
    )
    context_snap = context_ref.get(transaction=transaction)
    draft_snap = draft_ref.get(transaction=transaction)
    source_snap = source_ref.get(transaction=transaction)
    if not all(snapshot.exists for snapshot in (context_snap, draft_snap, source_snap)):
        return False
    context = context_snap.to_dict() or {}
    draft = draft_snap.to_dict() or {}
    source = source_snap.to_dict() or {}
    recovery = draft.get("numbered_retry_preview_requirement")
    numbered_recovery = bool(
        isinstance(recovery, Mapping)
        and recovery.get("context_id") == context_id
        and recovery.get("draft_id") == draft_id
        and recovery.get("manifest_digest") == draft.get("manifest_digest")
        and recovery.get("ordered_message_ids") == draft.get("ordered_message_ids")
        and recovery.get("save_intent_id") == draft.get("immutable_save_intent_id")
        and recovery.get("retry_operation_id") == draft.get("active_save_operation_id")
        and recovery.get("state") in {"awaiting_preview", "ready"}
    )
    manifest = source.get("transcription_response_manifest")
    if not isinstance(manifest, Mapping):
        return False
    from services.connectors.telegram.repository._audio_preview import _accepted_audio_carrier

    carrier_id = _accepted_audio_carrier(source)
    body = notification.get("body")
    if not isinstance(body, str):
        return False
    digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
    parts = manifest.get("parts")
    part = next((item for item in parts if isinstance(item, Mapping)
                 and item.get("notification_id") == notification.get("notification_id")
                 and item.get("part_number") == notification.get("part_number")), None) \
        if isinstance(parts, list) else None
    thread_id = context.get("thread_id")
    if thread_id == 0:
        thread_id = None
    return bool(
        draft.get("draft_id") == draft_id
        and (draft.get("state") == "collecting" or numbered_recovery)
        and (draft.get("audio_preview_version") == 1 or numbered_recovery)
        and isinstance(draft.get("ordered_message_ids"), list)
        and source_id in draft["ordered_message_ids"]
        and source.get("message_id") == source_id
        and source.get("input_epoch") == epoch
        and source.get("transcription_state") == "completed"
        and manifest.get("context_id") == context_id
        and manifest.get("draft_id") == draft_id
        and manifest.get("source_id") == source_id
        and manifest.get("input_epoch") == epoch
        and manifest.get("transcript_sha256") == source.get("transcription_digest")
        and manifest.get("transcript_byte_length") == source.get("transcription_byte_length")
        and manifest.get("accepted_audio_message_id") == carrier_id
        and carrier_id == notification.get("preview_reply_to_message_id")
        and isinstance(part, Mapping)
        and part.get("body_sha256") == digest
        and notification.get("body_sha256") == digest
        and notification.get("chat_id") == context.get("chat_id")
        and notification.get("thread_id") == thread_id
    )


class _NotificationPreviewMixin:
    """Own preview operations for Telegram notifications."""

    def create_audio_preview_part_notification(
        self, *, context_id: str, draft_id: str, source_id: int, input_epoch: int,
        notification_id: str, body: str, part_number: int, preview_position: int,
        now: datetime,
    ) -> dict[str, Any]:
        """Create one Reply notification and its durable delivery outbox row.

        The stable notification ID and body digest must match the committed
        transcript manifest. The first position is frozen on creation and is
        preserved by every idempotent replay, including later draft inserts.
        """
        context_id = _identifier(context_id, "context_id")
        draft_id = _identifier(draft_id, "draft_id")
        source_id = _integer(source_id, "source_id", minimum=1)
        input_epoch = _integer(input_epoch, "input_epoch", minimum=1)
        notification_id = _identifier(notification_id, "notification_id")
        part_number = _integer(part_number, "part_number", minimum=1)
        preview_position = _integer(preview_position, "preview_position", minimum=1)
        now = _aware(now, "now")
        if (not isinstance(body, str) or not body.strip()
                or len(body) > MAX_PREPARED_REPLY_LENGTH):
            raise ValueError("prepared preview body is invalid")
        body_digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
        outbox_id = "tgaudiopart-" + hashlib.sha256(notification_id.encode()).hexdigest()
        context_ref = self.client.collection(SESSIONS).document(context_id)
        draft_ref = context_ref.collection("drafts").document(draft_id)
        source_ref = draft_ref.collection("messages").document(str(source_id))
        notification_ref = self.client.collection(NOTIFICATIONS).document(notification_id)

        @firestore.transactional
        def _txn(transaction: Any) -> dict[str, Any]:
            context_snap = context_ref.get(transaction=transaction)
            draft_snap = draft_ref.get(transaction=transaction)
            source_snap = source_ref.get(transaction=transaction)
            notification_snap = notification_ref.get(transaction=transaction)
            if not all(item.exists for item in (context_snap, draft_snap, source_snap)):
                raise ValueError("preview source is no longer available")
            context = context_snap.to_dict() or {}
            draft = draft_snap.to_dict() or {}
            source = source_snap.to_dict() or {}
            manifest = source.get("transcription_response_manifest")
            from services.connectors.telegram.repository._audio_preview import _accepted_audio_carrier

            accepted_carrier = _accepted_audio_carrier(source)
            parts = manifest.get("parts") if isinstance(manifest, Mapping) else None
            part = next((item for item in parts
                         if isinstance(item, Mapping)
                         and item.get("part_number") == part_number), None) if isinstance(parts, list) else None
            dialog_number = _integer(draft.get("dialog_number"), "dialog_number", minimum=1)
            retry_preview = draft.get("numbered_retry_preview_requirement")
            retry_preview_enabled = bool(
                isinstance(retry_preview, Mapping)
                and retry_preview.get("context_id") == context_id
                and retry_preview.get("draft_id") == draft_id
                and retry_preview.get("dialog_number") == dialog_number
                and retry_preview.get("manifest_digest") == draft.get("manifest_digest")
                and retry_preview.get("ordered_message_ids") == draft.get("ordered_message_ids")
                and retry_preview.get("save_intent_id") == draft.get("immutable_save_intent_id")
                and retry_preview.get("state") == "awaiting_preview"
                and retry_preview.get("retry_operation_id")
                    == draft.get("active_save_operation_id")
            )
            if type(accepted_carrier) is not int or accepted_carrier < 1:
                raise ValueError("preview source accepted carrier is invalid")
            if (draft.get("draft_id") != draft_id
                    or (draft.get("state") != "collecting"
                        and not retry_preview_enabled)
                    or (draft.get("audio_preview_version") != 1
                        and not retry_preview_enabled)
                    or source.get("message_id") != source_id
                    or source.get("input_epoch") != input_epoch
                    or source.get("transcription_state") != "completed"
                    or not isinstance(draft.get("ordered_message_ids"), list)
                    or source_id not in draft["ordered_message_ids"]
                    or not isinstance(part, Mapping)
                    or part.get("notification_id") != notification_id
                    or part.get("body_sha256") != body_digest
                    or manifest.get("context_id") != context_id
                    or manifest.get("draft_id") != draft_id
                    or manifest.get("source_id") != source_id
                    or manifest.get("input_epoch") != input_epoch
                    or manifest.get("transcript_sha256") != source.get("transcription_digest")
                    or manifest.get("transcript_byte_length") != source.get("transcription_byte_length")
                    or manifest.get("accepted_audio_message_id") != accepted_carrier):
                raise ValueError("preview part does not match the committed transcript")
            existing = notification_snap.to_dict() or {} if notification_snap.exists else None
            if existing is not None:
                identity = (existing.get("context_id"), existing.get("draft_id"),
                            existing.get("source_id"), existing.get("input_epoch"),
                            existing.get("part_number"), existing.get("body_sha256"),
                            existing.get("preview_part"),
                            existing.get("preview_reply_to_message_id"), existing.get("body"))
                expected = (context_id, draft_id, source_id, input_epoch,
                            part_number, body_digest, True, accepted_carrier, body)
                if identity != expected:
                    raise ValueError("preview notification ID already belongs to another part")
                return existing

            from services.connectors.telegram.source_order import order_message_ids

            canonical_ids = order_message_ids(
                draft["ordered_message_ids"], order_version=draft.get("order_version"),
            )
            if canonical_ids.index(source_id) + 1 != preview_position:
                raise ValueError("preview position does not match the committed draft snapshot")

            chat_id = context.get("chat_id")
            if type(chat_id) is not int:
                raise ValueError("preview context chat is invalid")
            thread_id = context.get("thread_id")
            if thread_id is not None:
                thread_id = None if thread_id == 0 else _integer(thread_id, "thread_id", minimum=1)
            original_time_label = manifest.get("original_time_label")
            if original_time_label is not None and not isinstance(original_time_label, str):
                raise ValueError("preview original time label is invalid")
            fallback_prefix = _preview_fallback_prefix(
                dialog_number=dialog_number, source_id=source_id,
                original_time_label=original_time_label, position=preview_position,
            )
            row = {
                "notification_id": notification_id, "context_id": context_id,
                "draft_id": draft_id, "source_id": source_id,
                "input_epoch": input_epoch, "kind": "audio_preview",
                "preview_part": True, "part_number": part_number,
                "preview_position": preview_position,
                "preview_reply_to_message_id": accepted_carrier,
                "preview_fallback_prefix": fallback_prefix,
                "body": body, "body_sha256": body_digest,
                "chat_id": chat_id, "thread_id": thread_id,
                "dialog_number": dialog_number,
                "state": "pending", "revision": 1,
                "send_attempts_started": 0, "unknown_send_outcome": False,
                "in_flight_attempt_id": None, "attempt_expires_at": None,
                "last_outcome": None, "retry_not_before": None,
                "terminal_failure": None, "last_error": None,
                "delivered_at": None, "failed_at": None,
                "preview_reply_target_missing": False,
                "delivery_outbox_id": outbox_id,
                "created_at": now, "updated_at": now,
            }
            prepared = prepare_outbox_record_in_transaction(
                self.client, transaction, outbox_id,
                target_kind=OutboxTargetKind.TELEGRAM_DISPATCH,
                generation=input_epoch, schedule_at=now, now=now,
                context_id=context_id, notification_id=notification_id,
            )
            if prepared[3] is False:
                raise ValueError("preview delivery outbox ID belongs to another notification")
            write_prepared_outbox_record(transaction, prepared)
            transaction.set(notification_ref, row)
            return row

        return _txn(self.client.transaction(max_attempts=5))


    def reserve_audio_preview_retry_action_in_transaction(
        self, transaction: Any, *, action_id: str, context_id: str, draft_id: str,
        notification_ids: list[str] | tuple[str, ...], now: datetime,
        control_binding: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Bind an accepted server action to its exact eligible stable part IDs.

        T018 can call this inside the same transaction that validates and accepts
        the card action. Replaying an action is read-only and never resets a round.
        """
        action_id = _identifier(action_id, "action_id")
        context_id = _identifier(context_id, "context_id")
        draft_id = _identifier(draft_id, "draft_id")
        now = _aware(now, "now")
        if (not isinstance(notification_ids, (list, tuple)) or not notification_ids
                or any(not isinstance(item, str) for item in notification_ids)
                or len(set(notification_ids)) != len(notification_ids)):
            raise ValueError("notification_ids must be a nonempty set of unique part IDs")
        notification_ids = tuple(_identifier(item, "notification_id") for item in notification_ids)
        action_ref = self.client.collection("telegram_audio_preview_actions").document(
            _preview_retry_action_doc_id(action_id),
        )
        action_snap = action_ref.get(transaction=transaction)
        expected = {
            "action_id": action_id, "context_id": context_id, "draft_id": draft_id,
            "notification_ids": list(notification_ids), "state": "reserved",
        }
        if control_binding is not None:
            expected["control_binding"] = dict(control_binding)
        if action_snap.exists:
            existing = action_snap.to_dict() or {}
            if any(existing.get(key) != value for key, value in expected.items()):
                raise ValueError("retry action ID is already bound to a different reservation")
            return {**existing, "replayed": True}

        refs = [self.client.collection(NOTIFICATIONS).document(item)
                for item in notification_ids]
        snapshots = [ref.get(transaction=transaction) for ref in refs]
        rows = [snap.to_dict() or {} for snap in snapshots]
        initial_outcomes: list[str | None] = []
        for ref, row in zip(refs, rows):
            initial_attempts = _integer(row.get("send_attempts_started", 0), "send_attempts_started")
            initial_evidence = row.get("preview_attempt_evidence")
            initial_last_outcome = row.get("preview_initial_round_terminal_outcome")
            if initial_last_outcome is None and isinstance(initial_evidence, list) and initial_evidence:
                last_initial = initial_evidence[-1]
                initial_last_outcome = (last_initial.get("outcome")
                                        if isinstance(last_initial, Mapping) else None)
            if initial_last_outcome is None:
                initial_last_outcome = row.get("last_outcome")
            initial_outcomes.append(
                initial_last_outcome if isinstance(initial_last_outcome, str) else None,
            )
            initial_round_closed = (
                initial_attempts >= NOTIFICATION_MAX_SENDS
                or (row.get("state") in {"failed", "delivery_unknown"}
                    and initial_last_outcome == "rejected")
            )
            if (row.get("preview_part") is not True
                    or row.get("context_id") != context_id
                    or row.get("draft_id") != draft_id
                    or row.get("message_id") is not None
                    or row.get("in_flight_attempt_id") is not None
                    or not initial_round_closed
                    or row.get("state") not in {"failed", "delivery_unknown", "retry", "pending"}):
                raise ValueError("retry action contains a part that is not retryable")
            active = row.get("preview_authorized_retry_action_id")
            if active is not None:
                old_round_ref = ref.collection("preview_delivery_rounds").document(
                    _preview_retry_action_doc_id(active),
                )
                old_round_snap = old_round_ref.get(transaction=transaction)
                old_round = old_round_snap.to_dict() or {} if old_round_snap.exists else {}
                old_round_attempts = _integer(old_round.get("attempts_started", 0), "preview attempts")
                old_round_closed = (
                    old_round_attempts >= NOTIFICATION_MAX_SENDS
                    or (row.get("state") in {"failed", "delivery_unknown"}
                        and old_round.get("last_outcome") == "rejected")
                )
                if (not old_round_closed
                        or old_round.get("in_flight_attempt_id") is not None):
                    raise ValueError("preview part already has an active retry action")
        transaction.set(action_ref, {**expected, "created_at": now})
        for ref, row, initial_outcome in zip(refs, rows, initial_outcomes):
            transaction.update(ref, {
                "preview_authorized_retry_action_id": action_id,
                "preview_initial_round_terminal_state": (
                    row.get("preview_initial_round_terminal_state")
                    or (row.get("state") if row.get("state") in {"failed", "delivery_unknown"}
                        else None)
                    or ("delivery_unknown" if row.get("unknown_send_outcome") else "failed")
                ),
                "preview_initial_round_terminal_outcome": (
                    row.get("preview_initial_round_terminal_outcome")
                    or initial_outcome
                ),
                "updated_at": now,
            })
        return {**expected, "created_at": now, "replayed": False}


    def reserve_audio_preview_retry_action(
        self, *, action_id: str, context_id: str, draft_id: str,
        notification_ids: list[str] | tuple[str, ...], now: datetime,
        control_binding: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Standalone wrapper for tests and non-card internal callers."""
        @firestore.transactional
        def _txn(transaction: Any) -> dict[str, Any]:
            return self.reserve_audio_preview_retry_action_in_transaction(
                transaction, action_id=action_id, context_id=context_id,
                draft_id=draft_id, notification_ids=notification_ids, now=now,
                control_binding=control_binding,
            )
        return _txn(self.client.transaction(max_attempts=5))

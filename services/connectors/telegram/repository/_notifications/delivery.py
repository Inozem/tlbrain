"""Delivery reservation and settlement for Telegram notifications."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Mapping

from google.cloud import firestore

from services.connectors.telegram.formatting import delivery_presentation
from services.connectors.telegram.repository._common import (
    NOTIFICATIONS,
    NOTIFICATION_ATTEMPT_LEASE,
    NOTIFICATION_MAX_SENDS,
    SESSIONS,
    _document_ref,
    _identifier,
    _integer,
    _aware,
)
from services.connectors.telegram.repository._notifications.clarification_delivery import (
    _clarification_delivery_binding,
    _fail_clarification_if_current,
    _same_clarification_binding,
    _validated_attempt_clarification_binding,
)
from services.connectors.telegram.repository._notifications.preview import (
    _audio_preview_notification_is_current,
    _preview_attempt_evidence,
    _preview_retry_action_doc_id,
)


@dataclass(slots=True)
class _NotificationAttemptAuthority:
    preview_retry_ref: Any | None = None
    preview_retry: dict[str, Any] | None = None
    clarification_binding: dict[str, Any] | None = None
    clarification_records: Any | None = None


@dataclass(slots=True)
class _NotificationSettlement:
    ref: Any
    data: dict[str, Any]
    stale_revision: bool
    preview_retry_ref: Any | None = None
    preview_retry: dict[str, Any] | None = None
    final_operation: tuple[Any, dict[str, Any]] | None = None
    clarification_records: Any | None = None
    ack_draft_ref: Any | None = None
    ack_draft_snapshot: Any | None = None


def _retry_deadline(now: datetime, delay_seconds: int) -> datetime:
    """Return a retry deadline without overflowing Python's datetime range."""
    try:
        return now + timedelta(seconds=delay_seconds)
    except OverflowError:
        return datetime.max.replace(tzinfo=timezone.utc)


class _NotificationDeliveryMixin:
    """Own delivery operations for Telegram notifications."""

    def _presentation_notification_is_ready_in_transaction(
        self, transaction: Any, notification: Mapping[str, Any],
    ) -> bool:
        """Require an immutable addressed header before reserving a linked send."""
        context_id = notification.get("context_id")
        conversation_id = notification.get("presentation_conversation_id")
        presentation_id = notification.get("presentation_id")
        if (not isinstance(context_id, str) or not isinstance(conversation_id, str)
                or not isinstance(presentation_id, str)):
            return False
        conversation_ref = self._conversation_ref(context_id, conversation_id)
        conversation_snapshot = conversation_ref.get(transaction=transaction)
        header_ref = conversation_ref.collection("presentations").document(presentation_id)
        header_snapshot = header_ref.get(transaction=transaction)
        if not conversation_snapshot.exists or not header_snapshot.exists:
            return False
        header = header_snapshot.to_dict() or {}
        scope = self._presentation_scope(header)
        if (scope["context_id"] != context_id
                or scope["conversation_id"] != conversation_id
                or scope["presentation_id"] != presentation_id
                or scope["producing_operation_id"] != notification.get("operation_id")):
            return False
        manifest = self._read_presentation_manifest_in_transaction(
            transaction, context_id=context_id, conversation_id=conversation_id,
            presentation_id=presentation_id,
        )
        if not isinstance(manifest, Mapping):
            return False
        prepared = manifest.get("notification_refs")
        if not isinstance(prepared, list):
            return False
        refs = [ref for ref in prepared if isinstance(ref, Mapping)
                and ref.get("notification_id") == notification.get("notification_id")
                and ref.get("revision") == notification.get("revision")]
        if len(refs) != 1:
            return False
        chunks, _list_spans = self._presentation_chunk_plan(manifest)
        ref_index = next((index for index, ref in enumerate(prepared)
                          if isinstance(ref, Mapping)
                          and ref.get("notification_id") == notification.get("notification_id")), None)
        return (type(ref_index) is int and ref_index < len(chunks)
                and notification.get("body") == chunks[ref_index])


    def reserve_notification_attempt(
        self, notification_id: str, *, attempt_id: str, now: datetime,
        retry_action_id: str | None = None,
    ) -> dict[str, Any] | None:
        """Reserve one bounded send or edit attempt before contacting Telegram."""
        notification_id = _identifier(notification_id, "notification_id")
        attempt_id = _identifier(attempt_id, "attempt_id")
        if retry_action_id is not None:
            retry_action_id = _identifier(retry_action_id, "retry_action_id")
        now = _aware(now, "now")
        transaction = self.client.transaction(max_attempts=5)
        reserve_in_transaction = firestore.transactional(
            self._reserve_notification_attempt_in_transaction,
        )
        return reserve_in_transaction(
            transaction, notification_id=notification_id, attempt_id=attempt_id,
            retry_action_id=retry_action_id, now=now,
        )


    def _reserve_notification_attempt_in_transaction(
        self, transaction: Any, *, notification_id: str, attempt_id: str,
        retry_action_id: str | None, now: datetime,
    ) -> dict[str, Any] | None:
        """Authorize the current row, recover expired ownership, then reserve it."""
        ref = self.client.collection(NOTIFICATIONS).document(notification_id)
        snap = ref.get(transaction=transaction)
        if not snap.exists:
            return None
        data = snap.to_dict() or {}
        authority = _NotificationAttemptAuthority()
        early_result = self._notification_attempt_early_outcome(
            transaction, ref=ref, data=data, notification_id=notification_id,
            retry_action_id=retry_action_id, now=now, authority=authority,
        )
        if early_result is not None:
            return early_result

        abandoned_send = self._recover_expired_notification_attempt(
            data, retry_action_id=retry_action_id, authority=authority,
        )
        return self._persist_notification_attempt_reservation(
            transaction, ref=ref, data=data, attempt_id=attempt_id,
            retry_action_id=retry_action_id, now=now, abandoned_send=abandoned_send,
            authority=authority,
        )


    def _notification_attempt_early_outcome(
        self, transaction: Any, *, ref: Any, data: dict[str, Any],
        notification_id: str, retry_action_id: str | None, now: datetime,
        authority: _NotificationAttemptAuthority,
    ) -> dict[str, Any] | None:
        """Resolve authorization and retry gates before any reservation writes."""
        if retry_action_id is not None and data.get("preview_part") is not True:
            return {**data, "reserved": False, "state": "stale_retry_action"}
        if (data.get("preview_part") is True and retry_action_id is None
                and data.get("preview_authorized_retry_action_id") is not None
                and data.get("message_id") is None):
            terminal_state = data.get("preview_initial_round_terminal_state")
            if terminal_state not in {"failed", "delivery_unknown"}:
                terminal_state = "delivery_unknown" if data.get("unknown_send_outcome") else "failed"
            return {**data, "reserved": False, "state": terminal_state}
        if data.get("preview_part") is True and data.get("message_id") is not None:
            return {**data, "reserved": False, "state": "delivered"}
        if (data.get("preview_part") is True
                and not _audio_preview_notification_is_current(self, transaction, data)):
            state = "stale_retry_action" if retry_action_id is not None else "failed"
            return {**data, "reserved": False, "state": state}

        if data.get("preview_part") is True and retry_action_id is not None:
            action_ref = self.client.collection("telegram_audio_preview_actions").document(
                _preview_retry_action_doc_id(retry_action_id),
            )
            action_snap = action_ref.get(transaction=transaction)
            action = action_snap.to_dict() or {} if action_snap.exists else {}
            if (not action_snap.exists or action.get("action_id") != retry_action_id
                    or action.get("context_id") != data.get("context_id")
                    or action.get("draft_id") != data.get("draft_id")
                    or notification_id not in action.get("notification_ids", [])
                    or data.get("preview_authorized_retry_action_id") != retry_action_id):
                return {**data, "reserved": False, "state": "stale_retry_action"}
            if data.get("message_id") is not None:
                return {**data, "reserved": False, "state": "delivered"}
            authority.preview_retry_ref = ref.collection("preview_delivery_rounds").document(
                _preview_retry_action_doc_id(retry_action_id),
            )
            preview_retry_snap = authority.preview_retry_ref.get(transaction=transaction)
            authority.preview_retry = (
                preview_retry_snap.to_dict() or {} if preview_retry_snap.exists else {}
            )
            if (data.get("state") in {"failed", "delivery_unknown"}
                    and authority.preview_retry.get("last_outcome") == "rejected"):
                return {**data, "reserved": False, "state": "failed"}
        else:
            authority.preview_retry_ref = None
            authority.preview_retry = None

        if (data.get("presentation_id") is not None
                and data.get("state") not in {"delivered", "failed", "delivery_unknown"}
                and not self._presentation_notification_is_ready_in_transaction(transaction, data)):
            return {**data, "reserved": False, "state": "busy"}
        if data.get("state") in {"delivered", "failed", "delivery_unknown"} and retry_action_id is None:
            return {**data, "reserved": False}
        if data.get("kind") == "clarification":
            verified = _clarification_delivery_binding(self, transaction, data, require_waiting=True)
            if verified is None:
                return {**data, "reserved": False, "state": "superseded"}
            authority.clarification_binding, authority.clarification_records = verified[0], verified
        else:
            authority.clarification_binding = None
            authority.clarification_records = None
        if data.get("kind") == "progress" and data.get("operation_id"):
            operation_ref = self.client.collection("dialog_operations").document(data["operation_id"])
            operation_snap = operation_ref.get(transaction=transaction)
            operation = operation_snap.to_dict() or {} if operation_snap.exists else {}
            if operation.get("final_delivery_state") == "delivered":
                return {**data, "reserved": False, "state": "superseded"}
        if data.get("retry_not_before") and data["retry_not_before"] > now:
            return {**data, "reserved": False,
                    **({"state": "busy"} if retry_action_id is not None else {})}
        inflight = data.get("in_flight_attempt_id")
        expiry = data.get("attempt_expires_at")
        if inflight and isinstance(expiry, datetime) and expiry > now:
            return {**data, "reserved": False}
        return None


    @staticmethod
    def _recover_expired_notification_attempt(
        data: dict[str, Any], *, retry_action_id: str | None,
        authority: _NotificationAttemptAuthority,
    ) -> bool:
        """Retain unknown-send evidence when an expired lease is reclaimed."""
        inflight = data.get("in_flight_attempt_id")
        abandoned_send = bool(inflight and data.get("message_id") is None)
        if not abandoned_send:
            return False
        data["unknown_send_outcome"] = True
        data["last_outcome"] = "unknown"
        if data.get("preview_part") is True:
            if retry_action_id is None:
                data["preview_attempt_evidence"] = _preview_attempt_evidence(
                    data.get("preview_attempt_evidence"), attempt_id=inflight, outcome="unknown",
                )
            else:
                preview_retry = authority.preview_retry
                preview_retry["attempt_evidence"] = _preview_attempt_evidence(
                    preview_retry.get("attempt_evidence"), attempt_id=inflight, outcome="unknown",
                )
                preview_retry.update({"last_outcome": "unknown", "in_flight_attempt_id": None,
                                      "attempt_expires_at": None, "unknown_send_outcome": True})
        return True


    def _persist_notification_attempt_reservation(
        self, transaction: Any, *, ref: Any, data: dict[str, Any], attempt_id: str,
        retry_action_id: str | None, now: datetime, abandoned_send: bool,
        authority: _NotificationAttemptAuthority,
    ) -> dict[str, Any]:
        """Apply send/edit budgets and persist the next bounded attempt."""
        preview_retry_ref = authority.preview_retry_ref
        preview_retry = authority.preview_retry
        clarification_binding = authority.clarification_binding
        is_send = data.get("message_id") is None
        original_presentation = data.get("presentation")
        resolved_presentation = delivery_presentation(
            original_presentation, is_send=is_send, reply_markup=data.get("reply_markup"),
        )
        rich_markup_fallback = resolved_presentation != original_presentation
        if rich_markup_fallback:
            # Keep the row's revision metadata aligned with the supported
            # one-request plain send that must retain this keyboard.
            data["presentation"] = resolved_presentation
        attempts = (_integer(preview_retry.get("attempts_started", 0), "preview attempts")
                    if retry_action_id is not None else
                    _integer(data.get("send_attempts_started", 0), "send_attempts_started"))
        if is_send and attempts >= NOTIFICATION_MAX_SENDS:
            return self._settle_exhausted_notification_attempt(
                transaction, ref=ref, data=data, retry_action_id=retry_action_id,
                now=now, abandoned_send=abandoned_send, authority=authority,
            )

        revision = _integer(data.get("revision", 1), "revision", minimum=1)
        updates = {"state": "sending" if is_send else "editing", "in_flight_attempt_id": attempt_id,
                   "attempt_revision": revision, "attempt_expires_at": now + NOTIFICATION_ATTEMPT_LEASE,
                   "updated_at": now}
        if clarification_binding is not None:
            # Persist and return the verified canonical route used by the publisher.
            updates["thread_id"] = clarification_binding["thread_id"]
        if rich_markup_fallback:
            updates["presentation"] = None
        if data.get("preview_part") is True:
            updates["preview_current_fallback"] = bool(data.get("preview_reply_target_missing"))
        if data.get("audio_recovery_request_id") is not None:
            updates["recovery_current_fallback"] = bool(data.get("recovery_reply_target_missing"))
        numbered_revision = data.get("receipt_numbered_revision")
        numbered_body = isinstance(data.get("body"), str) and data["body"].startswith("Dialog #")
        updates["attempt_receipt_ack_revision"] = (
            revision if (data.get("receipt_card") is True and numbered_body
                        and type(numbered_revision) is int and numbered_revision <= revision)
            else None
        )
        if abandoned_send:
            updates["last_outcome"] = "unknown"
            updates["unknown_send_outcome"] = True
        if is_send:
            if data.get("preview_part") is True:
                evidence = _preview_attempt_evidence(
                    (preview_retry.get("attempt_evidence") if retry_action_id is not None
                     else data.get("preview_attempt_evidence")),
                    attempt_id=attempt_id, outcome="in_flight",
                )
                if retry_action_id is not None:
                    preview_retry["attempt_evidence"] = evidence
                else:
                    updates["preview_attempt_evidence"] = evidence
            if retry_action_id is not None:
                preview_retry = {**preview_retry, "action_id": retry_action_id,
                                 "attempts_started": attempts + 1,
                                 "in_flight_attempt_id": attempt_id,
                                 "attempt_expires_at": updates["attempt_expires_at"]}
                transaction.set(preview_retry_ref, preview_retry)
                updates["preview_current_retry_action_id"] = retry_action_id
            else:
                updates["send_attempts_started"] = attempts + 1
        else:
            edit_attempts = _integer(data.get("edit_attempts_started", 0), "edit_attempts_started")
            per_revision = dict(data.get("edit_attempts_by_revision", {}))
            revision_key = str(revision)
            revision_attempts = (
                _integer(per_revision.get(revision_key, 0), "revision edit attempts")
                if data.get("receipt_card") is True else edit_attempts
            )
            if revision_attempts >= NOTIFICATION_MAX_SENDS:
                updates.update({"state": "failed", "terminal_failure": "failed",
                                "last_error": "attempts_exhausted", "failed_at": now,
                                "in_flight_attempt_id": None, "attempt_expires_at": None})
                self._finish_notification_attempt_failure(
                    transaction, data=data, state="failed", now=now, authority=authority,
                )
                transaction.update(ref, updates)
                return {**data, **updates, "reserved": False}
            updates["edit_attempts_started"] = edit_attempts + 1
            if data.get("receipt_card") is True:
                per_revision[revision_key] = revision_attempts + 1
                updates["edit_attempts_by_revision"] = per_revision
        if clarification_binding is not None:
            updates["attempt_clarification_binding"] = {
                "attempt_id": attempt_id, "attempt_revision": revision,
                "question_binding": dict(clarification_binding),
            }
        transaction.update(ref, updates)
        return {**data, **updates, "reserved": True, "attempt_id": attempt_id,
                "attempt_revision": revision, "is_send": is_send,
                **({"recovery_fallback": bool(data.get("recovery_reply_target_missing"))}
                   if data.get("audio_recovery_request_id") is not None else {}),
                **({"preview_retry_action_id": retry_action_id,
                   "preview_fallback": bool(data.get("preview_reply_target_missing"))}
                   if data.get("preview_part") is True else {}),
                **({"clarification_binding": dict(clarification_binding)}
                   if clarification_binding is not None else {})}


    def _settle_exhausted_notification_attempt(
        self, transaction: Any, *, ref: Any, data: dict[str, Any],
        retry_action_id: str | None, now: datetime, abandoned_send: bool,
        authority: _NotificationAttemptAuthority,
    ) -> dict[str, Any]:
        """Close an exhausted send round while retaining its scoped evidence."""
        preview_retry_ref = authority.preview_retry_ref
        preview_retry = authority.preview_retry
        if data.get("preview_part") is True and retry_action_id is None:
            if abandoned_send:
                terminal = "delivery_unknown"
                updates = {
                    "state": terminal, "terminal_failure": terminal, "updated_at": now,
                    "last_error": "unknown", "failed_at": now,
                    "in_flight_attempt_id": None, "attempt_expires_at": None,
                    "preview_attempt_evidence": data.get("preview_attempt_evidence", []),
                    "unknown_send_outcome": True, "last_outcome": "unknown",
                }
                transaction.update(ref, updates)
                return {**data, **updates, "reserved": False}
            # A delayed initial outbox cannot inherit a later retry action's budget.
            return {**data, "reserved": False, "state": "initial_round_exhausted"}
        if data.get("preview_part") is True and abandoned_send:
            terminal = "delivery_unknown"
            preview_retry.update({
                "last_outcome": "unknown", "unknown_send_outcome": True,
                "in_flight_attempt_id": None, "attempt_expires_at": None, "updated_at": now,
            })
            transaction.set(preview_retry_ref, preview_retry)
            updates = {"state": terminal, "terminal_failure": terminal,
                       "updated_at": now, "last_error": "unknown", "failed_at": now,
                       "in_flight_attempt_id": None, "attempt_expires_at": None,
                       "unknown_send_outcome": True, "last_outcome": "unknown"}
            transaction.update(ref, updates)
            return {**data, **updates, "reserved": False}
        terminal = "delivery_unknown" if data.get("unknown_send_outcome") else "failed"
        updates = {"state": terminal, "terminal_failure": terminal, "updated_at": now,
                   "last_error": "attempts_exhausted", "failed_at": now,
                   "in_flight_attempt_id": None, "attempt_expires_at": None}
        self._finish_notification_attempt_failure(
            transaction, data=data, state=terminal, now=now, authority=authority,
        )
        transaction.update(ref, updates)
        return {**data, **updates, "reserved": False}


    def _finish_notification_attempt_failure(
        self, transaction: Any, *, data: dict[str, Any], state: str, now: datetime,
        authority: _NotificationAttemptAuthority,
    ) -> None:
        """Persist terminal delivery status and its current clarification outcome."""
        self._persist_final_delivery_state(transaction, data, state, now)
        clarification_records = authority.clarification_records
        if clarification_records is not None:
            _, context_ref, context, parent_ref, parent_data = clarification_records
            _fail_clarification_if_current(
                transaction, binding=authority.clarification_binding,
                context_ref=context_ref, context=context,
                parent_ref=parent_ref, parent_data=parent_data, now=now,
            )


    def _persist_final_delivery_state(
        self, transaction: Any, notification: Mapping[str, Any], state: str, now: datetime,
    ) -> None:
        """Record terminal final/error delivery without changing save execution state."""
        snapshot = self._read_final_delivery_operation(transaction, notification)
        self._write_final_delivery_state(transaction, snapshot, state, now)


    def _read_final_delivery_operation(
        self, transaction: Any, notification: Mapping[str, Any],
    ) -> tuple[Any, dict[str, Any]] | None:
        """Read the linked operation before a settlement transaction performs writes."""
        if (notification.get("kind") not in {"final", "error"}
                and not (notification.get("receipt_card") is True
                         and notification.get("receipt_terminal") is True)):
            return
        operation_id = notification.get("operation_id")
        if not isinstance(operation_id, str):
            return
        operation_ref = self.client.collection("dialog_operations").document(operation_id)
        operation_snap = operation_ref.get(transaction=transaction)
        if not operation_snap.exists:
            return
        return operation_ref, operation_snap.to_dict() or {}


    @staticmethod
    def _write_final_delivery_state(
        transaction: Any, snapshot: tuple[Any, dict[str, Any]] | None,
        state: str, now: datetime,
    ) -> None:
        """Apply a previously read terminal delivery update without another read."""
        if snapshot is None:
            return
        operation_ref, operation = snapshot
        previous = operation.get("final_delivery_state")
        if previous == "delivered" and state != "delivered":
            return
        if previous == state:
            return
        transaction.update(operation_ref, {"final_delivery_state": state, "updated_at": now})


    def settle_notification_attempt(
        self, notification_id: str, *, attempt_id: str, revision: int, outcome: str,
        now: datetime, message_id: int | None = None, retry_after: int | None = None,
        clarification_binding: Mapping[str, Any] | None = None,
        retry_action_id: str | None = None,
    ) -> dict[str, Any] | None:
        """Settle the reserved attempt, retaining success from a superseded revision."""
        notification_id = _identifier(notification_id, "notification_id")
        attempt_id = _identifier(attempt_id, "attempt_id")
        revision = _integer(revision, "revision", minimum=1)
        if outcome not in {"sent", "edited", "unknown", "rejected", "rate_limited",
                           "reply_target_missing"}:
            raise ValueError("outcome is invalid")
        if retry_after is not None and (type(retry_after) is not int or retry_after < 0):
            retry_after = None
        if outcome == "sent":
            message_id = _integer(message_id, "message_id", minimum=1)
        elif message_id is not None:
            raise ValueError("message_id is only valid for a sent outcome")
        now = _aware(now, "now")
        ref = self.client.collection(NOTIFICATIONS).document(notification_id)
        if retry_action_id is not None:
            retry_action_id = _identifier(retry_action_id, "retry_action_id")

        settle_in_transaction = firestore.transactional(
            self._settle_notification_attempt_in_transaction,
        )
        return settle_in_transaction(
            self.client.transaction(max_attempts=5), ref=ref, notification_id=notification_id,
            attempt_id=attempt_id, revision=revision, outcome=outcome, now=now,
            message_id=message_id, retry_after=retry_after,
            clarification_binding=clarification_binding, retry_action_id=retry_action_id,
        )


    def _settle_notification_attempt_in_transaction(
        self, transaction: Any, *, ref: Any, notification_id: str, attempt_id: str,
        revision: int, outcome: str, now: datetime, message_id: int | None,
        retry_after: int | None, clarification_binding: Mapping[str, Any] | None,
        retry_action_id: str | None,
    ) -> dict[str, Any] | None:
        """Coordinate authorization, settlement computation, and related writes."""
        snap = ref.get(transaction=transaction)
        if not snap.exists:
            return None
        data = snap.to_dict() or {}
        settlement = _NotificationSettlement(
            ref=ref, data=data, stale_revision=data.get("revision") != revision,
        )
        if not self._read_notification_settlement_authority(
                transaction, settlement, notification_id=notification_id,
                attempt_id=attempt_id, revision=revision, outcome=outcome,
                clarification_binding=clarification_binding,
                retry_action_id=retry_action_id):
            return {**data, "settled": False}
        updates = self._notification_settlement_updates(
            settlement, attempt_id=attempt_id, revision=revision, outcome=outcome,
            now=now, message_id=message_id, retry_after=retry_after,
            retry_action_id=retry_action_id,
        )
        return self._apply_notification_settlement(
            transaction, settlement, updates, notification_id=notification_id,
            revision=revision, outcome=outcome, now=now,
            message_id=message_id,
        )


    def _read_notification_settlement_authority(
        self, transaction: Any, settlement: _NotificationSettlement, *,
        notification_id: str, attempt_id: str, revision: int, outcome: str,
        clarification_binding: Mapping[str, Any] | None,
        retry_action_id: str | None,
    ) -> bool:
        """Authorize the attempt and read every linked record before applying writes."""
        data = settlement.data
        if retry_action_id is not None and data.get("preview_part") is not True:
            return False
        if (data.get("preview_part") is True
                and data.get("preview_current_retry_action_id") != retry_action_id):
            return False
        recovery_reply = data.get("audio_recovery_request_id") is not None
        if outcome == "reply_target_missing" and (
                (data.get("preview_part") is not True and not recovery_reply)
                or (data.get("preview_part") is True and (
                    data.get("preview_current_fallback") is True
                    or data.get("preview_reply_target_missing") is True))
                or (recovery_reply and data.get("recovery_reply_target_missing") is True)):
            raise ValueError("missing Reply target requires the current native preview send")
        if (data.get("in_flight_attempt_id") != attempt_id
                or data.get("attempt_revision") != revision
                or data.get("state") in {"delivered", "failed", "delivery_unknown"}):
            return False
        if data.get("preview_part") is True and retry_action_id is not None:
            action_ref = self.client.collection("telegram_audio_preview_actions").document(
                _preview_retry_action_doc_id(retry_action_id),
            )
            action_snap = action_ref.get(transaction=transaction)
            action = action_snap.to_dict() or {} if action_snap.exists else {}
            if (not action_snap.exists or action.get("action_id") != retry_action_id
                    or notification_id not in action.get("notification_ids", [])
                    or data.get("preview_authorized_retry_action_id") != retry_action_id
                    or data.get("preview_current_retry_action_id") != retry_action_id):
                return False
            settlement.preview_retry_ref = settlement.ref.collection(
                "preview_delivery_rounds",
            ).document(_preview_retry_action_doc_id(retry_action_id))
            preview_retry_snap = settlement.preview_retry_ref.get(transaction=transaction)
            settlement.preview_retry = (
                preview_retry_snap.to_dict() or {} if preview_retry_snap.exists else {}
            )
            if settlement.preview_retry.get("in_flight_attempt_id") != attempt_id:
                return False
        settlement.final_operation = self._read_final_delivery_operation(transaction, data)
        if data.get("kind") == "clarification":
            settlement.clarification_records = self._read_settlement_clarification_records(
                transaction, data=data, attempt_id=attempt_id, revision=revision,
                clarification_binding=clarification_binding,
            )
        if (outcome in {"sent", "edited"}
                and data.get("receipt_card") is True
                and data.get("attempt_receipt_ack_revision") == revision
                and isinstance(data.get("context_id"), str)
                and isinstance(data.get("draft_id"), str)):
            settlement.ack_draft_ref = _document_ref(
                self.client, f"{SESSIONS}/{data['context_id']}/drafts/{data['draft_id']}",
            )
            settlement.ack_draft_snapshot = settlement.ack_draft_ref.get(
                transaction=transaction,
            )
        return True


    def _read_settlement_clarification_records(
        self, transaction: Any, *, data: dict[str, Any], attempt_id: str,
        revision: int, clarification_binding: Mapping[str, Any] | None,
    ) -> Any:
        """Verify captured clarification authority and read its current records."""
        if not isinstance(clarification_binding, Mapping):
            raise ValueError("clarification attempt binding is missing")
        stored_binding = _validated_attempt_clarification_binding(
            data.get("attempt_clarification_binding"), attempt_id=attempt_id,
            revision=revision,
        )
        if not _same_clarification_binding(clarification_binding, stored_binding):
            raise ValueError("clarification attempt binding does not match stored authority")
        verified = _clarification_delivery_binding(
            self, transaction, data, require_waiting=False,
        )
        captured_identity = {
            key: value for key, value in stored_binding.items()
            if key != "clarification_revision"
        }
        verified_identity = (None if verified is None else {
            key: value for key, value in verified[0].items()
            if key != "clarification_revision"
        })
        if verified is None or captured_identity != verified_identity:
            raise ValueError("clarification attempt binding changed")
        return (stored_binding, *verified[1:])


    def _notification_settlement_updates(
        self, settlement: _NotificationSettlement, *, attempt_id: str,
        revision: int, outcome: str, now: datetime, message_id: int | None,
        retry_after: int | None, retry_action_id: str | None,
    ) -> dict[str, Any]:
        """Compute notification and retry-round state without performing writes."""
        data = settlement.data
        updates: dict[str, Any] = {
            "in_flight_attempt_id": None, "attempt_expires_at": None,
            "last_outcome": outcome, "updated_at": now,
        }
        preview_retry = settlement.preview_retry
        if data.get("preview_part") is True:
            if retry_action_id is None:
                updates["preview_attempt_evidence"] = _preview_attempt_evidence(
                    data.get("preview_attempt_evidence"), attempt_id=attempt_id,
                    outcome=outcome, message_id=message_id,
                )
            else:
                preview_retry["attempt_evidence"] = _preview_attempt_evidence(
                    preview_retry.get("attempt_evidence"), attempt_id=attempt_id,
                    outcome=outcome, message_id=message_id,
                )
        if outcome in {"sent", "edited"}:
            self._successful_notification_updates(
                updates, data=data, stale_revision=settlement.stale_revision,
                revision=revision, outcome=outcome, now=now, message_id=message_id,
            )
        else:
            self._failed_notification_updates(
                updates, data=data, settlement=settlement, revision=revision,
                outcome=outcome, now=now, retry_after=retry_after,
                retry_action_id=retry_action_id,
            )
        if retry_action_id is not None:
            preview_retry.update({
                "in_flight_attempt_id": None, "attempt_expires_at": None,
                "last_outcome": outcome, "updated_at": now,
            })
            if outcome == "unknown":
                preview_retry["unknown_send_outcome"] = True
            if outcome == "sent":
                preview_retry.update({"message_id": message_id, "delivered_at": now})
        return updates


    @staticmethod
    def _successful_notification_updates(
        updates: dict[str, Any], *, data: dict[str, Any], stale_revision: bool,
        revision: int, outcome: str, now: datetime, message_id: int | None,
    ) -> None:
        """Compute delivery and first-ack fields for a successful Telegram result."""
        if outcome == "sent":
            updates["message_id"] = message_id
        updates.update({
            "state": "pending" if stale_revision else "delivered",
            "terminal_failure": None, "retry_not_before": None, "last_error": None,
            "delivered_at": None if stale_revision else now, "failed_at": None,
        })
        if (data.get("receipt_card") is True
                and data.get("first_ack_confirmed") is not True
                and data.get("attempt_receipt_ack_revision") == revision
                and isinstance(data.get("draft_id"), str)
                and type(data.get("dialog_number")) is int):
            updates.update({
                "first_ack_confirmed": True, "first_ack_confirmed_at": now,
                "first_ack_confirmed_revision": revision,
            })


    @staticmethod
    def _failed_notification_updates(
        updates: dict[str, Any], *, data: dict[str, Any],
        settlement: _NotificationSettlement, revision: int, outcome: str,
        now: datetime, retry_after: int | None, retry_action_id: str | None,
    ) -> None:
        """Compute retry, exhaustion, unknown-send, and missing-reply state."""
        preview_retry = settlement.preview_retry
        sends = (_integer(preview_retry.get("attempts_started", 0), "preview attempts")
                 if retry_action_id is not None else
                 _integer(data.get("send_attempts_started", 0), "send_attempts_started"))
        edit_counts = data.get("edit_attempts_by_revision")
        revision_edits = (
            _integer(edit_counts.get(str(revision), 0), "revision edit attempts")
            if data.get("receipt_card") is True and isinstance(edit_counts, Mapping) else
            _integer(data.get("edit_attempts_started", 0), "edit_attempts_started")
        )
        exhausted = (data.get("message_id") is None and sends >= NOTIFICATION_MAX_SENDS) or (
            data.get("message_id") is not None and revision_edits >= NOTIFICATION_MAX_SENDS
        )
        definitive_send_rejection = (
            data.get("message_id") is None and outcome == "rejected"
            and not settlement.stale_revision
        )
        if outcome == "reply_target_missing":
            if data.get("audio_recovery_request_id") is not None:
                updates["recovery_reply_target_missing"] = True
            else:
                updates["preview_reply_target_missing"] = True
        if exhausted or (definitive_send_rejection and outcome != "reply_target_missing"):
            terminal = (
                ("delivery_unknown" if data.get("unknown_send_outcome") or outcome == "unknown"
                 else "failed") if data.get("message_id") is None else "failed"
            )
            retry_deadline = (
                _retry_deadline(now, max(2 ** max(0, sends - 1), retry_after or 0))
                if data.get("preview_part") is True and outcome == "rate_limited" else None
            )
            updates.update({
                "state": terminal, "terminal_failure": terminal,
                "retry_not_before": retry_deadline, "last_error": outcome,
                "failed_at": now,
            })
            return
        delay = 0 if outcome == "reply_target_missing" else min(2 ** max(0, sends - 1), 60)
        if outcome == "rate_limited" and retry_after is not None:
            delay = max(delay, retry_after)
        updates.update({
            "state": "pending" if settlement.stale_revision else "retry",
            "retry_not_before": (
                None if settlement.stale_revision and outcome != "rate_limited"
                else _retry_deadline(now, delay)
            ),
            "last_error": outcome,
        })
        if outcome == "unknown" and data.get("message_id") is None:
            updates["unknown_send_outcome"] = True


    def _apply_notification_settlement(
        self, transaction: Any, settlement: _NotificationSettlement,
        updates: dict[str, Any], *, notification_id: str, revision: int,
        outcome: str, now: datetime, message_id: int | None,
    ) -> dict[str, Any]:
        """Apply related-record effects and the notification update in established order."""
        data = settlement.data
        if settlement.preview_retry_ref is not None:
            transaction.set(settlement.preview_retry_ref, settlement.preview_retry)
        result = {**data, **updates, "settled": True}
        if settlement.clarification_records is not None and outcome == "sent":
            evidence = {
                **settlement.clarification_records[0], "message_id": message_id,
                "delivered_at": now,
            }
            updates["question_delivery_evidence"] = evidence
            result["question_delivery_evidence"] = evidence
        if (result.get("state") in {"failed", "delivery_unknown"}
                and data.get("kind") == "draft_ack" and data.get("message_id") is None):
            action = self._settle_terminal_ack_failure(transaction, result, now)
            if action is not None:
                result["ack_failure_action"] = action
                updates["ack_failure_action"] = action
        if (settlement.clarification_records is not None
                and result.get("state") in {"failed", "delivery_unknown"}):
            _, context_ref, context, parent_ref, parent_data = settlement.clarification_records
            _fail_clarification_if_current(
                transaction, binding=settlement.clarification_records[0],
                context_ref=context_ref, context=context,
                parent_ref=parent_ref, parent_data=parent_data, now=now,
            )
        if (settlement.ack_draft_ref is not None
                and settlement.ack_draft_snapshot is not None
                and settlement.ack_draft_snapshot.exists
                and result.get("attempt_receipt_ack_revision") == revision):
            draft = settlement.ack_draft_snapshot.to_dict() or {}
            if draft.get("first_ack_confirmed_at") is None:
                transaction.update(settlement.ack_draft_ref, {
                    "first_ack_confirmed_at": now,
                    "first_ack_notification_id": notification_id,
                    "first_ack_confirmed_revision": revision,
                })
        transaction.update(settlement.ref, updates)
        if result.get("state") in {"delivered", "failed", "delivery_unknown"}:
            self._write_final_delivery_state(
                transaction, settlement.final_operation, result["state"], now,
            )
        return result

"""Transactional source-scoped leases and retry stages for Telegram audio."""

from __future__ import annotations

from datetime import datetime, timedelta
import hashlib
from typing import Any, Mapping

from google.cloud import firestore

from core.integrations.firestore.outbox import (
    OutboxTargetKind,
    prepare_outbox_record_in_transaction,
    write_prepared_outbox_record,
)
from core.operations.models import OperationError, OperationStageRecord, StageState
from services.connectors.telegram.models import (
    TelegramAudioSourceLease,
    TelegramAudioTextCheckpointState,
)
from services.connectors.telegram.repository._common import SESSIONS, _aware, _document_ref, _identifier, _integer


AUDIO_ADMISSION_SLOTS = "telegram_audio_processing_slots"
AUDIO_LEASE_CHECKS = "telegram_audio_source_checks"
AUDIO_LEASE_SECONDS = 90
AUDIO_RPC_DEADLINE_SECONDS = 180
AUDIO_MAX_FAILURES = 3
AUDIO_STAGE_COLLECTION = "audio_stages"


def audio_source_operation_id(context_id: str, draft_id: str, source_id: int,
                              input_epoch: int) -> str:
    """Return an opaque, stable RetryGovernor operation key for one source epoch."""
    _identifier(context_id, "context_id")
    _identifier(draft_id, "draft_id")
    _integer(source_id, "source_id", minimum=1)
    _integer(input_epoch, "input_epoch", minimum=1)
    material = f"{context_id}\0{draft_id}\0{source_id}\0{input_epoch}".encode("utf-8")
    return "tgaudio-" + hashlib.sha256(material).hexdigest()


def _source_refs(client: Any, context_id: str, draft_id: str, source_id: int) -> tuple[Any, Any]:
    draft_ref = _document_ref(client, f"{SESSIONS}/{context_id}/drafts/{draft_id}")
    source_ref = _document_ref(
        client, f"{SESSIONS}/{context_id}/drafts/{draft_id}/messages/{source_id}",
    )
    return draft_ref, source_ref


def _slot_ref(client: Any, slot_id: str) -> Any:
    return client.collection(AUDIO_ADMISSION_SLOTS).document(slot_id)


def _check_id(context_id: str, draft_id: str, source_id: int, epoch: int,
              fence: int, expires_at: datetime, rpc_deadline_at: datetime) -> str:
    bound = "\0".join((context_id, draft_id, str(source_id), str(epoch), str(fence),
                        expires_at.isoformat(), rpc_deadline_at.isoformat()))
    return "tgaudiocheck-" + hashlib.sha256(bound.encode("utf-8")).hexdigest()


def _prepare_lease_check(client: Any, transaction: Any, *, outbox_id: str,
                         context_id: str, draft_id: str, source_id: int,
                         input_epoch: int, owner: str, fence: int, slot_id: str,
                         expires_at: datetime, rpc_deadline_at: datetime,
                         now: datetime) -> tuple[Any, Any, dict[str, Any], bool]:
    prepared = prepare_outbox_record_in_transaction(
        client, transaction, outbox_id, target_kind=OutboxTargetKind.TELEGRAM_DISPATCH,
        generation=1, schedule_at=expires_at, now=now, context_id=context_id,
    )
    metadata_ref = client.collection(AUDIO_LEASE_CHECKS).document(outbox_id)
    snapshot = metadata_ref.get(transaction=transaction)
    metadata = {
        "outbox_id": outbox_id, "context_id": context_id, "draft_id": draft_id,
        "source_id": source_id, "input_epoch": input_epoch, "owner": owner,
        "fence": fence, "slot_id": slot_id, "lease_expires_at": expires_at,
        "rpc_deadline_at": rpc_deadline_at,
    }
    if snapshot.exists and (snapshot.to_dict() or {}) != metadata:
        raise ValueError("audio lease check ID is bound to different source metadata")
    return prepared, metadata_ref, metadata, snapshot.exists


def _write_lease_check(transaction: Any, prepared: Any, metadata_ref: Any,
                       metadata: Mapping[str, Any], exists: bool) -> None:
    write_prepared_outbox_record(transaction, prepared)
    if not exists:
        transaction.set(metadata_ref, dict(metadata))


def _processing(source: Mapping[str, Any]) -> dict[str, Any]:
    value = source.get("audio_processing")
    return dict(value) if isinstance(value, Mapping) else {}


def _text_checkpoint_state(client: Any, transaction: Any, source: Mapping[str, Any], *,
                          context_id: str, draft_id: str, source_id: int,
                          input_epoch: int) -> str:
    """Return absent, verified or invalid for the exact epoch's immutable text."""
    if source.get("audio_input_state") == "transcribed" or source.get("transcription_state") == "completed":
        committed = True
    else:
        committed = False
    inline = source.get("transcription_text")
    if inline is not None:
        if not isinstance(inline, str) or not inline:
            return "invalid"
        encoded = inline.encode("utf-8")
        digest = source.get("transcription_digest")
        length = source.get("transcription_byte_length")
        if digest != hashlib.sha256(encoded).hexdigest() or length != len(encoded):
            return "invalid"
        return "verified"
    input_ref = source.get("transcription_ref")
    if input_ref is None:
        return "invalid" if committed else "absent"
    if not isinstance(input_ref, str) or not input_ref:
        return "invalid"
    try:
        from core.integrations.firestore.input_parts import read_source_input_parts

        encoded = read_source_input_parts(
            client, input_ref, context_id=context_id, draft_id=draft_id,
            source_id=source_id, input_epoch=input_epoch, transaction=transaction,
        )
        text = encoded.decode("utf-8")
        if not text:
            return "invalid"
        digest = source.get("transcription_digest")
        length = source.get("transcription_byte_length")
        if (digest != hashlib.sha256(encoded).hexdigest() or length != len(encoded)):
            return "invalid"
        return "verified"
    except Exception:
        return "invalid"


def _lease_from(context_id: str, draft_id: str, source_id: int,
                processing: Mapping[str, Any]) -> TelegramAudioSourceLease:
    return TelegramAudioSourceLease(
        context_id=context_id, draft_id=draft_id, source_id=source_id,
        input_epoch=processing["input_epoch"], owner=processing["owner"],
        fence=processing["fence"], slot_id=processing["slot_id"],
        expires_at=processing["expires_at"],
        rpc_deadline_at=processing["rpc_deadline_at"],
        lease_check_outbox_id=processing["lease_check_outbox_id"],
    )


def _stage_ref(client: Any, context_id: str, draft_id: str, source_id: int,
               input_epoch: int, stage_key: str) -> Any:
    _identifier(stage_key, "stage_key")
    _integer(input_epoch, "input_epoch", minimum=1)
    return _document_ref(
        client,
        f"{SESSIONS}/{context_id}/drafts/{draft_id}/messages/{source_id}/"
        f"{AUDIO_STAGE_COLLECTION}/epoch-{input_epoch}-{stage_key}",
    )


def _stage_from(data: Mapping[str, Any]) -> OperationStageRecord:
    error = data.get("last_error")
    return OperationStageRecord(
        stage_key=data["stage_key"], state=StageState(data.get("state", "pending")),
        failures=int(data.get("failures", 0)), attempts_started=int(data.get("attempts_started", 0)),
        in_flight_attempt_id=data.get("in_flight_attempt_id"),
        retry_not_before=data.get("retry_not_before"),
        last_error=OperationError(**error) if isinstance(error, Mapping) else None,
        checkpoint_refs=tuple(data.get("checkpoint_refs", ())),
        updated_at=data.get("updated_at"), result=None,
    )


def _stage_data(stage: OperationStageRecord) -> dict[str, Any]:
    error = _safe_error(stage.last_error) if stage.last_error is not None else None
    # A provider result can be a transcript. Store only retry metadata here.
    return {
        "stage_key": stage.stage_key, "state": stage.state.value,
        "failures": stage.failures, "attempts_started": stage.attempts_started,
        "in_flight_attempt_id": stage.in_flight_attempt_id,
        "retry_not_before": stage.retry_not_before, "last_error": error,
        "checkpoint_refs": list(stage.checkpoint_refs), "updated_at": stage.updated_at,
        "result": None,
    }


def _safe_error(error: OperationError) -> dict[str, Any]:
    """Persist a fixed, bounded category record without provider exception text."""
    categories = {"execution", "rate_limited", "billing", "quota"}
    services = {"gemini", "qdrant", "google_docs", "google_drive", "firestore",
                "telegram", "core"}
    return {
        "code": "audio_stage_error",
        "category": error.category if isinstance(error.category, str)
        and error.category in categories else "execution",
        "message": "Audio processing failed",
        "retryable": bool(error.retryable),
        "service": error.service if isinstance(error.service, str)
        and error.service in services else None,
        "stage": error.stage if isinstance(error.stage, str) and len(error.stage) <= 100 else None,
        "sanitized_message": None, "occurred_at": error.occurred_at,
        "failures": None, "operation_id": None,
    }


def _matches_holder(source: Mapping[str, Any], slot: Mapping[str, Any], *,
                    context_id: str, draft_id: str, source_id: int, epoch: int,
                    owner: str, fence: int, now: datetime) -> bool:
    processing = _processing(source)
    return (
        source.get("message_id") == source_id
        and source.get("input_epoch") == epoch
        and processing.get("context_id") == context_id
        and processing.get("draft_id") == draft_id
        and processing.get("source_id") == source_id
        and processing.get("input_epoch") == epoch
        and processing.get("owner") == owner
        and processing.get("fence") == fence
        and isinstance(processing.get("expires_at"), datetime)
        and processing["expires_at"] > now
        and slot.get("context_id") == context_id
        and slot.get("draft_id") == draft_id
        and slot.get("source_id") == source_id
        and slot.get("input_epoch") == epoch
        and slot.get("owner") == owner
        and slot.get("fence") == fence
        and slot.get("slot_id") == processing.get("slot_id")
        and slot.get("lease_expires_at") == processing.get("expires_at")
        and slot.get("rpc_deadline_at") == processing.get("rpc_deadline_at")
    )


class TelegramAudioRetryStore:
    """RetryGovernor adapter whose authority is one exact source epoch lease."""

    def __init__(self, repository: Any, lease: TelegramAudioSourceLease) -> None:
        self.client = repository.client
        self.lease = lease
        self.operation_id = audio_source_operation_id(
            lease.context_id, lease.draft_id, lease.source_id, lease.input_epoch,
        )
        self.source_ref = _source_refs(
            self.client, lease.context_id, lease.draft_id, lease.source_id,
        )[1]
        self.slot_ref = _slot_ref(self.client, lease.slot_id)

    def _bound(self, operation_id: str, owner: str, fence: int) -> bool:
        return (operation_id == self.operation_id and owner == self.lease.owner
                and fence == self.lease.fence)

    def validate_lease(self, *, operation_id: str, owner: str, fence: int,
                       now: datetime) -> bool:
        if operation_id != self.operation_id:
            return False
        if not self._bound(operation_id, owner, fence):
            return False
        now = _aware(now, "now")
        source = self.source_ref.get().to_dict() or {}
        slot = self.slot_ref.get().to_dict() or {}
        return _matches_holder(
            source, slot, context_id=self.lease.context_id, draft_id=self.lease.draft_id,
            source_id=self.lease.source_id, epoch=self.lease.input_epoch,
            owner=owner, fence=fence, now=now,
        )

    def get_stage(self, *, operation_id: str, stage_key: str) -> OperationStageRecord | None:
        if operation_id != self.operation_id:
            return None
        snapshot = _stage_ref(
            self.client, self.lease.context_id, self.lease.draft_id,
            self.lease.source_id, self.lease.input_epoch, stage_key,
        ).get()
        return _stage_from(snapshot.to_dict() or {}) if snapshot.exists else None

    def reserve_attempt(self, *, operation_id: str, stage_key: str, owner: str,
                        fence: int, attempt_id: str, now: datetime) -> OperationStageRecord | None:
        if operation_id != self.operation_id:
            return None
        if not self._bound(operation_id, owner, fence):
            return None
        now = _aware(now, "now")
        stage_ref = _stage_ref(
            self.client, self.lease.context_id, self.lease.draft_id,
            self.lease.source_id, self.lease.input_epoch, stage_key,
        )

        @firestore.transactional
        def _txn(transaction: Any) -> OperationStageRecord | None:
            source_snap = self.source_ref.get(transaction=transaction)
            slot_snap = self.slot_ref.get(transaction=transaction)
            stage_snap = stage_ref.get(transaction=transaction)
            if not source_snap.exists or not slot_snap.exists:
                return None
            source = source_snap.to_dict() or {}
            slot = slot_snap.to_dict() or {}
            if not _matches_holder(
                source, slot, context_id=self.lease.context_id, draft_id=self.lease.draft_id,
                source_id=self.lease.source_id, epoch=self.lease.input_epoch,
                owner=owner, fence=fence, now=now,
            ):
                return None
            processing = _processing(source)
            if (processing.get("active_attempt_id") is not None
                    or source.get("audio_input_state") in {"awaiting_resend", "transcribed"}
                    or source.get("transcription_state") in {"completed", "failed"}
                    or processing.get("stage") in {"failed", "awaiting_resend", "transcribed"}
                    or _text_checkpoint_state(
                        self.client, transaction, source,
                        context_id=self.lease.context_id, draft_id=self.lease.draft_id,
                        source_id=self.lease.source_id, input_epoch=self.lease.input_epoch,
                    ) != "absent"):
                return None
            stage = (_stage_from(stage_snap.to_dict() or {}) if stage_snap.exists
                     else OperationStageRecord(stage_key, StageState.PENDING))
            if (stage.state is StageState.COMPLETED or stage.in_flight_attempt_id is not None
                    or stage.failures >= AUDIO_MAX_FAILURES
                    or (stage.last_error is not None and not stage.last_error.retryable)
                    or (stage.retry_not_before is not None and stage.retry_not_before > now)):
                return None
            reserved = OperationStageRecord(
                stage_key, StageState.RUNNING, stage.failures, stage.attempts_started + 1,
                attempt_id, stage.retry_not_before, stage.last_error,
                stage.checkpoint_refs, now, None,
            )
            old_deadline = processing.get("rpc_deadline_at")
            if not isinstance(old_deadline, datetime):
                return None
            rpc_deadline_at = max(
                old_deadline, now + timedelta(seconds=AUDIO_RPC_DEADLINE_SECONDS),
            )
            outbox_id = _check_id(
                self.lease.context_id, self.lease.draft_id, self.lease.source_id,
                self.lease.input_epoch, self.lease.fence, processing["expires_at"],
                rpc_deadline_at,
            )
            processing.update({"active_attempt_id": attempt_id,
                               "rpc_deadline_at": rpc_deadline_at,
                               "lease_check_outbox_id": outbox_id})
            check = _prepare_lease_check(
                self.client, transaction, outbox_id=outbox_id,
                context_id=self.lease.context_id, draft_id=self.lease.draft_id,
                source_id=self.lease.source_id, input_epoch=self.lease.input_epoch,
                owner=owner, fence=fence, slot_id=self.lease.slot_id,
                expires_at=processing["expires_at"], rpc_deadline_at=rpc_deadline_at,
                now=now,
            )
            source["audio_processing"] = processing
            slot.update(check[2])
            transaction.set(self.source_ref, source)
            transaction.set(self.slot_ref, slot)
            transaction.set(stage_ref, _stage_data(reserved))
            _write_lease_check(transaction, *check)
            return reserved

        return _txn(self.client.transaction(max_attempts=5))

    def complete_attempt(self, *, operation_id: str, stage_key: str, owner: str,
                         fence: int, attempt_id: str, result: Any, now: datetime,
                         checkpoint_refs: tuple[str, ...] = ()) -> bool:
        del result
        return self._finish(
            operation_id, stage_key, owner, fence, attempt_id, now,
            state=StageState.COMPLETED, checkpoint_refs=checkpoint_refs,
        )

    def fail_attempt(self, *, operation_id: str, stage_key: str, owner: str,
                     fence: int, attempt_id: str, error: OperationError,
                     now: datetime, retry_not_before: datetime | None = None) -> bool:
        return self._finish(
            operation_id, stage_key, owner, fence, attempt_id, now,
            error=error, retry_not_before=retry_not_before,
        )

    def release_attempt(self, *, operation_id: str, stage_key: str, owner: str,
                        fence: int, attempt_id: str, now: datetime) -> bool:
        return self._finish(
            operation_id, stage_key, owner, fence, attempt_id, now,
            state=StageState.PENDING,
        )

    def _finish(self, operation_id: str, stage_key: str, owner: str, fence: int,
                attempt_id: str, now: datetime, *, state: StageState | None = None,
                error: OperationError | None = None,
                retry_not_before: datetime | None = None,
                checkpoint_refs: tuple[str, ...] = ()) -> bool:
        if operation_id != self.operation_id:
            return False
        if not self._bound(operation_id, owner, fence):
            return False
        now = _aware(now, "now")
        stage_ref = _stage_ref(
            self.client, self.lease.context_id, self.lease.draft_id,
            self.lease.source_id, self.lease.input_epoch, stage_key,
        )

        @firestore.transactional
        def _txn(transaction: Any) -> bool:
            source_snap = self.source_ref.get(transaction=transaction)
            slot_snap = self.slot_ref.get(transaction=transaction)
            stage_snap = stage_ref.get(transaction=transaction)
            if not source_snap.exists or not slot_snap.exists or not stage_snap.exists:
                return False
            source = source_snap.to_dict() or {}
            slot = slot_snap.to_dict() or {}
            if not _matches_holder(
                source, slot, context_id=self.lease.context_id, draft_id=self.lease.draft_id,
                source_id=self.lease.source_id, epoch=self.lease.input_epoch,
                owner=owner, fence=fence, now=now,
            ):
                return False
            stage = _stage_from(stage_snap.to_dict() or {})
            processing = _processing(source)
            if (stage.in_flight_attempt_id != attempt_id
                    or processing.get("active_attempt_id") != attempt_id):
                return False
            failures = stage.failures + (1 if error is not None else 0)
            next_state = state or (StageState.FAILED if failures >= AUDIO_MAX_FAILURES
                                   or (error is not None and not error.retryable)
                                   else StageState.PENDING)
            checkpoint_state = "absent"
            if ((state is StageState.COMPLETED and stage_key == "transcribe")
                    or (next_state is StageState.FAILED and error is not None)):
                checkpoint_state = _text_checkpoint_state(
                    self.client, transaction, source,
                    context_id=self.lease.context_id, draft_id=self.lease.draft_id,
                    source_id=self.lease.source_id, input_epoch=self.lease.input_epoch,
                )
            if (state is StageState.COMPLETED and stage_key == "transcribe"
                    and checkpoint_state != "verified"):
                return False
            updated = OperationStageRecord(
                stage_key, next_state, failures, stage.attempts_started, None,
                retry_not_before, error or stage.last_error,
                tuple(checkpoint_refs) or stage.checkpoint_refs, now, None,
            )
            transaction.set(stage_ref, _stage_data(updated))
            processing["stage"] = next_state.value
            safe_error = _safe_error(error) if error is not None else None
            processing["safe_failure"] = safe_error
            processing["next_attempt_at"] = retry_not_before
            processing["active_attempt_id"] = None
            if state is StageState.COMPLETED and stage_key == "transcribe":
                source["audio_input_state"] = "transcribed"
                source["transcription_state"] = "completed"
                source["transcription_error"] = None
            elif next_state is StageState.FAILED and error is not None:
                if checkpoint_state != "verified":
                    source["transcription_state"] = "failed"
                    source["transcription_error"] = "Audio processing failed"
            source["audio_processing"] = processing
            transaction.set(self.source_ref, source)
            return True

        return _txn(self.client.transaction(max_attempts=5))

    def fail_operation(self, *, operation_id: str, owner: str, fence: int,
                       error: OperationError, now: datetime) -> bool:
        if operation_id != self.operation_id:
            return False
        if not self._bound(operation_id, owner, fence):
            return False
        now = _aware(now, "now")

        @firestore.transactional
        def _txn(transaction: Any) -> bool:
            source_snap = self.source_ref.get(transaction=transaction)
            slot_snap = self.slot_ref.get(transaction=transaction)
            if not source_snap.exists or not slot_snap.exists:
                return False
            source = source_snap.to_dict() or {}
            slot = slot_snap.to_dict() or {}
            if not _matches_holder(
                source, slot, context_id=self.lease.context_id, draft_id=self.lease.draft_id,
                source_id=self.lease.source_id, epoch=self.lease.input_epoch,
                owner=owner, fence=fence, now=now,
            ):
                return False
            processing = _processing(source)
            if processing.get("active_attempt_id") is not None:
                return False
            processing.update({"stage": "failed", "safe_failure": _safe_error(error),
                               "next_attempt_at": None})
            source["audio_processing"] = processing
            transaction.set(self.source_ref, source)
            return True

        return _txn(self.client.transaction(max_attempts=5))


class _TelegramAudioPreviewMixin:
    def audio_source_text_checkpoint_state(
        self, context_id: str, draft_id: str, source_id: int, input_epoch: int,
    ) -> TelegramAudioTextCheckpointState:
        """Return absent/verified/invalid without exposing text or broken references."""
        context_id = _identifier(context_id, "context_id")
        draft_id = _identifier(draft_id, "draft_id")
        source_id = _integer(source_id, "source_id", minimum=1)
        input_epoch = _integer(input_epoch, "input_epoch", minimum=1)
        _, source_ref = _source_refs(self.client, context_id, draft_id, source_id)
        snapshot = source_ref.get()
        if not snapshot.exists:
            return TelegramAudioTextCheckpointState.INVALID
        source = snapshot.to_dict() or {}
        if source.get("message_id") != source_id or source.get("input_epoch") != input_epoch:
            return TelegramAudioTextCheckpointState.INVALID
        return TelegramAudioTextCheckpointState(
            _text_checkpoint_state(
                self.client, None, source, context_id=context_id, draft_id=draft_id,
                source_id=source_id, input_epoch=input_epoch,
            )
        )

    def claim_audio_source_work(
        self, context_id: str, draft_id: str, source_id: int, input_epoch: int, *,
        owner: str, now: datetime, lease_seconds: int = AUDIO_LEASE_SECONDS,
        rpc_deadline_seconds: int = AUDIO_RPC_DEADLINE_SECONDS,
    ) -> TelegramAudioSourceLease | None:
        """Atomically acquire a global slot and a lease for one accepted source epoch."""
        context_id = _identifier(context_id, "context_id")
        draft_id = _identifier(draft_id, "draft_id")
        source_id = _integer(source_id, "source_id", minimum=1)
        input_epoch = _integer(input_epoch, "input_epoch", minimum=1)
        owner = _identifier(owner, "owner")
        now = _aware(now, "now")
        if type(lease_seconds) is not int or lease_seconds <= 0:
            raise ValueError("lease_seconds must be positive")
        if type(rpc_deadline_seconds) is not int or rpc_deadline_seconds <= 0:
            raise ValueError("rpc_deadline_seconds must be positive")
        draft_ref, source_ref = _source_refs(self.client, context_id, draft_id, source_id)
        slot_refs = [_slot_ref(self.client, "0"), _slot_ref(self.client, "1")]

        @firestore.transactional
        def _txn(transaction: Any) -> TelegramAudioSourceLease | None:
            draft_snap = draft_ref.get(transaction=transaction)
            source_snap = source_ref.get(transaction=transaction)
            slot_snaps = [ref.get(transaction=transaction) for ref in slot_refs]
            if not draft_snap.exists or not source_snap.exists:
                return None
            draft = draft_snap.to_dict() or {}
            source = source_snap.to_dict() or {}
            processing = _processing(source)
            text_state = _text_checkpoint_state(
                self.client, transaction, source, context_id=context_id,
                draft_id=draft_id, source_id=source_id, input_epoch=input_epoch,
            )
            if (draft.get("draft_id") != draft_id
                    or draft.get("audio_preview_version") != 1
                    or draft.get("state") != "collecting"
                    or not isinstance(draft.get("ordered_message_ids"), list)
                    or source_id not in draft["ordered_message_ids"]
                    or source.get("message_id") != source_id
                    or source.get("input_epoch") != input_epoch
                    or not (source.get("latest_input_file_id") or source.get("audio_file_id"))
                    or source.get("audio_input_state") in {"awaiting_resend", "transcribed"}
                    or text_state != "absent"
                    or processing.get("stage") in {"failed", "awaiting_resend", "transcribed"}):
                return None
            previous_owner = processing.get("owner")
            previous_fence = processing.get("fence", 0)
            previous_expiry = processing.get("expires_at")
            previous_deadline = processing.get("rpc_deadline_at")
            lease_live = isinstance(previous_expiry, datetime) and previous_expiry > now
            rpc_protected = isinstance(previous_deadline, datetime) and previous_deadline > now
            if previous_owner and (lease_live or rpc_protected):
                if previous_owner != owner or not lease_live:
                    return None
                for slot_ref, slot_snapshot in zip(slot_refs, slot_snaps):
                    slot = slot_snapshot.to_dict() or {} if slot_snapshot.exists else {}
                    if not _matches_holder(
                        source, slot, context_id=context_id, draft_id=draft_id,
                        source_id=source_id, epoch=input_epoch, owner=owner,
                        fence=processing.get("fence"), now=now,
                    ):
                        continue
                    outbox_id = processing.get("lease_check_outbox_id")
                    if not isinstance(outbox_id, str):
                        return None
                    check = _prepare_lease_check(
                        self.client, transaction, outbox_id=outbox_id,
                        context_id=context_id, draft_id=draft_id, source_id=source_id,
                        input_epoch=input_epoch, owner=owner, fence=processing["fence"],
                        slot_id=slot_ref.id, expires_at=previous_expiry,
                        rpc_deadline_at=previous_deadline, now=now,
                    )
                    _write_lease_check(transaction, *check)
                    return _lease_from(context_id, draft_id, source_id, processing)
                return None
            if source.get("input_started_epoch") == input_epoch and source.get("input_started_at"):
                # T024 owns converting this lost, started input into awaiting_resend.
                return None

            chosen = None
            for ref, snapshot in zip(slot_refs, slot_snaps):
                slot = snapshot.to_dict() or {} if snapshot.exists else {}
                slot_owner = slot.get("owner")
                slot_expiry = slot.get("lease_expires_at")
                slot_deadline = slot.get("rpc_deadline_at")
                if not slot_owner or (
                    isinstance(slot_expiry, datetime) and slot_expiry <= now
                    and isinstance(slot_deadline, datetime) and slot_deadline <= now
                ):
                    chosen = ref
                    break
                if (slot.get("context_id") == context_id and slot.get("draft_id") == draft_id
                        and slot.get("source_id") == source_id
                        and slot.get("input_epoch") == input_epoch):
                    if slot_expiry > now or slot_deadline > now:
                        return None
                    chosen = ref
                    break
            if chosen is None:
                return None
            fence = max(_integer(processing.get("fence", 0), "fence"),
                        _integer((slot_snaps[0].to_dict() or {}).get("fence", 0), "slot_fence"),
                        _integer((slot_snaps[1].to_dict() or {}).get("fence", 0), "slot_fence")) + 1
            expires_at = now + timedelta(seconds=lease_seconds)
            rpc_deadline_at = expires_at + timedelta(seconds=rpc_deadline_seconds)
            outbox_id = _check_id(
                context_id, draft_id, source_id, input_epoch, fence, expires_at, rpc_deadline_at,
            )
            processing = {
                "context_id": context_id, "draft_id": draft_id, "source_id": source_id,
                "input_epoch": input_epoch, "owner": owner, "fence": fence,
                "slot_id": chosen.id,
                "expires_at": expires_at, "rpc_deadline_at": rpc_deadline_at,
                "stage": "processing", "safe_failure": None,
                "next_attempt_at": None, "lease_check_outbox_id": outbox_id,
            }
            check = _prepare_lease_check(
                self.client, transaction, outbox_id=outbox_id,
                context_id=context_id, draft_id=draft_id, source_id=source_id,
                input_epoch=input_epoch, owner=owner, fence=fence, slot_id=chosen.id,
                expires_at=expires_at, rpc_deadline_at=rpc_deadline_at, now=now,
            )
            source.update({"audio_processing": processing})
            source["audio_input_state"] = "processing"
            transaction.set(source_ref, source)
            transaction.set(chosen, dict(check[2]))
            _write_lease_check(transaction, *check)
            return _lease_from(context_id, draft_id, source_id, processing)

        return _txn(self.client.transaction(max_attempts=5))

    def is_audio_source_work_current(
        self, lease: TelegramAudioSourceLease, *, now: datetime,
    ) -> bool:
        """Check whether the exact source owner/fence still has an unexpired slot."""
        if not isinstance(lease, TelegramAudioSourceLease):
            return False
        now = _aware(now, "now")
        _, source_ref = _source_refs(self.client, lease.context_id, lease.draft_id, lease.source_id)
        source = source_ref.get().to_dict() or {}
        slot = _slot_ref(self.client, lease.slot_id).get().to_dict() or {}
        return _matches_holder(
            source, slot, context_id=lease.context_id, draft_id=lease.draft_id,
            source_id=lease.source_id, epoch=lease.input_epoch,
            owner=lease.owner, fence=lease.fence, now=now,
        )

    def mark_audio_input_started(
        self, lease: TelegramAudioSourceLease, *, now: datetime,
    ) -> bool:
        """Record first input use separately from claiming a source lease."""
        now = _aware(now, "now")
        _, source_ref = _source_refs(self.client, lease.context_id, lease.draft_id, lease.source_id)
        slot_ref = _slot_ref(self.client, lease.slot_id)

        @firestore.transactional
        def _txn(transaction: Any) -> bool:
            source_snap = source_ref.get(transaction=transaction)
            slot_snap = slot_ref.get(transaction=transaction)
            if not source_snap.exists or not slot_snap.exists:
                return False
            source = source_snap.to_dict() or {}
            slot = slot_snap.to_dict() or {}
            if not _matches_holder(
                source, slot, context_id=lease.context_id, draft_id=lease.draft_id,
                source_id=lease.source_id, epoch=lease.input_epoch,
                owner=lease.owner, fence=lease.fence, now=now,
            ):
                return False
            if source.get("input_started_epoch") == lease.input_epoch:
                return True
            source["input_started_epoch"] = lease.input_epoch
            source["input_started_at"] = now
            transaction.set(source_ref, source)
            return True

        return _txn(self.client.transaction(max_attempts=5))

    def renew_audio_source_work(
        self, lease: TelegramAudioSourceLease, *, now: datetime,
        lease_seconds: int = AUDIO_LEASE_SECONDS,
        rpc_deadline_seconds: int = AUDIO_RPC_DEADLINE_SECONDS,
    ) -> TelegramAudioSourceLease | None:
        """Renew the exact lease and extend its old-RPC protection atomically."""
        now = _aware(now, "now")
        if type(lease_seconds) is not int or lease_seconds <= 0:
            raise ValueError("lease_seconds must be positive")
        if type(rpc_deadline_seconds) is not int or rpc_deadline_seconds <= 0:
            raise ValueError("rpc_deadline_seconds must be positive")
        _, source_ref = _source_refs(self.client, lease.context_id, lease.draft_id, lease.source_id)
        slot_id = lease.slot_id
        slot_ref = _slot_ref(self.client, slot_id)
        @firestore.transactional
        def _txn(transaction: Any) -> TelegramAudioSourceLease | None:
            source_snap = source_ref.get(transaction=transaction)
            slot_snap = slot_ref.get(transaction=transaction)
            if not source_snap.exists or not slot_snap.exists:
                return None
            source = source_snap.to_dict() or {}
            slot = slot_snap.to_dict() or {}
            if not _matches_holder(
                source, slot, context_id=lease.context_id, draft_id=lease.draft_id,
                source_id=lease.source_id, epoch=lease.input_epoch,
                owner=lease.owner, fence=lease.fence, now=now,
            ):
                return None
            processing = _processing(source)
            if (source.get("audio_input_state") in {"awaiting_resend", "transcribed"}
                    or processing.get("stage") in {"failed", "awaiting_resend", "transcribed"}):
                return None
            persisted_expiry = processing.get("expires_at")
            persisted_deadline = processing.get("rpc_deadline_at")
            if not isinstance(persisted_expiry, datetime) or not isinstance(persisted_deadline, datetime):
                return None
            new_expiry = max(persisted_expiry, now + timedelta(seconds=lease_seconds))
            new_deadline = max(
                persisted_deadline,
                new_expiry + timedelta(seconds=rpc_deadline_seconds),
            )
            outbox_id = _check_id(
                lease.context_id, lease.draft_id, lease.source_id,
                lease.input_epoch, lease.fence, new_expiry, new_deadline,
            )
            processing.update({"expires_at": new_expiry, "rpc_deadline_at": new_deadline,
                               "lease_check_outbox_id": outbox_id})
            check = _prepare_lease_check(
                self.client, transaction, outbox_id=outbox_id,
                context_id=lease.context_id, draft_id=lease.draft_id,
                source_id=lease.source_id, input_epoch=lease.input_epoch,
                owner=lease.owner, fence=lease.fence, slot_id=lease.slot_id,
                expires_at=new_expiry, rpc_deadline_at=new_deadline, now=now,
            )
            source["audio_processing"] = processing
            slot.update(check[2])
            transaction.set(source_ref, source)
            transaction.set(slot_ref, slot)
            _write_lease_check(transaction, *check)
            return _lease_from(lease.context_id, lease.draft_id, lease.source_id, processing)

        return _txn(self.client.transaction(max_attempts=5))

    def release_audio_source_work(
        self, lease: TelegramAudioSourceLease, *, now: datetime,
    ) -> bool:
        """Release only a slot still owned by the exact source fence."""
        now = _aware(now, "now")
        _, source_ref = _source_refs(self.client, lease.context_id, lease.draft_id, lease.source_id)
        slot_id = lease.slot_id
        slot_ref = _slot_ref(self.client, slot_id)

        @firestore.transactional
        def _txn(transaction: Any) -> bool:
            source_snap = source_ref.get(transaction=transaction)
            slot_snap = slot_ref.get(transaction=transaction)
            if not source_snap.exists or not slot_snap.exists:
                return False
            source = source_snap.to_dict() or {}
            slot = slot_snap.to_dict() or {}
            processing = _processing(source)
            if not _matches_holder(
                source, slot, context_id=lease.context_id, draft_id=lease.draft_id,
                source_id=lease.source_id, epoch=lease.input_epoch,
                owner=lease.owner, fence=lease.fence, now=now,
            ):
                return False
            active_attempt = processing.get("active_attempt_id")
            rpc_deadline = processing.get("rpc_deadline_at")
            if (active_attempt is not None and isinstance(rpc_deadline, datetime)
                    and rpc_deadline > now):
                return False
            processing.update({"owner": None, "expires_at": None, "rpc_deadline_at": None,
                               "lease_check_outbox_id": None, "active_attempt_id": None})
            source["audio_processing"] = processing
            transaction.set(source_ref, source)
            transaction.set(slot_ref, {"slot_id": slot_id, "released_at": now})
            return True

        return _txn(self.client.transaction(max_attempts=5))

    def audio_source_retry_store(self, lease: TelegramAudioSourceLease) -> TelegramAudioRetryStore:
        """Build the RetryGovernor adapter without creating a queue operation."""
        return TelegramAudioRetryStore(self, lease)

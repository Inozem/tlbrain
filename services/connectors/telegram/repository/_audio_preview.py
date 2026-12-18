"""Transactional source-scoped leases and retry stages for Telegram audio."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
import hashlib
import json
from typing import Any, Mapping

from google.cloud import firestore

from core.integrations.firestore.input_parts import StagedSourceInput
from core.integrations.firestore.outbox import (
    OUTBOX_COLLECTION,
    OutboxTargetKind,
    prepare_outbox_record_in_transaction,
    write_prepared_outbox_record,
)
from core.operations.models import OperationError, OperationStageRecord, StageState
from services.connectors.telegram.models import (
    TelegramAudioSourceLease,
    TelegramAudioTranscriptCommitResult,
    TelegramAudioTextCheckpointState,
)
from services.connectors.telegram.repository._common import SESSIONS, _aware, _document_ref, _identifier, _integer


AUDIO_ADMISSION_SLOTS = "telegram_audio_processing_slots"
AUDIO_LEASE_CHECKS = "telegram_audio_source_checks"
AUDIO_LEASE_SECONDS = 90
AUDIO_RPC_DEADLINE_SECONDS = 180
AUDIO_MAX_FAILURES = 3
AUDIO_STAGE_COLLECTION = "audio_stages"
PREVIEW_DELIVERIES = "telegram_audio_preview_deliveries"
INLINE_TRANSCRIPT_MAX_BYTES = 256 * 1024


@dataclass(frozen=True)
class _TranscriptPublication:
    lease: TelegramAudioSourceLease
    attempt_id: str
    text: str
    encoded: bytes
    digest: str
    manifest_data: dict[str, Any]
    carrier_id: int
    delivery_id: str
    delivery_ref: Any
    metadata: dict[str, Any]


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


def _numbered_retry_preview_is_current(
    draft: Mapping[str, Any], *, context_id: str, draft_id: str,
) -> bool:
    """Allow source work only for the exact accepted legacy recovery composition."""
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


def _slot_ref(client: Any, slot_id: str) -> Any:
    return client.collection(AUDIO_ADMISSION_SLOTS).document(slot_id)


def _check_id(context_id: str, draft_id: str, source_id: int, epoch: int,
              fence: int, expires_at: datetime, rpc_deadline_at: datetime) -> str:
    bound = "\0".join((context_id, draft_id, str(source_id), str(epoch), str(fence),
                        expires_at.isoformat(), rpc_deadline_at.isoformat()))
    return "tgaudiocheck-" + hashlib.sha256(bound.encode("utf-8")).hexdigest()


def _transcript_delivery_id(context_id: str, draft_id: str, source_id: int,
                           epoch: int, digest: str, carrier_id: int) -> str:
    canonical = json.dumps(
        [context_id, draft_id, source_id, epoch, digest, carrier_id],
        ensure_ascii=False, separators=(",", ":"),
    ).encode("utf-8")
    return "tgaudiodelivery-" + hashlib.sha256(canonical).hexdigest()


def _accepted_audio_carrier(source: Mapping[str, Any]) -> int | None:
    """Return the exact bot-chat message currently carrying this logical audio."""
    value = source.get("latest_input_message_id")
    if value is None:
        value = source.get("accepted_audio_message_id")
    if value is None:
        value = source.get("message_id")
    return value if type(value) is int and value > 0 else None


def _existing_transcript_publication(
    client: Any, source: Mapping[str, Any], *, context_id: str, draft_id: str,
    source_id: int, input_epoch: int, text: str, manifest_data: Mapping[str, Any],
    digest: str, carrier_id: int, transaction: Any = None,
) -> bool:
    """Recognize the exact prior commit without needing current work authority."""
    if source.get("message_id") != source_id or source.get("input_epoch") != input_epoch:
        return False
    try:
        if _read_source_transcript(
            client, None, source, context_id=context_id, draft_id=draft_id,
            source_id=source_id, input_epoch=input_epoch,
        ) != text:
            return False
    except (LookupError, TypeError, UnicodeError, ValueError):
        return False
    if type(carrier_id) is not int or carrier_id < 1:
        return False
    from services.connectors.telegram.audio_preview import prepare_transcript_manifest

    try:
        expected_manifest = prepare_transcript_manifest(
            text, context_id=context_id, draft_id=draft_id, source_id=source_id,
            input_epoch=input_epoch, accepted_audio_message_id=carrier_id,
            original_time_label=manifest_data.get("original_time_label"),
        ).to_dict()
    except (TypeError, ValueError):
        return False
    if dict(manifest_data) != expected_manifest:
        return False
    delivery_id = _transcript_delivery_id(
        context_id, draft_id, source_id, input_epoch, digest, carrier_id,
    )
    expected_companion = {
        "outbox_id": delivery_id, "context_id": context_id,
        "draft_id": draft_id, "source_id": source_id,
        "input_epoch": input_epoch, "transcript_sha256": digest,
        "accepted_audio_message_id": carrier_id,
    }
    if (source.get("transcription_response_manifest") != dict(manifest_data)
            or source.get("transcription_delivery_outbox_id") != delivery_id):
        return False
    companion_ref = client.collection(PREVIEW_DELIVERIES).document(delivery_id)
    task_ref = client.collection(OUTBOX_COLLECTION).document(delivery_id)
    companion = (companion_ref.get() if transaction is None
                 else companion_ref.get(transaction=transaction))
    task = task_ref.get() if transaction is None else task_ref.get(transaction=transaction)
    if not companion.exists or not task.exists:
        return False
    companion_data = companion.to_dict() or {}
    task_data = task.to_dict() or {}
    return (
        companion_data == expected_companion
        and task_data.get("outbox_id") == delivery_id
        and task_data.get("target_kind") == OutboxTargetKind.TELEGRAM_DISPATCH.value
        and task_data.get("generation") == input_epoch
        and task_data.get("context_id") == context_id
        and isinstance(task_data.get("schedule_at"), datetime)
        and task_data.get("operation_id") is None
        and task_data.get("notification_id") is None
    )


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
    if source.get("message_id") != source_id or source.get("input_epoch") != input_epoch:
        return "invalid"
    try:
        _read_source_transcript(
            client, transaction, source, context_id=context_id, draft_id=draft_id,
            source_id=source_id, input_epoch=input_epoch, require_committed=False,
        )
        return "verified"
    except LookupError:
        committed = (source.get("audio_input_state") == "transcribed"
                     or source.get("transcription_state") == "completed")
        return "invalid" if committed else "absent"
    except (TypeError, UnicodeError, ValueError):
        return "invalid"


def _read_source_transcript(
    client: Any, transaction: Any, source: Mapping[str, Any], *,
    context_id: str, draft_id: str, source_id: int, input_epoch: int | None,
    require_committed: bool = True,
) -> str:
    """Resolve legacy/new inline or complete T005 parts and verify integrity."""
    if source.get("message_id") != source_id:
        raise ValueError("transcript source message ID does not match its record")
    inline = source.get("transcription_text")
    input_ref = source.get("transcription_ref")
    committed = (source.get("audio_input_state") == "transcribed"
                 or source.get("transcription_state") == "completed")
    if require_committed and not committed:
        raise LookupError("transcript publication is not complete")
    if inline is None and input_ref is None:
        raise LookupError("transcript has not been committed")
    if inline is not None and input_ref is not None:
        raise ValueError("transcript must have exactly one storage representation")
    if input_epoch is None:
        legacy_epochless = (committed and isinstance(inline, str) and input_ref is None
                            and source.get("input_epoch") is None)
        if not legacy_epochless:
            raise ValueError("only a legacy completed inline transcript may omit its epoch")
    elif type(input_epoch) is not int or input_epoch < 1 or source.get("input_epoch") != input_epoch:
        raise ValueError("transcript source input epoch does not match")
    if inline is not None:
        if (not isinstance(inline, str)
                or (not inline if input_epoch is None else not inline.strip())):
            raise ValueError("transcript inline text is empty or malformed")
        encoded = inline.encode("utf-8")
    elif input_ref is not None:
        if not isinstance(input_ref, str) or not input_ref:
            raise ValueError("transcript parts reference is malformed")
        from core.integrations.firestore.input_parts import read_source_input_parts

        encoded = read_source_input_parts(
            client, input_ref, context_id=context_id, draft_id=draft_id,
            source_id=source_id, input_epoch=input_epoch, transaction=transaction,
        )
        inline = encoded.decode("utf-8")
        if not inline.strip():
            raise ValueError("transcript parts decode to empty text")
    else:
        raise LookupError("transcript has not been committed")

    digest = source.get("transcription_digest")
    length = source.get("transcription_byte_length")
    # Historical completed checkpoints predate source refs and integrity fields.
    legacy_inline = input_epoch is None and inline is not None and input_ref is None
    if legacy_inline and digest is None and length is None:
        return inline
    if (digest != hashlib.sha256(encoded).hexdigest()
            or type(length) is not int or length != len(encoded)):
        raise ValueError("transcript integrity metadata does not match its bytes")
    return inline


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
    category = error.category if isinstance(error.category, str) else "execution"
    service = error.service if isinstance(error.service, str) else None
    return {
        "code": "audio_stage_error",
        "category": category if category in categories else "execution",
        "message": "Audio processing failed",
        "retryable": bool(error.retryable),
        "service": service if service in services else None,
        "stage": error.stage if isinstance(error.stage, str) and len(error.stage) <= 100 else None,
        "sanitized_message": None, "occurred_at": error.occurred_at,
        "failures": None, "operation_id": None,
    }


def _safe_failure_reason(error: OperationError | None) -> str | None:
    """Normalize an error class and category for a user prompt, without its text."""
    if error is None:
        return None
    code = error.code.casefold() if isinstance(error.code, str) else ""
    category = error.category if isinstance(error.category, str) else "execution"
    service = error.service if isinstance(error.service, str) else None
    if code == "telegramaudioinputerror":
        return "audio input validation"
    if code in {"telegramapierror", "filenotfounderror"}:
        return "audio download"
    if service == "gemini" or category in {"billing", "quota", "rate_limited"}:
        return "transcription service"
    return None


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
            processing["safe_failure_reason"] = _safe_failure_reason(error)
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
                               "safe_failure_reason": _safe_failure_reason(error),
                               "next_attempt_at": None})
            source["audio_processing"] = processing
            transaction.set(self.source_ref, source)
            return True

        return _txn(self.client.transaction(max_attempts=5))


class _TelegramAudioPreviewMixin:
    def ensure_numbered_retry_preview_manifest(
        self, context_id: str, draft_id: str, source_id: int, *, now: datetime,
    ) -> dict[str, Any] | None:
        """Prepare metadata-only preview parts for a committed legacy transcript."""
        context_id = _identifier(context_id, "context_id")
        draft_id = _identifier(draft_id, "draft_id")
        source_id = _integer(source_id, "source_id", minimum=1)
        now = _aware(now, "now")
        draft_ref, source_ref = _source_refs(self.client, context_id, draft_id, source_id)

        @firestore.transactional
        def _txn(transaction: Any) -> dict[str, Any] | None:
            draft_snapshot = draft_ref.get(transaction=transaction)
            source_snapshot = source_ref.get(transaction=transaction)
            if not draft_snapshot.exists or not source_snapshot.exists:
                return None
            draft = draft_snapshot.to_dict() or {}
            source = source_snapshot.to_dict() or {}
            requirement = draft.get("numbered_retry_preview_requirement")
            if (not isinstance(requirement, Mapping)
                    or requirement.get("context_id") != context_id
                    or requirement.get("draft_id") != draft_id
                    or requirement.get("manifest_digest") != draft.get("manifest_digest")
                    or requirement.get("ordered_message_ids") != draft.get("ordered_message_ids")
                    or requirement.get("save_intent_id") != draft.get("immutable_save_intent_id")
                    or requirement.get("state") != "awaiting_preview"
                    or source_id not in requirement.get("ordered_message_ids", ())
                    or source.get("message_id") != source_id
                    or source.get("transcription_state") != "completed"):
                return None
            existing = source.get("transcription_response_manifest")
            if isinstance(existing, Mapping):
                return dict(existing)
            try:
                text = _read_source_transcript(
                    self.client, transaction, source, context_id=context_id,
                    draft_id=draft_id, source_id=source_id, input_epoch=None,
                )
                if not isinstance(text, str) or not text.strip():
                    return None
                from services.connectors.telegram.audio_preview import prepare_transcript_manifest

                epoch = source.get("input_epoch")
                if type(epoch) is not int or epoch < 1:
                    epoch = 1
                carrier_id = _accepted_audio_carrier(source) or source_id
                manifest = prepare_transcript_manifest(
                    text, context_id=context_id, draft_id=draft_id,
                    source_id=source_id, input_epoch=epoch,
                    accepted_audio_message_id=carrier_id,
                    original_time_label=source.get("original_time_label"),
                ).to_dict()
            except (LookupError, TypeError, UnicodeError, ValueError):
                return None
            source.update({
                "input_epoch": epoch,
                "latest_input_message_id": carrier_id,
                "transcription_digest": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                "transcription_byte_length": len(text.encode("utf-8")),
                "transcription_response_manifest": manifest,
                "numbered_retry_preview_manifest_at": now,
            })
            transaction.set(source_ref, source)
            return manifest

        return _txn(self.client.transaction(max_attempts=5))

    def ensure_numbered_retry_preview_work(
        self, context_id: str, draft_id: str, source_id: int, *, now: datetime,
    ) -> str | None:
        """Enqueue exact cached transcript preview work for a numbered retry."""
        context_id = _identifier(context_id, "context_id")
        draft_id = _identifier(draft_id, "draft_id")
        source_id = _integer(source_id, "source_id", minimum=1)
        now = _aware(now, "now")
        manifest = self.ensure_numbered_retry_preview_manifest(
            context_id, draft_id, source_id, now=now,
        )
        if not isinstance(manifest, Mapping):
            return None
        draft_ref, source_ref = _source_refs(self.client, context_id, draft_id, source_id)

        @firestore.transactional
        def _txn(transaction: Any) -> str | None:
            draft_snapshot = draft_ref.get(transaction=transaction)
            source_snapshot = source_ref.get(transaction=transaction)
            if not draft_snapshot.exists or not source_snapshot.exists:
                return None
            draft = draft_snapshot.to_dict() or {}
            source = source_snapshot.to_dict() or {}
            recovery = draft.get("numbered_retry_preview_requirement")
            if (not _numbered_retry_preview_is_current(
                    draft, context_id=context_id, draft_id=draft_id,
                ) or not isinstance(recovery, Mapping)
                    or recovery.get("state") != "awaiting_preview"
                    or source.get("message_id") != source_id
                    or source.get("transcription_state") != "completed"
                    or source.get("transcription_response_manifest") != dict(manifest)):
                return None
            epoch = source.get("input_epoch")
            if type(epoch) is not int or epoch < 1:
                return None
            try:
                text = _read_source_transcript(
                    self.client, transaction, source, context_id=context_id,
                    draft_id=draft_id, source_id=source_id, input_epoch=epoch,
                    require_committed=True,
                )
            except (LookupError, TypeError, UnicodeError, ValueError):
                return None
            if not isinstance(text, str) or not text.strip():
                return None
            operation_id = audio_source_operation_id(context_id, draft_id, source_id, epoch)
            retry_id = recovery.get("retry_operation_id")
            if not isinstance(retry_id, str) or not retry_id:
                return None
            identity = hashlib.sha256(
                f"{context_id}\0{draft_id}\0{source_id}\0{epoch}\0{retry_id}".encode("utf-8")
            ).hexdigest()
            outbox_id = "tg-preview-source-" + identity
            prepared = prepare_outbox_record_in_transaction(
                self.client, transaction, outbox_id,
                target_kind=OutboxTargetKind.TELEGRAM_DISPATCH,
                generation=epoch, schedule_at=now, now=now,
                context_id=context_id, operation_id=operation_id,
            )
            write_prepared_outbox_record(transaction, prepared)
            return outbox_id

        return _txn(self.client.transaction(max_attempts=5))

    def read_audio_source_transcript(
        self, context_id: str, draft_id: str, source_id: int, input_epoch: int | None,
    ) -> str | None:
        """Return verified text; ``None`` epoch is only for old inline checkpoints."""
        context_id = _identifier(context_id, "context_id")
        draft_id = _identifier(draft_id, "draft_id")
        source_id = _integer(source_id, "source_id", minimum=1)
        if input_epoch is not None:
            input_epoch = _integer(input_epoch, "input_epoch", minimum=1)
        _, source_ref = _source_refs(self.client, context_id, draft_id, source_id)
        snapshot = source_ref.get()
        if not snapshot.exists:
            return None
        source = snapshot.to_dict() or {}
        if source.get("message_id") != source_id:
            return None
        try:
            return _read_source_transcript(
                self.client, None, source, context_id=context_id, draft_id=draft_id,
                source_id=source_id, input_epoch=input_epoch,
            )
        except LookupError:
            return None
        except (TypeError, UnicodeError, ValueError):
            return None

    def commit_audio_source_transcript(
        self, lease: TelegramAudioSourceLease, *, attempt_id: str, text: str,
        manifest: Any, now: datetime,
    ) -> TelegramAudioTranscriptCommitResult:
        """Atomically publish an immutable source transcript and delivery intent.

        Only a transaction that creates the committed checkpoint returns NEW.
        Replays read and verify the existing checkpoint, including after lease loss.
        """
        if not isinstance(lease, TelegramAudioSourceLease):
            raise ValueError("audio source lease is invalid")
        attempt_id = _identifier(attempt_id, "attempt_id")
        now = _aware(now, "now")
        publication = self._validated_transcript_publication(
            lease, attempt_id=attempt_id, text=text, manifest=manifest,
        )
        if self._has_transcript_replay(publication):
            return TelegramAudioTranscriptCommitResult.EXISTING

        staged = None
        staged_file_id = None
        if len(publication.encoded) > INLINE_TRANSCRIPT_MAX_BYTES:
            staged_result = self._stage_transcript_parts(publication, now=now)
            if staged_result is None:
                return TelegramAudioTranscriptCommitResult.STALE
            staged, staged_file_id = staged_result
        return self._publish_transcript_transaction(
            publication, staged=staged, staged_file_id=staged_file_id, now=now,
        )

    def _validated_transcript_publication(
        self, lease: TelegramAudioSourceLease, *, attempt_id: str, text: str,
        manifest: Any,
    ) -> _TranscriptPublication:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("transcription text must contain non-whitespace text")

        encoded = text.encode("utf-8")
        digest = hashlib.sha256(encoded).hexdigest()
        manifest_data = manifest.to_dict() if callable(getattr(manifest, "to_dict", None)) else None
        if not isinstance(manifest_data, dict):
            raise ValueError("transcript response manifest is invalid")
        if (manifest_data.get("context_id") != lease.context_id
                or manifest_data.get("draft_id") != lease.draft_id
                or manifest_data.get("source_id") != lease.source_id
                or manifest_data.get("input_epoch") != lease.input_epoch
                or manifest_data.get("transcript_sha256") != digest
                or manifest_data.get("transcript_byte_length") != len(encoded)):
            raise ValueError("transcript response manifest does not match source text")

        carrier_id = manifest_data.get("accepted_audio_message_id")
        if type(carrier_id) is not int or carrier_id < 1:
            raise ValueError("transcript response manifest has no accepted audio carrier")
        from services.connectors.telegram.audio_preview import prepare_transcript_manifest

        expected_manifest = prepare_transcript_manifest(
            text, context_id=lease.context_id, draft_id=lease.draft_id,
            source_id=lease.source_id, input_epoch=lease.input_epoch,
            accepted_audio_message_id=carrier_id,
            original_time_label=manifest_data.get("original_time_label"),
        ).to_dict()
        if manifest_data != expected_manifest:
            raise ValueError("transcript response manifest is not canonical for its text")

        delivery_id = _transcript_delivery_id(
            lease.context_id, lease.draft_id, lease.source_id, lease.input_epoch,
            digest, carrier_id,
        )
        return _TranscriptPublication(
            lease=lease, attempt_id=attempt_id, text=text, encoded=encoded,
            digest=digest, manifest_data=manifest_data, carrier_id=carrier_id,
            delivery_id=delivery_id,
            delivery_ref=self.client.collection(PREVIEW_DELIVERIES).document(delivery_id),
            metadata={
                "outbox_id": delivery_id, "context_id": lease.context_id,
                "draft_id": lease.draft_id, "source_id": lease.source_id,
                "input_epoch": lease.input_epoch, "transcript_sha256": digest,
                "accepted_audio_message_id": carrier_id,
            },
        )

    def _has_transcript_replay(self, publication: _TranscriptPublication) -> bool:
        lease = publication.lease
        _, source_ref = _source_refs(
            self.client, lease.context_id, lease.draft_id, lease.source_id,
        )
        source = source_ref.get().to_dict() or {}
        return _existing_transcript_publication(
            self.client, source, context_id=lease.context_id,
            draft_id=lease.draft_id, source_id=lease.source_id,
            input_epoch=lease.input_epoch, text=publication.text,
            manifest_data=publication.manifest_data, digest=publication.digest,
            carrier_id=publication.carrier_id,
        )

    def _stage_transcript_parts(
        self, publication: _TranscriptPublication, *, now: datetime,
    ) -> tuple[StagedSourceInput, str] | None:
        lease = publication.lease
        # This preflight is deliberately read-only and cheaper than the final
        # authority check. Staged parts remain immutable and unready until commit.
        staged_file_id = self._audio_transcript_publication_current(
            lease, attempt_id=publication.attempt_id,
            carrier_id=publication.carrier_id, now=now,
        )
        if staged_file_id is None:
            return None

        from core.integrations.firestore.input_parts import (
            stage_source_input_parts,
            verify_staged_source_input_parts,
        )

        staged = stage_source_input_parts(
            self.client, context_id=lease.context_id, draft_id=lease.draft_id,
            source_id=lease.source_id, input_epoch=lease.input_epoch,
            payload=publication.encoded,
        )
        if verify_staged_source_input_parts(self.client, staged) != publication.encoded:
            raise ValueError("staged transcript parts do not reconstruct the source text")
        return staged, staged_file_id

    def _publish_transcript_transaction(
        self, publication: _TranscriptPublication, *, staged: Any,
        staged_file_id: str | None, now: datetime,
    ) -> TelegramAudioTranscriptCommitResult:
        lease = publication.lease
        context_ref = _document_ref(self.client, f"{SESSIONS}/{lease.context_id}")
        draft_ref, source_ref = _source_refs(
            self.client, lease.context_id, lease.draft_id, lease.source_id,
        )
        slot_ref = _slot_ref(self.client, lease.slot_id)
        stage_ref = _stage_ref(
            self.client, lease.context_id, lease.draft_id, lease.source_id,
            lease.input_epoch, "transcribe",
        )
        @firestore.transactional
        def _txn(transaction: Any) -> TelegramAudioTranscriptCommitResult:
            # Read every authority and identity before any write. The parts helper
            # performs its own final transactional reads before setting ready.
            context_snap = context_ref.get(transaction=transaction)
            draft_snap = draft_ref.get(transaction=transaction)
            source_snap = source_ref.get(transaction=transaction)
            slot_snap = slot_ref.get(transaction=transaction)
            stage_snap = stage_ref.get(transaction=transaction)
            if not source_snap.exists:
                return TelegramAudioTranscriptCommitResult.STALE
            source = source_snap.to_dict() or {}

            # A completed record is an idempotent read, even when this caller's
            # lease was lost after the earlier transaction committed.
            committed = (source.get("audio_input_state") == "transcribed"
                         or source.get("transcription_state") == "completed")
            existing_manifest = source.get("transcription_response_manifest")
            existing_state = _text_checkpoint_state(
                self.client, transaction, source, context_id=lease.context_id,
                draft_id=lease.draft_id, source_id=lease.source_id,
                input_epoch=lease.input_epoch,
            )
            if committed:
                if (existing_state == "verified"
                        and isinstance(existing_manifest, Mapping)
                        and _existing_transcript_publication(
                            self.client, source, context_id=lease.context_id,
                            draft_id=lease.draft_id, source_id=lease.source_id,
                            input_epoch=lease.input_epoch, text=publication.text,
                            manifest_data=existing_manifest, digest=publication.digest,
                            carrier_id=publication.carrier_id, transaction=transaction,
                        )
                        and dict(existing_manifest) == publication.manifest_data):
                    return TelegramAudioTranscriptCommitResult.EXISTING
                return TelegramAudioTranscriptCommitResult.STALE
            if existing_state != "absent":
                return TelegramAudioTranscriptCommitResult.STALE
            if not all(snap.exists for snap in (context_snap, draft_snap, slot_snap, stage_snap)):
                return TelegramAudioTranscriptCommitResult.STALE
            draft = draft_snap.to_dict() or {}
            numbered_recovery = _numbered_retry_preview_is_current(
                draft, context_id=lease.context_id, draft_id=lease.draft_id,
            )
            slot = slot_snap.to_dict() or {}
            stage_record = _stage_from(stage_snap.to_dict() or {})
            processing = _processing(source)
            expected_carrier = _accepted_audio_carrier(source)
            current_file_id = source.get("latest_input_file_id") or source.get("audio_file_id")
            if (not _matches_holder(
                    source, slot, context_id=lease.context_id, draft_id=lease.draft_id,
                    source_id=lease.source_id, epoch=lease.input_epoch,
                    owner=lease.owner, fence=lease.fence, now=now,
                )
                    or processing.get("slot_id") != lease.slot_id
                    or processing.get("active_attempt_id") != publication.attempt_id
                    or stage_record.in_flight_attempt_id != publication.attempt_id
                    or stage_record.state is not StageState.RUNNING
                    or draft.get("draft_id") != lease.draft_id
                    or (draft.get("state") != "collecting" and not numbered_recovery)
                    or (draft.get("audio_preview_version") != 1 and not numbered_recovery)
                    or not isinstance(draft.get("ordered_message_ids"), list)
                    or lease.source_id not in draft["ordered_message_ids"]
                    or source.get("message_id") != lease.source_id
                    or source.get("input_epoch") != lease.input_epoch
                    or expected_carrier != publication.carrier_id
                    or not current_file_id
                    or (staged_file_id is not None and current_file_id != staged_file_id)
                    or source.get("transcription_state") not in {"not_required", "pending", "processing"}):
                return TelegramAudioTranscriptCommitResult.STALE

            prepared_outbox = prepare_outbox_record_in_transaction(
                self.client, transaction, publication.delivery_id,
                target_kind=OutboxTargetKind.TELEGRAM_DISPATCH,
                generation=lease.input_epoch, schedule_at=now, now=now,
                context_id=lease.context_id,
            )
            if prepared_outbox[3] is False:
                # A stable ID can only be replayed with the complete same commit.
                return TelegramAudioTranscriptCommitResult.STALE
            delivery_snap = publication.delivery_ref.get(transaction=transaction)
            if delivery_snap.exists:
                return TelegramAudioTranscriptCommitResult.STALE

            # Read the ready marker and every staged part before the first write.
            if staged is not None:
                from core.integrations.firestore.input_parts import publish_source_input_manifest
                publish_source_input_manifest(self.client, transaction, staged)

            source.update({
                "transcription_state": "completed", "transcription_error": None,
                "transcription_digest": publication.digest,
                "transcription_byte_length": len(publication.encoded),
                "transcription_response_manifest": publication.manifest_data,
                "transcription_delivery_outbox_id": publication.delivery_id,
                "audio_input_state": "transcribed",
            })
            if staged is None:
                source["transcription_text"] = publication.text
                source.pop("transcription_ref", None)
            else:
                source["transcription_text"] = None
                source["transcription_ref"] = staged.input_ref
            write_prepared_outbox_record(transaction, prepared_outbox)
            transaction.set(publication.delivery_ref, publication.metadata)
            transaction.set(source_ref, source)
            return TelegramAudioTranscriptCommitResult.NEW

        return _txn(self.client.transaction(max_attempts=5))

    def _audio_transcript_publication_current(
        self, lease: TelegramAudioSourceLease, *, attempt_id: str,
        carrier_id: int, now: datetime,
    ) -> str | None:
        """Cheap read-only freshness check before staging immutable text parts."""
        context_ref = _document_ref(self.client, f"{SESSIONS}/{lease.context_id}")
        draft_ref, source_ref = _source_refs(
            self.client, lease.context_id, lease.draft_id, lease.source_id,
        )
        source = source_ref.get().to_dict() or {}
        draft = draft_ref.get().to_dict() or {}
        context_exists = context_ref.get().exists
        slot = _slot_ref(self.client, lease.slot_id).get().to_dict() or {}
        stage_snapshot = _stage_ref(
            self.client, lease.context_id, lease.draft_id, lease.source_id,
            lease.input_epoch, "transcribe",
        ).get()
        processing = _processing(source)
        numbered_recovery = _numbered_retry_preview_is_current(
            draft, context_id=lease.context_id, draft_id=lease.draft_id,
        )
        file_id = source.get("latest_input_file_id") or source.get("audio_file_id")
        current = (
            context_exists
            and
            stage_snapshot.exists
            and _matches_holder(
                source, slot, context_id=lease.context_id, draft_id=lease.draft_id,
                source_id=lease.source_id, epoch=lease.input_epoch,
                owner=lease.owner, fence=lease.fence, now=now,
            )
            and processing.get("active_attempt_id") == attempt_id
            and _stage_from(stage_snapshot.to_dict() or {}).in_flight_attempt_id == attempt_id
            and draft.get("draft_id") == lease.draft_id
            and (draft.get("state") == "collecting" or numbered_recovery)
            and (draft.get("audio_preview_version") == 1 or numbered_recovery)
            and lease.source_id in draft.get("ordered_message_ids", [])
            and source.get("input_epoch") == lease.input_epoch
            and _accepted_audio_carrier(source) == carrier_id
            and isinstance(file_id, str) and bool(file_id)
        )
        return file_id if current else None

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
            numbered_recovery = _numbered_retry_preview_is_current(
                draft, context_id=context_id, draft_id=draft_id,
            )
            processing = _processing(source)
            text_state = _text_checkpoint_state(
                self.client, transaction, source, context_id=context_id,
                draft_id=draft_id, source_id=source_id, input_epoch=input_epoch,
            )
            if (draft.get("draft_id") != draft_id
                    or (draft.get("audio_preview_version") != 1 and not numbered_recovery)
                    or (draft.get("state") != "collecting" and not numbered_recovery)
                    or not isinstance(draft.get("ordered_message_ids"), list)
                    or source_id not in draft["ordered_message_ids"]
                    or source.get("message_id") != source_id
                    or source.get("input_epoch") != input_epoch
                    or source.get("audio_local_retry_forwarding_request_id") is not None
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

    def current_audio_source_lease(
        self, context_id: str, draft_id: str, source_id: int, input_epoch: int, *,
        now: datetime,
    ) -> TelegramAudioSourceLease | None:
        """Read an active exact-source lease for redelivery of its named check.

        Callers may publish the check outbox ID, but must not use this lease to
        begin input or provider work from another worker process.
        """
        context_id = _identifier(context_id, "context_id")
        draft_id = _identifier(draft_id, "draft_id")
        source_id = _integer(source_id, "source_id", minimum=1)
        input_epoch = _integer(input_epoch, "input_epoch", minimum=1)
        now = _aware(now, "now")
        _, source_ref = _source_refs(self.client, context_id, draft_id, source_id)
        source = source_ref.get().to_dict() or {}
        processing = _processing(source)
        if (source.get("message_id") != source_id
                or source.get("input_epoch") != input_epoch
                or processing.get("context_id") != context_id
                or processing.get("draft_id") != draft_id
                or processing.get("source_id") != source_id
                or processing.get("input_epoch") != input_epoch):
            return None
        slot_id = processing.get("slot_id")
        if not isinstance(slot_id, str) or not slot_id:
            return None
        slot = _slot_ref(self.client, slot_id).get().to_dict() or {}
        if not _matches_holder(
            source, slot, context_id=context_id, draft_id=draft_id,
            source_id=source_id, epoch=input_epoch, owner=processing.get("owner"),
            fence=processing.get("fence"), now=now,
        ):
            return None
        try:
            return _lease_from(context_id, draft_id, source_id, processing)
        except (KeyError, TypeError, ValueError):
            return None

    def mark_audio_input_started(
        self, lease: TelegramAudioSourceLease, *, now: datetime,
        local_input_instance: str | None = None,
    ) -> bool:
        """Record first input use separately from claiming a source lease."""
        now = _aware(now, "now")
        if (local_input_instance is not None
                and (not isinstance(local_input_instance, str)
                     or not local_input_instance or len(local_input_instance) > 200)):
            raise ValueError("local_input_instance must be an opaque nonempty string or None")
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
                if (local_input_instance is not None
                        and source.get("local_input_instance") != local_input_instance):
                    source["local_input_instance"] = local_input_instance
                    transaction.set(source_ref, source)
                return True
            source["input_started_epoch"] = lease.input_epoch
            source["input_started_at"] = now
            if local_input_instance is not None:
                source["local_input_instance"] = local_input_instance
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

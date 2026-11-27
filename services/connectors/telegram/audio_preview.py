"""Prepare and publish bounded Telegram audio transcript previews.

Manifest construction stays pure so the repository can persist stable identities
alongside verified transcript text. The runtime coordinates fenced source work
and sends the resulting preview notifications after commit.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import logging
import asyncio
import threading
from collections import OrderedDict
from typing import Any, Callable, Mapping
from uuid import uuid4


MAX_TELEGRAM_TEXT_LENGTH = 4_000
FALLBACK_PREFIX_ALLOWANCE = 192
MAX_PREPARED_REPLY_LENGTH = MAX_TELEGRAM_TEXT_LENGTH - FALLBACK_PREFIX_ALLOWANCE
_NUMBERING_HEADROOM = 32
_CHUNK_TEXT_LENGTH = MAX_PREPARED_REPLY_LENGTH - _NUMBERING_HEADROOM
logger = logging.getLogger(__name__)
_LOCAL_AUDIO_CACHE_MAX_BYTES = 20 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class TranscriptPart:
    """One transient numbered Telegram body and its source text range."""

    part_number: int
    text: str
    body: str
    text_start: int
    text_end: int


@dataclass(frozen=True, slots=True)
class TranscriptPartManifest:
    """Bounded metadata for one expected reply; transcript text stays external."""

    part_number: int
    notification_id: str
    text_start: int
    text_end: int
    body_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "part_number": self.part_number,
            "notification_id": self.notification_id,
            "text_start": self.text_start,
            "text_end": self.text_end,
            "body_sha256": self.body_sha256,
        }


@dataclass(frozen=True, slots=True)
class TranscriptManifest:
    """Expected preview replies bound to one accepted audio generation."""

    context_id: str
    draft_id: str
    source_id: int
    input_epoch: int
    transcript_sha256: str
    transcript_byte_length: int
    transcript_char_length: int
    accepted_audio_message_id: int
    original_time_label: str | None
    parts: tuple[TranscriptPartManifest, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return the bounded persistence projection, excluding transcript text."""
        return {
            "context_id": self.context_id,
            "draft_id": self.draft_id,
            "source_id": self.source_id,
            "input_epoch": self.input_epoch,
            "transcript_sha256": self.transcript_sha256,
            "transcript_byte_length": self.transcript_byte_length,
            "transcript_char_length": self.transcript_char_length,
            "accepted_audio_message_id": self.accepted_audio_message_id,
            "original_time_label": self.original_time_label,
            "parts": [part.to_dict() for part in self.parts],
        }


@dataclass(frozen=True, slots=True)
class TelegramAudioPreviewResult:
    """Machine-readable source-task disposition for the dispatch adapter."""

    status: str
    source_work_id: str | None
    retryable: bool = False

    def __bool__(self) -> bool:
        return not self.retryable


def split_transcript(text: str) -> tuple[TranscriptPart, ...]:
    """Split verified transcript text into deterministic, numbered plain text.

    The single-part form remains byte-for-byte the original text. Multipart
    bodies reserve space for numbering and preserve the transcript exactly in
    ``part.text`` so concatenating the text fields reconstructs the input.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("transcript text must contain non-whitespace text")
    if len(text) <= MAX_PREPARED_REPLY_LENGTH:
        return (TranscriptPart(1, text, text, 0, len(text)),)

    chunks = [
        text[start:start + _CHUNK_TEXT_LENGTH]
        for start in range(0, len(text), _CHUNK_TEXT_LENGTH)
    ]
    count = len(chunks)
    result: list[TranscriptPart] = []
    offset = 0
    for number, chunk in enumerate(chunks, start=1):
        # The conservative reserve keeps room for a large part count while the
        # actual visible header remains compact and deterministic.
        body = f"({number}/{count})\n{chunk}"
        if len(body) > MAX_PREPARED_REPLY_LENGTH:
            raise AssertionError("numbered transcript part exceeds prepared reply limit")
        result.append(TranscriptPart(number, chunk, body, offset, offset + len(chunk)))
        offset += len(chunk)
    return tuple(result)


def prepare_transcript_manifest(
    text: str,
    *,
    context_id: str,
    draft_id: str,
    source_id: int,
    input_epoch: int,
    accepted_audio_message_id: int,
    original_time_label: str | None = None,
) -> TranscriptManifest:
    """Derive stable part identities from full transcript and accepted target.

    The digest is calculated from the complete UTF-8 transcript. Notification
    IDs intentionally omit draft revision/composition, so unchanged source
    generations keep their delivery identities as the draft grows.
    """
    for value, name in ((context_id, "context_id"), (draft_id, "draft_id")):
        if not isinstance(value, str) or not value or any(ord(ch) < 32 for ch in value):
            raise ValueError(f"{name} must be a nonempty safe string")
    for value, name in (
        (source_id, "source_id"),
        (input_epoch, "input_epoch"),
        (accepted_audio_message_id, "accepted_audio_message_id"),
    ):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if original_time_label is not None and not isinstance(original_time_label, str):
        raise ValueError("original_time_label must be text or None")

    encoded = text.encode("utf-8") if isinstance(text, str) else b""
    if not encoded or not text.strip():
        raise ValueError("transcript text must contain non-whitespace text")
    digest = hashlib.sha256(encoded).hexdigest()
    split = split_transcript(text)
    part_manifest: list[TranscriptPartManifest] = []
    for part in split:
        identity = json.dumps(
            [context_id, draft_id, source_id, input_epoch, digest,
             accepted_audio_message_id, part.part_number],
            ensure_ascii=False, separators=(",", ":"),
        ).encode("utf-8")
        notification_id = "tgaudiopreview-" + hashlib.sha256(identity).hexdigest()
        part_manifest.append(TranscriptPartManifest(
            part_number=part.part_number,
            notification_id=notification_id,
            text_start=part.text_start,
            text_end=part.text_end,
            body_sha256=hashlib.sha256(part.body.encode("utf-8")).hexdigest(),
        ))

    return TranscriptManifest(
        context_id=context_id,
        draft_id=draft_id,
        source_id=source_id,
        input_epoch=input_epoch,
        transcript_sha256=digest,
        transcript_byte_length=len(encoded),
        transcript_char_length=len(text),
        accepted_audio_message_id=accepted_audio_message_id,
        original_time_label=original_time_label,
        parts=tuple(part_manifest),
    )


class _PreviewClock:
    def __init__(self, clock: Callable[[], datetime]) -> None:
        self._clock = clock

    def now(self) -> datetime:
        return self._clock()


@dataclass
class _SourceExecution:
    work: tuple[Any, ...]
    source: Mapping[str, Any]
    lease: Any
    stop_heartbeat: asyncio.Event = field(default_factory=asyncio.Event)
    heartbeat_failed: bool = False
    download_cache: Any = None
    cleanup_resources: dict[tuple[str, Any], Any] = field(default_factory=dict)
    accepted_message: dict[str, Any] = field(default_factory=dict)
    retry_store: Any = None
    governor: Any = None
    commit_result: Any = None
    local_cache_key: tuple[Any, ...] | None = None


class TelegramAudioPreviewRuntime:
    """Run one accepted source through fenced transcription and preview delivery.

    The source task is intentionally independent of the context FIFO used by
    Save. Its payload must name the exact draft, source and input generation.
    """

    def __init__(
        self, *, repository: Any, telegram_client: Any,
        gemini_client_factory: Callable[..., Any],
        clock: Callable[[], datetime] | None = None,
        outbox_publisher: Any = None,
        owner: str | None = None,
    ) -> None:
        self.repository = repository
        self.telegram_client = telegram_client
        self.gemini_client_factory = gemini_client_factory
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self.outbox_publisher = outbox_publisher
        self.owner = owner or uuid4().hex
        self._active_source_lock = threading.Lock()
        self._active_sources: set[tuple[str, str, int, int]] = set()
        self._local_audio_lock = threading.Lock()
        self._local_audio_inputs: OrderedDict[tuple[Any, ...], tuple[Any, int]] = OrderedDict()
        self._local_audio_bytes = 0

    def has_local_audio_input(
        self, context_id: str, draft_id: str, source_id: int, input_epoch: int,
        carrier_message_id: int, file_unique_id: str | None, file_id: str,
    ) -> bool:
        """Report exact failed-epoch/carrier bytes owned by this runtime instance."""
        key = self._local_audio_cache_key(
            context_id, draft_id, source_id, input_epoch,
            carrier_message_id, file_unique_id, file_id,
        )
        with self._local_audio_lock:
            return key in self._local_audio_inputs

    @staticmethod
    def _local_audio_cache_key(
        context_id: str, draft_id: str, source_id: int, input_epoch: int,
        carrier_message_id: int, file_unique_id: str | None, file_id: str,
    ) -> tuple[Any, ...]:
        return (context_id, draft_id, source_id, input_epoch,
                carrier_message_id, file_unique_id, file_id)

    async def handle_task(self, task: Mapping[str, Any]) -> TelegramAudioPreviewResult:
        """Process the exact source named by a durable Telegram dispatch task."""
        if isinstance(task, Mapping) and isinstance(task.get("outbox_id"), str):
            delivery_result = await self._handle_transcript_delivery(task)
            if delivery_result is not None:
                return delivery_result
            check_result = await self._handle_audio_lease_check(task)
            if check_result is not None:
                return check_result
        work = await self._load_work(task)
        if isinstance(work, TelegramAudioPreviewResult):
            return work
        context_id, draft_id, source_id, input_epoch, outbox_id, draft, source = work
        result = await _storage_call(
            self.repository.read_audio_source_transcript,
            context_id, draft_id, source_id, input_epoch,
        )

        if result is None:
            processing = source.get("audio_processing")
            processing = processing if isinstance(processing, Mapping) else {}
            if (source.get("transcription_state") == "failed"
                    or source.get("audio_input_state") == "awaiting_resend"
                    or processing.get("stage") in {"failed", "awaiting_resend"}):
                await self._ensure_terminal_failure_request(
                    context_id, draft_id, source_id, input_epoch,
                )
                return TelegramAudioPreviewResult("terminal_failure", outbox_id)
            if (source.get("input_started_epoch") == input_epoch
                    and source.get("input_started_at")):
                lease = await _storage_call(
                    self.repository.current_audio_source_lease,
                    context_id, draft_id, source_id, input_epoch, now=self.clock(),
                )
                if lease is not None:
                    await self._confirm_lease_check(lease)
                return TelegramAudioPreviewResult(
                    "input_started_pending", outbox_id, retryable=True,
                )
            return await self._process_source(work)
        return await self._publish_committed_source(
            (context_id, draft_id, source_id, input_epoch, outbox_id),
        )

    async def _handle_transcript_delivery(
        self, task: Mapping[str, Any],
    ) -> TelegramAudioPreviewResult | None:
        """Validate and execute the exact metadata-only commit delivery outbox."""
        outbox_id = task.get("outbox_id")
        if not isinstance(outbox_id, str) or not outbox_id.startswith("tgaudiodelivery-"):
            return None
        from core.integrations.firestore.outbox import (
            OutboxTargetKind, PAYLOAD_SCHEMA_VERSION, get_outbox_record, task_payload,
        )
        from services.connectors.telegram.repository._audio_preview import (
            PREVIEW_DELIVERIES, _transcript_delivery_id,
        )

        record = await _storage_call(get_outbox_record, self.repository.client, outbox_id)
        if record is None:
            return TelegramAudioPreviewResult("invalid_delivery_task", outbox_id)
        canonical = task_payload(record)
        if (set(task) != set(canonical)
                or any(task.get(name) != value for name, value in canonical.items())
                or task.get("schema_version") != PAYLOAD_SCHEMA_VERSION
                or task.get("target_kind") != OutboxTargetKind.TELEGRAM_DISPATCH.value
                or record.target_kind is not OutboxTargetKind.TELEGRAM_DISPATCH
                or record.context_id is None or record.operation_id is not None
                or record.notification_id is not None):
            return TelegramAudioPreviewResult("invalid_delivery_task", outbox_id)

        companion_snapshot = await _storage_call(
            self.repository.client.collection(PREVIEW_DELIVERIES).document(outbox_id).get,
        )
        companion = companion_snapshot.to_dict() or {} if companion_snapshot.exists else {}
        context_id = companion.get("context_id")
        draft_id = companion.get("draft_id")
        source_id = companion.get("source_id")
        epoch = companion.get("input_epoch")
        digest = companion.get("transcript_sha256")
        carrier_id = companion.get("accepted_audio_message_id")
        expected_companion = {
            "outbox_id": outbox_id, "context_id": context_id,
            "draft_id": draft_id, "source_id": source_id,
            "input_epoch": epoch, "transcript_sha256": digest,
            "accepted_audio_message_id": carrier_id,
        }
        if (companion != expected_companion
                or not isinstance(context_id, str) or not context_id
                or context_id != record.context_id
                or not isinstance(draft_id, str) or not draft_id
                or type(source_id) is not int or source_id < 1
                or type(epoch) is not int or epoch < 1
                or type(carrier_id) is not int or carrier_id < 1
                or not isinstance(digest, str) or len(digest) != 64
                or outbox_id != _transcript_delivery_id(
                    context_id, draft_id, source_id, epoch, digest, carrier_id,
                )
                or record.generation != epoch):
            return TelegramAudioPreviewResult("invalid_delivery_task", outbox_id)

        draft = await _storage_call(self.repository.get_draft, context_id, draft_id)
        from services.connectors.telegram.repository._audio_preview import (
            _numbered_retry_preview_is_current,
        )
        numbered_recovery = bool(
            isinstance(draft, Mapping)
            and _numbered_retry_preview_is_current(
                draft, context_id=context_id, draft_id=draft_id,
            )
        )
        if (not isinstance(draft, Mapping) or draft.get("draft_id") != draft_id
                or source_id not in draft.get("ordered_message_ids", ())
                or not ((draft.get("audio_preview_version") == 1
                         and draft.get("state") == "collecting")
                        or numbered_recovery)):
            return TelegramAudioPreviewResult("stale_delivery", outbox_id)
        messages = await _storage_call(self.repository.list_messages, context_id, draft_id)
        source = next((row for row in messages
                       if isinstance(row, Mapping) and row.get("message_id") == source_id), None)
        if not isinstance(source, Mapping) or source.get("input_epoch") != epoch:
            return TelegramAudioPreviewResult("stale_delivery", outbox_id)
        text = await _storage_call(
            self.repository.read_audio_source_transcript,
            context_id, draft_id, source_id, epoch,
        )
        manifest = source.get("transcription_response_manifest")
        if (not isinstance(text, str)
                or source.get("transcription_delivery_outbox_id") != outbox_id
                or source.get("transcription_digest") != digest
                or source.get("audio_input_state") != "transcribed"
                or source.get("transcription_state") != "completed"
                or not isinstance(manifest, Mapping)
                or manifest.get("accepted_audio_message_id") != carrier_id
                or hashlib.sha256(text.encode("utf-8")).hexdigest() != digest
                or dict(manifest) != prepare_transcript_manifest(
                    text, context_id=context_id, draft_id=draft_id,
                    source_id=source_id, input_epoch=epoch,
                    accepted_audio_message_id=carrier_id,
                    original_time_label=manifest.get("original_time_label"),
                ).to_dict()):
            return TelegramAudioPreviewResult("stale_delivery", outbox_id)

        blocked = await self._publish_ready_previews(context_id, draft_id)
        return TelegramAudioPreviewResult(
            "waiting_for_preview_order" if blocked else "completed",
            outbox_id, retryable=blocked,
        )

    async def _handle_audio_lease_check(
        self, task: Mapping[str, Any],
    ) -> TelegramAudioPreviewResult | None:
        """Handle only canonical no-operation lease checks registered by the repo."""
        outbox_id = task.get("outbox_id")
        if not isinstance(outbox_id, str) or not outbox_id.startswith("tgaudiocheck-"):
            return None
        from core.integrations.firestore.outbox import (
            OutboxTargetKind, PAYLOAD_SCHEMA_VERSION, get_outbox_record, task_payload,
        )
        record = await _storage_call(get_outbox_record, self.repository.client, outbox_id)
        if record is None:
            return TelegramAudioPreviewResult("invalid_task", outbox_id)
        canonical = task_payload(record)
        if (set(task) != set(canonical)
                or any(task.get(name) != value for name, value in canonical.items())
                or task.get("schema_version") != PAYLOAD_SCHEMA_VERSION
                or task.get("target_kind") != OutboxTargetKind.TELEGRAM_DISPATCH.value
                or record.target_kind is not OutboxTargetKind.TELEGRAM_DISPATCH
                or record.operation_id is not None or record.notification_id is not None):
            return TelegramAudioPreviewResult("invalid_task", outbox_id)
        metadata = await _storage_call(self.repository.get_audio_lease_check, outbox_id)
        if (not isinstance(metadata, Mapping) or metadata.get("outbox_id") != outbox_id
                or metadata.get("context_id") != record.context_id):
            return TelegramAudioPreviewResult("invalid_task", outbox_id)
        result = await _storage_call(
            self.repository.process_audio_lease_check, outbox_id, now=self.clock(),
        )
        follow_up = result.get("outbox_id") if isinstance(result, Mapping) else None
        if isinstance(follow_up, str):
            try:
                publisher = self.outbox_publisher
                if publisher is None:
                    from services.connectors.telegram.app.main import _DurableOutboxPublisher
                    publisher = _DurableOutboxPublisher(self.repository.client)
                await _storage_call(publisher.publish, follow_up)
            except Exception:
                logger.warning("Telegram audio recovery dispatch enqueue was not confirmed")
                return TelegramAudioPreviewResult("recovery_enqueue_pending", outbox_id, retryable=True)
        status = result.get("status", "stale") if isinstance(result, Mapping) else "stale"
        if status == "transcript_ready":
            delivery = await self._publish_committed_source((
                metadata.get("context_id"), metadata.get("draft_id"),
                metadata.get("source_id"), metadata.get("input_epoch"), outbox_id,
            ))
            return TelegramAudioPreviewResult(
                "transcript_ready", outbox_id, retryable=delivery.retryable,
            )
        if status == "terminal_failure":
            await self._ensure_terminal_failure_request(
                metadata.get("context_id"), metadata.get("draft_id"),
                metadata.get("source_id"), metadata.get("input_epoch"),
            )
            return TelegramAudioPreviewResult("terminal_failure", outbox_id)
        return TelegramAudioPreviewResult(str(status), outbox_id, retryable=False)

    async def _ensure_terminal_failure_request(
        self, context_id: Any, draft_id: Any, source_id: Any, epoch: Any,
    ) -> None:
        try:
            request_id = await _storage_call(
                self.repository.ensure_audio_failure_request,
                context_id, draft_id, source_id, epoch, now=self.clock(),
            )
            if isinstance(request_id, str):
                outbox_ids = await _storage_call(
                    self.repository.audio_recovery_request_outbox_ids, request_id,
                )
                await self._publish_recovery_outboxes(outbox_ids)
        except (TypeError, ValueError):
            logger.warning("Telegram audio failure prompt could not be prepared")

    async def _publish_recovery_outboxes(self, outbox_ids: Any) -> None:
        if not isinstance(outbox_ids, (list, tuple)):
            return
        publisher = self.outbox_publisher
        if publisher is None:
            from services.connectors.telegram.app.main import _DurableOutboxPublisher
            publisher = _DurableOutboxPublisher(self.repository.client)
        for outbox_id in outbox_ids:
            if isinstance(outbox_id, str):
                await _storage_call(publisher.publish, outbox_id)

    async def _load_work(self, task: Mapping[str, Any]) -> tuple[Any, ...] | TelegramAudioPreviewResult:
        from core.integrations.firestore.outbox import (
            OutboxTargetKind, PAYLOAD_SCHEMA_VERSION, get_outbox_record, task_payload,
        )
        from services.connectors.telegram.repository._audio_preview import audio_source_operation_id

        if not isinstance(task, Mapping):
            return TelegramAudioPreviewResult("invalid_task", None)
        context_id, draft_id = task.get("context_id"), task.get("draft_id")
        source_id, epoch, outbox_id = task.get("source_id"), task.get("input_epoch"), task.get("outbox_id")
        if (not isinstance(context_id, str) or not context_id
                or not isinstance(draft_id, str) or not draft_id
                or type(source_id) is not int or source_id < 1
                or type(epoch) is not int or epoch < 1
                or not isinstance(outbox_id, str) or not outbox_id):
            return TelegramAudioPreviewResult("invalid_task", outbox_id if isinstance(outbox_id, str) else None)
        operation_id = audio_source_operation_id(context_id, draft_id, source_id, epoch)
        record = await _storage_call(get_outbox_record, self.repository.client, outbox_id)
        if record is None:
            return TelegramAudioPreviewResult("invalid_task", outbox_id)
        canonical = task_payload(record)
        allowed_fields = set(canonical) | {"draft_id", "source_id", "input_epoch"}
        if (set(task) - allowed_fields
                or any(task.get(name) != value for name, value in canonical.items())
                or task.get("schema_version") != PAYLOAD_SCHEMA_VERSION
                or task.get("target_kind") != OutboxTargetKind.TELEGRAM_DISPATCH.value
                or task.get("generation") != record.generation
                or record.target_kind is not OutboxTargetKind.TELEGRAM_DISPATCH
                or record.context_id != context_id or record.operation_id != operation_id
                or task.get("operation_id") != operation_id or record.notification_id is not None):
            return TelegramAudioPreviewResult("invalid_task", outbox_id)

        draft = await _storage_call(self.repository.get_draft, context_id, draft_id)
        messages = await _storage_call(self.repository.list_messages, context_id, draft_id)
        source = next((row for row in messages if row.get("message_id") == source_id), None)
        recovery = (draft.get("numbered_retry_preview_requirement")
                   if isinstance(draft, Mapping) else None)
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
        if (not isinstance(draft, Mapping) or draft.get("draft_id") != draft_id
                or (draft.get("audio_preview_version") != 1 and not numbered_recovery)
                or (draft.get("state") != "collecting" and not numbered_recovery)
                or source_id not in draft.get("ordered_message_ids", ())
                or not isinstance(source, Mapping) or source.get("input_epoch") != epoch):
            return TelegramAudioPreviewResult("stale", outbox_id)
        if not await self._first_ack_confirmed(context_id, draft_id, draft):
            return TelegramAudioPreviewResult("awaiting_first_ack", outbox_id, retryable=True)
        return context_id, draft_id, source_id, epoch, outbox_id, draft, source

    async def _first_ack_confirmed(
        self, context_id: str, draft_id: str, draft: Mapping[str, Any],
    ) -> bool:
        notification_id = draft.get("first_ack_notification_id")
        revision = draft.get("first_ack_confirmed_revision")
        confirmed_at = draft.get("first_ack_confirmed_at")
        if (not isinstance(notification_id, str) or not notification_id
                or type(revision) is not int or revision < 1
                or not isinstance(confirmed_at, datetime)):
            return False
        row = await _storage_call(self.repository.get_notification, notification_id)
        return bool(
            isinstance(row, Mapping) and row.get("context_id") == context_id
            and row.get("draft_id") == draft_id and row.get("receipt_card") is True
            and row.get("first_ack_confirmed") is True
            and row.get("first_ack_confirmed_revision") == revision
        )

    async def _process_source(self, work: tuple[Any, ...]) -> TelegramAudioPreviewResult:
        key = (work[0], work[1], work[2], work[3])
        with self._active_source_lock:
            if key in self._active_sources:
                return TelegramAudioPreviewResult("source_work_in_flight", work[4], retryable=True)
            self._active_sources.add(key)
        try:
            return await self._process_source_locked(work)
        finally:
            with self._active_source_lock:
                self._active_sources.discard(key)

    async def _process_source_locked(self, work: tuple[Any, ...]) -> TelegramAudioPreviewResult:
        outbox_id = work[4]
        source, saved_text = await self._read_current_source(work)
        if not isinstance(source, Mapping):
            return TelegramAudioPreviewResult("stale", outbox_id)
        if isinstance(saved_text, str):
            return await self._publish_committed_source(work)
        if await self._input_is_already_started(work, source):
            return TelegramAudioPreviewResult("input_started_pending", outbox_id, retryable=True)
        local_fallback = await self._schedule_local_retry_forward(work, source)
        if local_fallback is not None:
            return local_fallback
        lease_or_result = await self._claim_source(work)
        if isinstance(lease_or_result, TelegramAudioPreviewResult):
            return lease_or_result
        return await self._process_claimed_source(work, source, lease_or_result)

    async def _read_current_source(
        self, work: tuple[Any, ...],
    ) -> tuple[Mapping[str, Any] | None, str | None]:
        context_id, draft_id, source_id, epoch = work[:4]
        current_messages = await _storage_call(
            self.repository.list_messages, context_id, draft_id,
        )
        source = next((row for row in current_messages
                       if isinstance(row, Mapping) and row.get("message_id") == source_id), None)
        if not isinstance(source, Mapping) or source.get("input_epoch") != epoch:
            return None, None
        saved_text = await _storage_call(
            self.repository.read_audio_source_transcript,
            context_id, draft_id, source_id, epoch,
        )
        return source, saved_text if isinstance(saved_text, str) else None

    async def _publish_committed_source(
        self, work: tuple[Any, ...], *, active_lease: _SourceExecution | None = None,
    ) -> TelegramAudioPreviewResult:
        context_id, draft_id, source_id, epoch, outbox_id = work[:5]
        source = next((row for row in await _storage_call(
            self.repository.list_messages, context_id, draft_id,
        ) if isinstance(row, Mapping) and row.get("message_id") == source_id), None)
        if not isinstance(source, Mapping) or source.get("input_epoch") != epoch:
            return TelegramAudioPreviewResult("stale_delivery", outbox_id)
        delivery_id = source.get("transcription_delivery_outbox_id")
        if not isinstance(delivery_id, str) or not delivery_id.startswith("tgaudiodelivery-"):
            # Frozen legacy recovery can contain verified cached text without
            # a new commit outbox. Keep that exact authorized path intact.
            draft = await _storage_call(self.repository.get_draft, context_id, draft_id)
            from services.connectors.telegram.repository._audio_preview import (
                _numbered_retry_preview_is_current,
            )
            if (isinstance(draft, Mapping) and draft.get("draft_id") == draft_id
                    and source_id in draft.get("ordered_message_ids", ())
                    and _numbered_retry_preview_is_current(
                        draft, context_id=context_id, draft_id=draft_id,
                    )):
                blocked = await self._publish_ready_previews(context_id, draft_id)
                return TelegramAudioPreviewResult(
                    "waiting_for_preview_order" if blocked else "completed",
                    outbox_id, retryable=blocked,
                )
            return TelegramAudioPreviewResult("stale_delivery", outbox_id)
        async def enqueue_delivery() -> bool:
            publisher = self.outbox_publisher
            if publisher is None:
                from services.connectors.telegram.app.main import _DurableOutboxPublisher
                publisher = _DurableOutboxPublisher(self.repository.client)
            await _storage_call(publisher.publish, delivery_id)
            return True

        # Keep the durable handoff independent from a slow Telegram send or
        # cleanup. Inline delivery still advances receipts and Save readiness
        # in this request; the committed outbox handles interruption/replay.
        enqueue_task = asyncio.create_task(enqueue_delivery())
        try:
            blocked = await self._publish_ready_previews(
                context_id, draft_id, active_lease=active_lease,
            )
        except asyncio.CancelledError:
            try:
                await asyncio.shield(enqueue_task)
            except Exception:
                logger.warning("Telegram audio transcript delivery enqueue was not confirmed")
            raise
        except Exception:
            try:
                await asyncio.shield(enqueue_task)
            except Exception:
                logger.warning("Telegram audio transcript delivery enqueue was not confirmed")
            logger.warning("Telegram committed transcript preview delivery will be retried")
            return TelegramAudioPreviewResult("preview_delivery_pending", outbox_id, retryable=True)
        try:
            await asyncio.shield(enqueue_task)
        except Exception:
            logger.warning("Telegram audio transcript delivery enqueue was not confirmed")
            return TelegramAudioPreviewResult("delivery_enqueue_pending", outbox_id, retryable=True)
        return TelegramAudioPreviewResult(
            "waiting_for_preview_order" if blocked else "completed",
            outbox_id, retryable=blocked,
        )

    async def _input_is_already_started(
        self, work: tuple[Any, ...], source: Mapping[str, Any],
    ) -> bool:
        context_id, draft_id, source_id, epoch = work[:4]
        if (source.get("input_started_epoch") == epoch
                and isinstance(source.get("input_started_at"), datetime)):
            active = await _storage_call(
                self.repository.current_audio_source_lease,
                context_id, draft_id, source_id, epoch, now=self.clock(),
            )
            if active is not None:
                await self._confirm_lease_check(active)
            return True
        return False

    async def _schedule_local_retry_forward(
        self, work: tuple[Any, ...], source: Mapping[str, Any],
    ) -> TelegramAudioPreviewResult | None:
        """Forward through the accepted Retry if this runtime no longer has its bytes."""
        context_id, draft_id, source_id, epoch, outbox_id = work[:5]
        authorization = source.get("audio_local_retry_authorization")
        if not isinstance(authorization, Mapping) or authorization.get("to_epoch") != epoch:
            return None
        required = {
            "from_epoch": authorization.get("from_epoch"),
            "carrier_message_id": authorization.get("carrier_message_id"),
            "file_unique_id": authorization.get("file_unique_id"),
            "file_id": authorization.get("file_id"),
        }
        valid = (
            type(required["from_epoch"]) is int and required["from_epoch"] < epoch
            and type(required["carrier_message_id"]) is int
            and isinstance(required["file_unique_id"], str) and bool(required["file_unique_id"])
            and isinstance(required["file_id"], str) and bool(required["file_id"])
            and required["carrier_message_id"] == (
                source.get("latest_input_message_id") or source_id
            )
            and required["file_unique_id"] == (
                source.get("latest_input_file_unique_id") or source.get("audio_file_unique_id")
            )
            and required["file_id"] == (
                source.get("latest_input_file_id") or source.get("audio_file_id")
            )
        )
        key = self._local_audio_cache_key(
            context_id, draft_id, source_id, required["from_epoch"],
            required["carrier_message_id"], required["file_unique_id"], required["file_id"],
        ) if valid else None
        with self._local_audio_lock:
            cached = self._local_audio_inputs.get(key) if key is not None else None
        if cached is not None:
            return None
        reserve = getattr(self.repository, "reserve_audio_recovery_local_fallback", None)
        if not callable(reserve):
            return TelegramAudioPreviewResult("local_input_unavailable", outbox_id)
        fallback_outbox_id = await _storage_call(
            reserve, context_id, draft_id, source_id, epoch, now=self.clock(),
        )
        if not isinstance(fallback_outbox_id, str):
            return TelegramAudioPreviewResult("local_input_unavailable", outbox_id)
        try:
            await self._publish_recovery_outboxes([fallback_outbox_id])
        except Exception:
            return TelegramAudioPreviewResult("recovery_enqueue_pending", outbox_id, retryable=True)
        return TelegramAudioPreviewResult("local_input_forward_scheduled", outbox_id)

    async def _claim_source(
        self, work: tuple[Any, ...],
    ) -> Any | TelegramAudioPreviewResult:
        context_id, draft_id, source_id, epoch, outbox_id = work[:5]
        lease = await _storage_call(
            self.repository.claim_audio_source_work,
            context_id, draft_id, source_id, epoch, owner=self.owner, now=self.clock(),
        )
        if lease is None:
            active = await _storage_call(
                self.repository.current_audio_source_lease,
                context_id, draft_id, source_id, epoch, now=self.clock(),
            )
            if active is not None:
                repaired = await self._confirm_lease_check(active)
                status = "lease_check_repaired" if repaired else "retry_lease_check"
            else:
                status = "busy"
            return TelegramAudioPreviewResult(status, outbox_id, retryable=True)
        if not await self._confirm_lease_check(lease):
            return TelegramAudioPreviewResult("retry_lease_check", outbox_id, retryable=True)
        return lease

    async def _process_claimed_source(
        self, work: tuple[Any, ...], source: Mapping[str, Any], lease: Any,
    ) -> TelegramAudioPreviewResult:
        from services.connectors.telegram.models import TelegramAudioTranscriptCommitResult

        prepared = await self._prepare_source_execution(work, source, lease)
        if isinstance(prepared, TelegramAudioPreviewResult):
            if prepared.status == "local_input_unavailable":
                await _storage_call(
                    self.repository.release_audio_source_work, lease, now=self.clock(),
                )
                fallback = await self._schedule_local_retry_forward(work, source)
                if fallback is not None:
                    return fallback
            return prepared
        execution, transcriber = prepared
        outbox_id = work[4]
        heartbeat = asyncio.create_task(self._renew_source_work(execution))
        blocked = False
        release_lease = False
        try:
            failure = await self._run_transcription_attempts(execution, transcriber)
            if failure is not None:
                release_lease = failure.status == "terminal_failure"
                if release_lease:
                    await self._ensure_terminal_failure_request(
                        work[0], work[1], work[2], work[3],
                    )
                return failure
            release_lease = True
            if execution.commit_result is TelegramAudioTranscriptCommitResult.NEW:
                # Move ownership out of the process retry cache immediately;
                # this invocation keeps its own references for cleanup.
                self._forget_local_audio_input(execution)
                cleanup_resources = dict(execution.cleanup_resources)
        finally:
            execution.stop_heartbeat.set()
            await heartbeat
            if release_lease:
                try:
                    await _storage_call(
                        self.repository.release_audio_source_work,
                        execution.lease, now=self.clock(),
                    )
                except Exception:
                    # The exact lease expiry/check route recovers admission.
                    logger.warning("Telegram audio source lease release was not confirmed")

        if execution.commit_result is TelegramAudioTranscriptCommitResult.NEW:
            cleanup = asyncio.create_task(self._cleanup_resources(cleanup_resources))
            delivery_task = asyncio.create_task(self._publish_committed_source(work[:5]))
            results = await asyncio.gather(cleanup, delivery_task, return_exceptions=True)
            blocked = (True if isinstance(results[1], BaseException)
                       else bool(results[1].retryable))
        else:
            # EXISTING and reconciled commits may have lost their write
            # acknowledgement. Repair delivery without deleting resources.
            blocked = (await self._publish_committed_source(work[:5])).retryable

        return TelegramAudioPreviewResult(
            "waiting_for_preview_order" if blocked else "completed",
            outbox_id, retryable=blocked,
        )

    async def _prepare_source_execution(
        self, work: tuple[Any, ...], source: Mapping[str, Any], lease: Any,
    ) -> tuple[_SourceExecution, Any] | TelegramAudioPreviewResult:
        context_id, draft_id, source_id, epoch, outbox_id = work[:5]
        if not await _storage_call(
            self.repository.is_audio_source_work_current, lease, now=self.clock(),
        ):
            return TelegramAudioPreviewResult("stale", outbox_id)
        from services.connectors.telegram.audio import TelegramAudioTranscriber
        file_id = source.get("latest_input_file_id") or source.get("audio_file_id")
        if not isinstance(file_id, str) or not file_id:
            return TelegramAudioPreviewResult("terminal_input_missing", outbox_id)
        accepted_message = dict(source, audio_file_id=file_id)
        for latest_field, source_field in (
            ("latest_input_mime_type", "audio_mime_type"),
            ("latest_input_file_extension", "audio_file_extension"),
            ("latest_input_file_size", "audio_file_size"),
        ):
            if latest_field in source:
                # A recovered carrier's metadata describes its own bytes. An
                # explicit None clears stale hints from the original carrier.
                accepted_message[source_field] = source[latest_field]
        if isinstance(source.get("latest_input_message_id"), int):
            accepted_message["message_id"] = source["latest_input_message_id"]
        execution = _SourceExecution(work, source, lease, accepted_message=accepted_message)
        carrier_id = accepted_message.get("message_id", source_id)
        unique_id = (source.get("latest_input_file_unique_id")
                     or source.get("audio_file_unique_id"))
        cache_key = self._local_audio_cache_key(
            context_id, draft_id, source_id, epoch, carrier_id, unique_id, file_id,
        )
        authorization = source.get("audio_local_retry_authorization")
        if isinstance(authorization, Mapping) and authorization.get("to_epoch") == epoch:
            authorized_carrier_id = authorization.get("carrier_message_id")
            authorized_unique_id = authorization.get("file_unique_id")
            authorized_file_id = authorization.get("file_id")
            if (type(authorization.get("from_epoch")) is not int
                    or authorization["from_epoch"] >= epoch
                    or authorized_carrier_id != carrier_id
                    or authorized_unique_id != unique_id or authorized_file_id != file_id):
                return TelegramAudioPreviewResult("local_input_unavailable", outbox_id)
            prior_key = self._local_audio_cache_key(
                context_id, draft_id, source_id, authorization.get("from_epoch"),
                authorized_carrier_id, authorized_unique_id, authorized_file_id,
            )
            with self._local_audio_lock:
                cached = self._local_audio_inputs.pop(prior_key, None)
                if cached is not None:
                    self._local_audio_bytes -= cached[1]
                    self._remember_local_audio_input_locked(cache_key, cached[0], cached[1])
                    execution.download_cache = cached[0]
            if execution.download_cache is None:
                return TelegramAudioPreviewResult(
                    "local_input_unavailable", outbox_id, retryable=True,
                )
        else:
            with self._local_audio_lock:
                cached = self._local_audio_inputs.get(cache_key)
                if cached is not None:
                    self._local_audio_inputs.move_to_end(cache_key)
                    execution.download_cache = cached[0]
        execution.local_cache_key = cache_key
        transcriber = TelegramAudioTranscriber(
            telegram_client=self.telegram_client, repository=self.repository,
            gemini_client_factory=self.gemini_client_factory, context_id=context_id,
            assert_current=lambda: self._assert_source_current(execution),
            cached_download=execution.download_cache,
            on_download=lambda item: self._remember_local_audio_input(execution, item),
            defer_cleanup=True,
            on_cleanup_resource=lambda kind, item: _remember_cleanup(
                execution.cleanup_resources, kind, item,
            ),
        )
        execution.retry_store = await _storage_call(
            self.repository.audio_source_retry_store, lease,
        )
        from core.operations.retries import RetryGovernor
        execution.governor = RetryGovernor(
            self.repository.client, clock=_PreviewClock(self.clock), max_failures=3,
            retry_store=execution.retry_store,
            error_classifier=lambda _error, _stage: ("execution", None),
        )
        return execution, transcriber

    def _remember_local_audio_input(self, execution: _SourceExecution, item: Any) -> None:
        """Retain bytes only in this process incarnation for a source retry."""
        execution.download_cache = item
        size = _local_audio_size(item)
        if size <= 0 or size > _LOCAL_AUDIO_CACHE_MAX_BYTES or execution.local_cache_key is None:
            return
        with self._local_audio_lock:
            self._remember_local_audio_input_locked(execution.local_cache_key, item, size)

    def _remember_local_audio_input_locked(
        self, key: tuple[Any, ...], item: Any, size: int,
    ) -> None:
        previous = self._local_audio_inputs.pop(key, None)
        if previous is not None:
            self._local_audio_bytes -= previous[1]
        while (self._local_audio_inputs
               and self._local_audio_bytes + size > _LOCAL_AUDIO_CACHE_MAX_BYTES):
            _old_key, (_old_item, old_size) = self._local_audio_inputs.popitem(last=False)
            self._local_audio_bytes -= old_size
        self._local_audio_inputs[key] = (item, size)
        self._local_audio_bytes += size

    def _forget_local_audio_input(self, execution: _SourceExecution) -> None:
        if execution.local_cache_key is None:
            return
        with self._local_audio_lock:
            previous = self._local_audio_inputs.pop(execution.local_cache_key, None)
            if previous is not None:
                self._local_audio_bytes -= previous[1]

    def _assert_source_current(self, execution: _SourceExecution) -> None:
        if (execution.heartbeat_failed or not self.repository.is_audio_source_work_current(
            execution.lease, now=self.clock(),
        )):
            from core.operations.retries import UnknownOutcome
            raise UnknownOutcome("Telegram audio source lease is no longer current")

    async def _renew_source_work(self, execution: _SourceExecution) -> None:
        while not execution.stop_heartbeat.is_set():
            try:
                await asyncio.wait_for(execution.stop_heartbeat.wait(), timeout=25)
                return
            except asyncio.TimeoutError:
                pass
            try:
                renewed = await _storage_call(
                    self.repository.renew_audio_source_work,
                    execution.lease, now=self.clock(),
                )
                if renewed is None or not await self._confirm_lease_check(renewed):
                    execution.heartbeat_failed = True
                    return
                execution.lease = renewed
            except Exception:
                execution.heartbeat_failed = True
                return

    async def _transcribe_and_commit(
        self, execution: _SourceExecution, transcriber: Any,
    ) -> str:
        from core.operations.retries import UnknownOutcome
        from services.connectors.telegram.models import TelegramAudioTranscriptCommitResult
        from services.connectors.telegram.repository._audio_preview import _accepted_audio_carrier

        context_id, draft_id, source_id, epoch = execution.work[:4]
        await _storage_call(self._assert_source_current, execution)
        if not await _storage_call(
            self.repository.mark_audio_input_started, execution.lease, now=self.clock(),
            local_input_instance=execution.lease.owner,
        ):
            raise UnknownOutcome("Telegram audio source lease changed before input use")
        text = await transcriber._transcribe_message(execution.accepted_message)
        await _storage_call(self._assert_source_current, execution)
        stage = await _storage_call(
            execution.governor.get_stage, execution.retry_store.operation_id, "transcribe",
        )
        if not isinstance(stage.in_flight_attempt_id, str):
            raise UnknownOutcome("Telegram transcription attempt is unavailable")
        carrier_id = _accepted_audio_carrier(execution.source)
        if carrier_id is None:
            raise ValueError("accepted Telegram audio carrier is unavailable")
        manifest = prepare_transcript_manifest(
            text, context_id=context_id, draft_id=draft_id, source_id=source_id,
            input_epoch=epoch, accepted_audio_message_id=carrier_id,
            original_time_label=_original_time_label(execution.source),
        )
        committed = await _storage_call(
            self.repository.commit_audio_source_transcript,
            execution.lease, attempt_id=stage.in_flight_attempt_id,
            text=text, manifest=manifest, now=self.clock(),
        )
        execution.commit_result = committed
        if committed is TelegramAudioTranscriptCommitResult.STALE:
            raise UnknownOutcome("Telegram audio source lease changed before commit")
        return text

    async def _reconcile_source_transcript(self, execution: _SourceExecution) -> str | None:
        return await _storage_call(
            self.repository.read_audio_source_transcript,
            *execution.work[:4],
        )

    async def _run_transcription_attempts(
        self, execution: _SourceExecution, transcriber: Any,
    ) -> TelegramAudioPreviewResult | None:
        from core.operations.retries import RetryBudgetExceeded, UnknownOutcome

        outbox_id = execution.work[4]
        governor = execution.governor
        retry_store = execution.retry_store
        while True:
            try:
                before = await _storage_call(
                    governor.get_stage, retry_store.operation_id, "transcribe",
                )
            except Exception:
                return TelegramAudioPreviewResult(
                    "stage_state_unavailable", outbox_id, retryable=True,
                )
            try:
                await governor.run_stage_async(
                    retry_store.operation_id, "transcribe",
                    lambda: self._transcribe_and_commit(execution, transcriber),
                    owner=execution.lease.owner, fence=execution.lease.fence,
                    now=self.clock(), retryable=_preview_retryable,
                    reconcile=lambda: self._reconcile_source_transcript(execution),
                )
                return None
            except UnknownOutcome:
                saved = await self._reconcile_source_transcript(execution)
                if isinstance(saved, str):
                    return None
                return TelegramAudioPreviewResult("unknown", outbox_id, retryable=True)
            except RetryBudgetExceeded:
                return TelegramAudioPreviewResult("terminal_failure", outbox_id)
            except Exception:
                saved = await self._reconcile_source_transcript(execution)
                if isinstance(saved, str):
                    return None
                try:
                    stage = await _storage_call(
                        governor.get_stage, retry_store.operation_id, "transcribe",
                    )
                except Exception:
                    return TelegramAudioPreviewResult(
                        "stage_state_unavailable", outbox_id, retryable=True,
                    )
                if stage.failures <= before.failures:
                    if not await _storage_call(
                        self.repository.is_audio_source_work_current,
                        execution.lease, now=self.clock(),
                    ):
                        return TelegramAudioPreviewResult(
                            "lease_lost_without_progress", outbox_id, retryable=True,
                        )
                    return TelegramAudioPreviewResult(
                        "stage_attempt_not_recorded", outbox_id, retryable=True,
                    )
                if (stage.failures >= governor.max_failures
                        or stage.last_error is None or not stage.last_error.retryable):
                    return TelegramAudioPreviewResult("terminal_failure", outbox_id)
                if not await _storage_call(
                    self.repository.is_audio_source_work_current,
                    execution.lease, now=self.clock(),
                ):
                    return TelegramAudioPreviewResult(
                        "lease_lost_after_failure", outbox_id, retryable=True,
                    )
                transcriber.cached_download = execution.download_cache

    async def _confirm_lease_check(self, lease: Any) -> bool:
        from core.integrations.firestore.outbox import (
            OutboxState, OutboxTargetKind, get_outbox_record,
        )
        from services.connectors.telegram.repository._audio_preview import AUDIO_LEASE_CHECKS
        outbox_id = lease.lease_check_outbox_id
        try:
            publisher = self.outbox_publisher
            if publisher is None:
                from services.connectors.telegram.app.main import _DurableOutboxPublisher
                publisher = _DurableOutboxPublisher(self.repository.client)
            await _storage_call(publisher.publish, outbox_id)
            record = await _storage_call(get_outbox_record, self.repository.client, outbox_id)
            check = await _storage_call(
                self.repository.client.collection(AUDIO_LEASE_CHECKS).document(outbox_id).get,
            )
            metadata = check.to_dict() or {} if check.exists else {}
        except Exception:
            logger.warning("Telegram audio lease check enqueue was not confirmed")
            return False
        return bool(
            record is not None and record.outbox_id == outbox_id
            and record.target_kind is OutboxTargetKind.TELEGRAM_DISPATCH
            and record.context_id == lease.context_id
            and record.notification_id is None
            and record.state is OutboxState.DELIVERED
            and metadata.get("outbox_id") == outbox_id
            and metadata.get("context_id") == lease.context_id
            and metadata.get("draft_id") == lease.draft_id
            and metadata.get("source_id") == lease.source_id
            and metadata.get("input_epoch") == lease.input_epoch
            and metadata.get("owner") == lease.owner
            and metadata.get("fence") == lease.fence
            and metadata.get("slot_id") == lease.slot_id
        )

    async def _publish_ready_previews(
        self, context_id: str, draft_id: str, *, active_lease: _SourceExecution | None = None,
    ) -> bool:
        from services.connectors.telegram.notifications import TelegramNotificationPublisher
        from services.connectors.telegram.source_order import order_message_ids

        draft = await _storage_call(self.repository.get_draft, context_id, draft_id)
        numbered_recovery = (
            isinstance(draft, Mapping)
            and isinstance(draft.get("numbered_retry_preview_requirement"), Mapping)
            and draft["numbered_retry_preview_requirement"].get("context_id") == context_id
            and draft["numbered_retry_preview_requirement"].get("draft_id") == draft_id
            and draft["numbered_retry_preview_requirement"].get("manifest_digest")
                == draft.get("manifest_digest")
            and draft["numbered_retry_preview_requirement"].get("ordered_message_ids")
                == draft.get("ordered_message_ids")
            and draft["numbered_retry_preview_requirement"].get("state")
                in {"awaiting_preview", "ready"}
        )
        if (not isinstance(draft, Mapping)
                or (draft.get("state") != "collecting" and not numbered_recovery)
                or (draft.get("audio_preview_version") != 1 and not numbered_recovery)):
            return False
        requirement = (draft.get("numbered_retry_preview_requirement")
                       if numbered_recovery else None)
        if isinstance(requirement, Mapping) and requirement.get("state") == "ready":
            # Once the frozen composition has been published and the Save
            # control issued, replay only that card's durable delivery. Reusing
            # transcript upserts here could revise or invalidate immutable
            # positive part receipts.
            if (active_lease is not None
                    and not await self._source_lease_is_current(
                        active_lease, active_lease.lease.source_id,
                    )):
                return False
            delivery = TelegramNotificationPublisher(
                self.repository, self.telegram_client, clock=self.clock,
            )
            notification_id = await _storage_call(
                self.repository.activate_numbered_retry_save_control,
                context_id, draft_id, now=self.clock(),
            )
            if isinstance(notification_id, str):
                disposition = await delivery.publish(notification_id)
                return disposition != "delivered"
            return False
        groups, messages = await self._read_preview_snapshot(context_id, draft_id)
        ordered_ids = order_message_ids(
            draft.get("ordered_message_ids", ()), order_version=draft.get("order_version"),
        )
        by_id = {row.get("message_id"): row for row in messages if isinstance(row, Mapping)}
        position = {message_id: index for index, message_id in enumerate(ordered_ids, start=1)}
        delivery = TelegramNotificationPublisher(
            self.repository, self.telegram_client, clock=self.clock,
        )
        now = self.clock()
        blocked = await self._publish_receipt_groups(
            groups, context_id=context_id, draft_id=draft_id, ordered_ids=ordered_ids,
            by_id=by_id, position=position, delivery=delivery, now=now,
            active_lease=active_lease,
        )
        if numbered_recovery:
            # Old drafts may predate receipt-group transcript publication. The
            # accepted numbered retry's frozen composition is authoritative for
            # this one recovery pass, including already committed sibling text.
            for source_id in ordered_ids:
                source = by_id.get(source_id)
                if (not isinstance(source, Mapping) or not _is_audio_source(source)
                        or _is_terminal_preview_source(source)
                        or source.get("transcription_state") != "completed"):
                    continue
                complete = await self._publish_source_transcript(
                    source, context_id=context_id, draft_id=draft_id,
                    source_id=source_id, position=position[source_id],
                    delivery=delivery, now=now, active_lease=active_lease,
                )
                blocked = blocked or not complete
            if not blocked:
                notification_id = await _storage_call(
                    self.repository.activate_numbered_retry_save_control,
                    context_id, draft_id, now=self.clock(),
                )
                if isinstance(notification_id, str):
                    disposition = await delivery.publish(notification_id)
                    blocked = disposition != "delivered"
        context = await _storage_call(self.repository.get_context, context_id)
        receipt_id = (context.get("latest_receipt_notification_id")
                     if isinstance(context, Mapping) else None)
        if isinstance(receipt_id, str):
            # Preview receipts are separate from the source reply. Refresh the
            # current Save card as soon as all committed part outcomes are known.
            try:
                await delivery.publish(receipt_id)
            except Exception:
                logger.info("Telegram audio preview receipt refresh was not confirmed")
        return blocked

    async def _read_preview_snapshot(
        self, context_id: str, draft_id: str,
    ) -> tuple[list[Any], list[Mapping[str, Any]]]:
        context_ref = self.repository.client.collection("telegram_sessions").document(context_id)
        groups = await _storage_call(lambda: list(context_ref.collection("receipt_groups").stream()))
        messages = await _storage_call(self.repository.list_messages, context_id, draft_id)
        return groups, messages

    async def _publish_receipt_groups(
        self, groups: list[Any], *, context_id: str, draft_id: str,
        ordered_ids: list[int], by_id: Mapping[int, Any], position: Mapping[int, int],
        delivery: Any, now: datetime, active_lease: _SourceExecution | None,
    ) -> bool:
        retryable_block = False
        for snapshot in groups:
            blocked = await self._publish_receipt_group(
                snapshot, context_id=context_id, draft_id=draft_id, ordered_ids=ordered_ids,
                by_id=by_id, position=position, delivery=delivery, now=now,
                active_lease=active_lease,
            )
            retryable_block = retryable_block or blocked
        return retryable_block

    async def _publish_receipt_group(
        self, snapshot: Any, *, context_id: str, draft_id: str,
        ordered_ids: list[int], by_id: Mapping[int, Any], position: Mapping[int, int],
        delivery: Any, now: datetime, active_lease: _SourceExecution | None,
    ) -> bool:
        group = snapshot.to_dict() or {}
        source_ids = group.get("source_message_ids")
        if group.get("draft_id") != draft_id or not isinstance(source_ids, list):
            return False
        group_set = {item for item in source_ids if type(item) is int and item in position}
        ordered_group = [item for item in ordered_ids if item in group_set]
        if group.get("state") != "closed":
            return any(_is_audio_source(by_id.get(item, {})) for item in ordered_group)

        for source_id in ordered_group:
            source = by_id.get(source_id)
            if not isinstance(source, Mapping) or not _is_audio_source(source):
                continue
            if _is_terminal_preview_source(source):
                continue
            if source.get("transcription_state") != "completed":
                return True
            complete = await self._publish_source_transcript(
                source, context_id=context_id, draft_id=draft_id, source_id=source_id,
                position=position[source_id], delivery=delivery, now=now,
                active_lease=active_lease,
            )
            if not complete:
                return True
        return False

    async def _publish_source_transcript(
        self, source: Mapping[str, Any], *, context_id: str, draft_id: str,
        source_id: int, position: int, delivery: Any, now: datetime,
        active_lease: _SourceExecution | None,
    ) -> bool:
        epoch = source.get("input_epoch")
        text = await _storage_call(
            self.repository.read_audio_source_transcript,
            context_id, draft_id, source_id, epoch,
        )
        manifest = source.get("transcription_response_manifest")
        if (not isinstance(manifest, Mapping)
                and callable(getattr(self.repository, "ensure_numbered_retry_preview_manifest", None))):
            manifest = await _storage_call(
                self.repository.ensure_numbered_retry_preview_manifest,
                context_id, draft_id, source_id, now=self.clock(),
            )
            if isinstance(manifest, Mapping):
                source = next((row for row in await _storage_call(
                    self.repository.list_messages, context_id, draft_id,
                ) if row.get("message_id") == source_id), source)
                epoch = source.get("input_epoch", epoch)
        if not isinstance(text, str) or not isinstance(manifest, Mapping):
            return False
        parts = split_transcript(text)
        manifest_parts = manifest.get("parts")
        if not isinstance(manifest_parts, list) or len(manifest_parts) != len(parts):
            return False
        for part, metadata in zip(parts, manifest_parts):
            if not isinstance(metadata, Mapping):
                return False
            delivered = await self._publish_transcript_part(
                part, metadata, context_id=context_id, draft_id=draft_id,
                source_id=source_id, epoch=epoch, position=position, delivery=delivery,
                now=now, active_lease=active_lease,
            )
            if not delivered:
                return False
        return True

    async def _publish_transcript_part(
        self, part: TranscriptPart, metadata: Mapping[str, Any], *,
        context_id: str, draft_id: str, source_id: int, epoch: Any, position: int,
        delivery: Any, now: datetime, active_lease: _SourceExecution | None,
    ) -> bool:
        if not await self._source_lease_is_current(active_lease, source_id):
            return False
        notification = await _storage_call(
            self.repository.create_audio_preview_part_notification,
            context_id=context_id, draft_id=draft_id, source_id=source_id,
            input_epoch=epoch, notification_id=metadata["notification_id"],
            body=part.body, part_number=part.part_number,
            preview_position=position, now=now,
        )
        if _preview_delivery_terminal(notification) or notification.get("state") == "delivered":
            return True
        disposition = "delivery_unknown"
        try:
            if not await self._source_lease_is_current(active_lease, source_id):
                return False
            disposition = await delivery.publish_audio_preview_part(metadata["notification_id"])
        except Exception:
            logger.warning("Telegram audio preview send could not be confirmed")
        notification = await _storage_call(
            self.repository.get_notification, metadata["notification_id"],
        ) or {}
        if _preview_delivery_terminal(notification):
            return True
        return disposition == "delivered" and notification.get("state") == "delivered"

    async def _source_lease_is_current(
        self, active_lease: _SourceExecution | None, source_id: int,
    ) -> bool:
        return not (
            active_lease is not None and active_lease.lease.source_id == source_id
            and not await _storage_call(
                self.repository.is_audio_source_work_current,
                active_lease.lease, now=self.clock(),
            )
        )

    async def _cleanup_resources(self, resources_by_id: Mapping[tuple[str, Any], Any]) -> None:
        resources = list(resources_by_id.items())
        outcomes = await asyncio.gather(
            *(self._cleanup_one(kind, resource) for (kind, _identity), resource in resources),
            return_exceptions=True,
        )
        for result in outcomes:
            if isinstance(result, BaseException):
                logger.warning("Telegram preview resource cleanup did not complete")

    async def _cleanup_one(self, kind: str, resource: Any) -> bool:
        from services.connectors.telegram.audio import TelegramAudioTranscriber

        if kind == "telegram":
            delete = lambda: _storage_call(self.telegram_client.cleanup_download, resource)
        elif kind == "local":
            delete = lambda: _storage_call(resource.close)
        elif kind == "gemini":
            client, name = resource
            delete = lambda: _storage_call(client.aio.files.delete, name=name)
        else:
            return True
        return await TelegramAudioTranscriber._cleanup_copy("Telegram preview", delete)


def _original_time_label(source: Mapping[str, Any]) -> str | None:
    value = source.get("original_date")
    if isinstance(value, datetime):
        return value.strftime("%Y-%m-%d %H:%M UTC")
    if isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
            return parsed.strftime("%Y-%m-%d %H:%M UTC")
        except ValueError:
            return None
    return None


async def _storage_call(function: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    import inspect
    value = await asyncio.to_thread(function, *args, **kwargs)
    return await value if inspect.isawaitable(value) else value


def _is_audio_source(source: Mapping[str, Any]) -> bool:
    return bool(source.get("audio_file_id") or source.get("latest_input_file_id")
                or source.get("audio_input_state"))


def _is_terminal_preview_source(source: Mapping[str, Any]) -> bool:
    process = source.get("audio_processing")
    process = process if isinstance(process, Mapping) else {}
    return (
        source.get("transcription_state") == "failed"
        or source.get("audio_input_state") == "awaiting_resend"
        or process.get("stage") in {"failed", "awaiting_resend"}
    )


def _remember_cleanup(resources: dict[tuple[str, Any], Any], kind: str, resource: Any) -> None:
    identity = (id(resource[0]), resource[1]) if kind == "gemini" else id(resource)
    resources[(kind, identity)] = resource


def _local_audio_size(item: Any) -> int:
    data = item.get("data") if isinstance(item, Mapping) else getattr(item, "data", None)
    return len(data) if isinstance(data, bytes) else 0


def _preview_delivery_terminal(notification: Mapping[str, Any]) -> bool:
    from services.connectors.telegram.repository._common import NOTIFICATION_MAX_SENDS
    state = notification.get("state")
    if state == "delivered":
        return False
    return bool(
        state in {"failed", "superseded"}
        or notification.get("terminal_failure")
        or (type(notification.get("send_attempts_started")) is int
            and notification["send_attempts_started"] >= NOTIFICATION_MAX_SENDS
            and not notification.get("in_flight_attempt_id"))
    )


def _preview_retryable(error: BaseException) -> bool:
    from services.connectors.telegram.audio import TelegramAudioInputError
    from services.connectors.telegram.client import TelegramAPIError
    from services.connectors.telegram.runtime.save_fencing import _provider_error_retryable
    if isinstance(error, (TelegramAudioInputError, ValueError, TypeError, KeyError, FileNotFoundError)):
        return False
    if isinstance(error, TelegramAPIError) and error.category in {"authorization", "not_found", "size"}:
        return False
    return _provider_error_retryable(error)


__all__ = [
    "MAX_TELEGRAM_TEXT_LENGTH",
    "TranscriptManifest",
    "TranscriptPart",
    "TranscriptPartManifest",
    "TelegramAudioPreviewResult",
    "TelegramAudioPreviewRuntime",
    "prepare_transcript_manifest",
    "split_transcript",
]

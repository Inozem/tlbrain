"""Telegram audio download, transcription, and analysis orchestration."""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import struct
import tempfile
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from google.genai import types

from core.integrations.gemini.client import make_client
from core.integrations.gemini.transcription import transcribe_part
from core.operations.models import OperationError
from core.operations.retries import (
    ConfirmedStageFailure,
    ConfirmedStageSuccess,
    RetryBudgetExceeded,
    UnknownOutcome,
)
from services.connectors.telegram.source_order import order_messages
from services.connectors.telegram.audio_formats import MAX_AUDIO_BYTES, detect_audio_format
from services.connectors.telegram.client import TelegramAPIError


logger = logging.getLogger(__name__)

_DEFAULT_MAX_AUDIO_BYTES = MAX_AUDIO_BYTES
_DEFAULT_INLINE_REQUEST_LIMIT_BYTES = 18 * 1024 * 1024
_MAX_CONCURRENT_TRANSCRIPTIONS = 2
_WAVE_FORMAT_EXTENSIBLE = 0xFFFE
_PCM_SUBFORMAT_GUID = b"\x01\x00\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"


class TelegramAudioInputError(ValueError):
    """Raised when a Telegram audio item is malformed or unsupported."""

    def __init__(self, message: str, *, error_code: str = "unsupported_audio") -> None:
        self.error_code = error_code
        super().__init__(message)


def _checkpoint_audio_error_code(error: Exception) -> str:
    if isinstance(error, TelegramAudioInputError):
        return error.error_code
    if isinstance(error, FileNotFoundError):
        return "download_failed"
    if isinstance(error, TelegramAPIError):
        if error.category == "authorization":
            return "access_denied"
        if error.category == "size":
            return "audio_too_large"
        if error.category in {"rate_limited", "timeout", "transport", "unavailable"}:
            return "service_unavailable"
        return "download_failed"
    status = getattr(error, "code", None)
    if type(status) is not int:
        status = getattr(error, "status_code", None)
    if type(status) is not int:
        status = getattr(getattr(error, "response", None), "status_code", None)
    if type(status) is int:
        if status in {401, 403}:
            return "access_denied"
        if status in {408, 429} or status >= 500:
            return "service_unavailable"
    return "transcription_failed"


def _get(value: Any, key: str, default: Any = None) -> Any:
    if isinstance(value, Mapping):
        return value.get(key, default)
    return getattr(value, key, default)


def _wire_model(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json", by_alias=True, exclude_none=True)
    return value


def _request_size(part: types.Part, config: types.GenerateContentConfig) -> int:
    body = {
        "contents": _wire_model(types.UserContent(parts=[part])),
        "generationConfig": _wire_model(config),
    }
    return len(json.dumps(body, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))


def _inline_request_size(data_length: int, mime_type: str,
                         config: types.GenerateContentConfig) -> int:
    """Measure exact JSON request size without first materializing large Base64."""
    empty_part = types.Part(inline_data=types.Blob(data=b"", mime_type=mime_type))
    return _request_size(empty_part, config) + 4 * ((data_length + 2) // 3)


def _alaw_sample(value: int) -> int:
    value ^= 0x55
    sample = (value & 0x0F) << 4
    segment = (value & 0x70) >> 4
    if segment == 0:
        sample += 8
    elif segment == 1:
        sample += 0x108
    else:
        sample = (sample + 0x108) << (segment - 1)
    return sample if value & 0x80 else -sample


def _mulaw_sample(value: int) -> int:
    value = (~value) & 0xFF
    sample = ((value & 0x0F) << 3) + 0x84
    sample <<= (value & 0x70) >> 4
    return 0x84 - sample if value & 0x80 else sample - 0x84


def _raw_audio_wav(data: bytes, *, mime_type: str, sample_rate: int | None,
                   channels: int | None) -> bytes:
    """Prepare validated headerless audio as PCM16 WAV without resampling."""
    if sample_rate is None or channels is None:
        raise TelegramAudioInputError("Raw audio parameters are missing", error_code="invalid_audio")
    block_align = channels * 2
    byte_rate = sample_rate * block_align
    if (not 1 <= channels <= 0xFFFF or not 1 <= sample_rate <= 0xFFFFFFFF
            or block_align > 0xFFFF or byte_rate > 0xFFFFFFFF):
        raise TelegramAudioInputError("Raw audio parameters exceed WAV limits", error_code="invalid_audio")
    if mime_type == "audio/l16":
        pcm = bytearray(len(data))
        pcm[0::2] = data[1::2]
        pcm[1::2] = data[0::2]
    else:
        decoder = _alaw_sample if mime_type == "audio/alaw" else _mulaw_sample
        pcm = bytearray(len(data) * 2)
        for index, value in enumerate(data):
            struct.pack_into("<h", pcm, index * 2, decoder(value))

    extensible = channels > 2
    if extensible:
        fmt = struct.pack(
            "<HHIIHHHHI16s", _WAVE_FORMAT_EXTENSIBLE, channels, sample_rate,
            byte_rate, block_align, 16, 22, 16, 0, _PCM_SUBFORMAT_GUID,
        )
    else:
        fmt = struct.pack("<HHIIHH", 1, channels, sample_rate, byte_rate, block_align, 16)
    data_size = len(pcm)
    riff_size = 4 + 8 + len(fmt) + 8 + data_size
    if data_size > 0xFFFFFFFF or riff_size > 0xFFFFFFFF:
        raise TelegramAudioInputError("Prepared audio exceeds WAV limits", error_code="audio_too_large")
    return (b"RIFF" + struct.pack("<I", riff_size) + b"WAVE"
            + b"fmt " + struct.pack("<I", len(fmt)) + fmt
            + b"data" + struct.pack("<I", data_size) + bytes(pcm))


def _with_transcription(message: Any, transcription: str) -> Any:
    if isinstance(message, Mapping):
        result = dict(message)
        result["transcription"] = transcription
        return result
    model_copy = getattr(message, "model_copy", None)
    if callable(model_copy):
        return model_copy(update={"transcription": transcription})
    copy = getattr(message, "_replace", None)
    if callable(copy):
        return copy(transcription=transcription)
    raise TelegramAudioInputError("Unsupported Telegram message record")


async def _await_if_needed(value: Any) -> Any:
    return await value if inspect.isawaitable(value) else value


def _accepts_keyword(function: Any, keyword: str) -> bool:
    try:
        parameters = inspect.signature(function).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        or (parameter.name == keyword and parameter.kind in {
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        })
        for parameter in parameters
    )


def _is_confirmed_missing_resource(error: Exception) -> bool:
    """Recognize only explicit provider/Telegram absence responses."""
    if isinstance(error, TelegramAPIError):
        return error.category == "not_found"
    status = getattr(getattr(error, "response", None), "status_code", None)
    if status is None:
        status = getattr(error, "status_code", getattr(error, "code", None))
    if hasattr(status, "value"):
        status = status.value
    return type(status) is int and status == 404


class TelegramAudioTranscriber:
    """Transcribe audio messages, checkpoint each source, then analyze once."""

    def __init__(
        self,
        *,
        telegram_client: Any,
        repository: Any,
        gemini_client_factory: Callable[..., Any] = make_client,
        context_id: str | None = None,
        assert_current: Callable[[], Any] | None = None,
        cached_download: Any = None,
        on_download: Callable[[Any], Any] | None = None,
        defer_cleanup: bool = False,
        on_cleanup_resource: Callable[[str, Any], Any] | None = None,
        max_audio_bytes: int = _DEFAULT_MAX_AUDIO_BYTES,
        inline_request_limit_bytes: int = _DEFAULT_INLINE_REQUEST_LIMIT_BYTES,
    ) -> None:
        if max_audio_bytes <= 0 or inline_request_limit_bytes <= 0:
            raise ValueError("Audio size limits must be positive")
        self.telegram_client = telegram_client
        self.repository = repository
        self.gemini_client_factory = gemini_client_factory
        self.context_id = context_id
        self.assert_current = assert_current
        self.cached_download = cached_download
        self.on_download = on_download
        self.defer_cleanup = defer_cleanup
        self.on_cleanup_resource = on_cleanup_resource
        self.max_audio_bytes = max_audio_bytes
        self.inline_request_limit_bytes = inline_request_limit_bytes

    async def process_messages(
        self,
        messages: Sequence[Any],
        *,
        draft_id: str,
        analyze: Callable[[list[Any]], Any],
        retry_governor: Any = None,
        operation_id: str | None = None,
        operation_lease: Any = None,
        frozen_message_ids: Sequence[int] | None = None,
    ) -> Any:
        ordered = order_messages(messages, frozen_message_ids=frozen_message_ids)
        semaphore = asyncio.Semaphore(_MAX_CONCURRENT_TRANSCRIPTIONS)

        async def run_one(message: Any) -> tuple[int, Any]:
            async with semaphore:
                message_id = _get(message, "message_id")
                state = _get(message, "transcription_state")
                state = getattr(state, "value", state)
                saved_text = _get(message, "transcription_text")
                if state == "not_required":
                    return message_id, message
                if state == "completed" and isinstance(saved_text, str):
                    saved_text = await self._reconcile_completed_transcript(
                        message_id,
                        saved_text,
                        retry_governor=retry_governor,
                        operation_id=operation_id,
                        operation_lease=operation_lease,
                    )
                    return message_id, _with_transcription(message, saved_text)
                try:
                    transcript = await self._transcribe_with_checkpoint_policy(
                        message,
                        draft_id,
                        message_id,
                        retry_governor=retry_governor,
                        operation_id=operation_id,
                        operation_lease=operation_lease,
                    )
                    return message_id, _with_transcription(message, transcript)
                except Exception as error:
                    await self._checkpoint_terminal_failure(
                        draft_id,
                        message_id,
                        error,
                    )
                    raise

        outcomes = await asyncio.gather(*(run_one(message) for message in ordered), return_exceptions=True)
        failure = next((item for item in outcomes if isinstance(item, BaseException)), None)
        if failure is not None:
            raise failure

        rows = [row for _message_id, row in outcomes]
        result = analyze(rows)
        return await result if hasattr(result, "__await__") else result

    async def _reconcile_completed_transcript(
        self,
        message_id: int,
        saved_text: str,
        *,
        retry_governor: Any,
        operation_id: str | None,
        operation_lease: Any,
    ) -> str:
        """Reuse a completed checkpoint and reconcile a matching in-flight stage."""
        if retry_governor is not None and operation_id and operation_lease is not None:
            stage_key = f"telegram.audio.{message_id}"
            stage_record = await asyncio.to_thread(
                retry_governor.get_stage, operation_id, stage_key,
            )
            if stage_record.in_flight_attempt_id is not None:
                return await retry_governor.run_stage_async(
                    operation_id, stage_key, lambda: saved_text,
                    owner=operation_lease.owner, fence=operation_lease.fence,
                    reconcile=lambda: ConfirmedStageSuccess(saved_text),
                )
        return saved_text

    async def _transcribe_with_checkpoint_policy(
        self,
        message: Any,
        draft_id: str,
        message_id: int,
        *,
        retry_governor: Any,
        operation_id: str | None,
        operation_lease: Any,
    ) -> str:
        """Run transcription with governed retries when an operation lease exists."""
        if retry_governor is not None and operation_id and operation_lease is not None:
            return await self._transcribe_governed_stage(
                message,
                draft_id,
                message_id,
                retry_governor=retry_governor,
                operation_id=operation_id,
                operation_lease=operation_lease,
            )
        return await self._transcribe_and_checkpoint(message, draft_id, message_id)

    async def _transcribe_and_checkpoint(
        self,
        message: Any,
        draft_id: str,
        message_id: int,
    ) -> str:
        """Transcribe one audio message and persist its transcript checkpoint."""
        checkpointed = False

        async def checkpoint(text: str) -> None:
            nonlocal checkpointed
            if self.context_id is None:
                await _await_if_needed(self.repository.checkpoint_transcription(
                    draft_id, message_id, text,
                ))
            else:
                await _await_if_needed(self.repository.checkpoint_transcription(
                    self.context_id, draft_id, message_id, text,
                ))
            checkpointed = True

        transcribe = self._transcribe_message
        if _accepts_keyword(transcribe, "on_transcript"):
            transcript = await transcribe(message, on_transcript=checkpoint)
        else:
            # Preserve small injected transcriber fakes used by legacy callers.
            transcript = await transcribe(message)
            await checkpoint(transcript)
        if not checkpointed:
            raise RuntimeError("transcription checkpoint was not confirmed")
        return transcript

    async def _transcribe_governed_stage(
        self,
        message: Any,
        draft_id: str,
        message_id: int,
        *,
        retry_governor: Any,
        operation_id: str,
        operation_lease: Any,
    ) -> str:
        """Execute the transcription checkpoint as a retry-governed stage."""
        from services.connectors.telegram.runtime.save_fencing import _provider_error_retryable

        stage_key = f"telegram.audio.{message_id}"
        try:
            return await retry_governor.run_stage_async(
                operation_id,
                stage_key,
                lambda: self._transcribe_and_checkpoint(message, draft_id, message_id),
                owner=operation_lease.owner,
                fence=operation_lease.fence,
                retryable=lambda error: (
                    not isinstance(error, (ValueError, TypeError, KeyError))
                    and not (isinstance(error, TelegramAPIError)
                             and error.category in {"authorization", "not_found"})
                    and _provider_error_retryable(error)
                ),
                reconcile=lambda: ConfirmedStageFailure(OperationError(
                    code="unknown_outcome",
                    category="execution",
                    message="Transcription outcome was not checkpointed",
                    retryable=True,
                    stage=stage_key,
                )),
            )
        except Exception as error:
            await asyncio.to_thread(
                self._mark_governed_error_retryability,
                error,
                retry_governor=retry_governor,
                operation_id=operation_id,
                stage_key=stage_key,
            )
            raise

    @staticmethod
    def _mark_governed_error_retryability(
        error: Exception,
        *,
        retry_governor: Any,
        operation_id: str,
        stage_key: str,
    ) -> None:
        """Mark whether a governed failure can retry before terminal checkpointing."""
        if isinstance(error, UnknownOutcome):
            error.telegram_stage_retryable = True
            return
        try:
            stage_record = retry_governor.get_stage(operation_id, stage_key)
            last_error = stage_record.last_error
            error.telegram_stage_retryable = (
                True if last_error is None else bool(
                    last_error.retryable
                    and stage_record.failures < retry_governor.max_failures
                )
            )
        except Exception:
            error.telegram_stage_retryable = True

    async def _checkpoint_terminal_failure(
        self,
        draft_id: str,
        message_id: int,
        error: Exception,
    ) -> None:
        """Persist a terminal transcription failure while suppressing retryable ones."""
        failure_checkpoint = getattr(
            self.repository, "checkpoint_transcription_failure", None,
        )
        if (self.context_id is None or not callable(failure_checkpoint)
                or isinstance(error, RetryBudgetExceeded)
                or getattr(error, "telegram_stage_retryable", False)):
            return
        error_code = _checkpoint_audio_error_code(error)
        try:
            await _await_if_needed(failure_checkpoint(
                self.context_id, draft_id, message_id, error_code,
            ))
        except Exception:
            logger.warning("Telegram transcription failure checkpoint failed")

    async def _transcribe_message(
        self, message: Any, *, on_transcript: Callable[[str], Any] | None = None,
    ) -> str:
        file_id = _get(message, "audio_file_id")
        if not isinstance(file_id, str) or not file_id:
            raise TelegramAudioInputError("Audio message has no Telegram file ID")

        download = None
        client = None
        remote_name = None
        temporary_file = None
        checkpointed = False
        try:
            download = self.cached_download
            if download is None:
                download = await self._download_audio(file_id)
                if self.on_download is not None:
                    await _await_if_needed(self.on_download(download))
            await self._assert_current()
            data = _get(download, "data")
            mime_type = _get(download, "response_mime_type") or _get(download, "mime_type")
            if not isinstance(data, (bytes, bytearray, memoryview)):
                raise TelegramAudioInputError(
                    "Telegram audio payload is malformed", error_code="invalid_audio",
                )
            data = bytes(data)
            size_limit = min(self.max_audio_bytes, MAX_AUDIO_BYTES)
            declared_sizes = (
                _get(download, "size"), _get(download, "content_length"),
                _get(download, "file_size"), _get(message, "audio_file_size"),
            )
            for size_value in declared_sizes:
                if size_value is not None and (
                    isinstance(size_value, bool) or not isinstance(size_value, int)
                    or size_value < 0
                ):
                    raise TelegramAudioInputError(
                        "Telegram audio size is malformed", error_code="invalid_audio",
                    )
                if size_value is not None and size_value > size_limit:
                    raise TelegramAudioInputError(
                        "Telegram audio exceeds the supported size", error_code="audio_too_large",
                    )
            if len(data) > size_limit:
                raise TelegramAudioInputError(
                    "Telegram audio exceeds the supported size", error_code="audio_too_large",
                )
            if not data:
                raise TelegramAudioInputError("Telegram audio is empty", error_code="invalid_audio")

            source_mime = _get(message, "audio_mime_type")
            extension = _get(message, "audio_file_extension") or _get(download, "extension")
            validated = detect_audio_format(
                data,
                source_mime=source_mime,
                http_mime=mime_type,
                extension=extension,
            )
            if validated.error_code is not None or validated.mime_type is None:
                error_code = (
                    "audio_too_large" if validated.error_code == "too_large"
                    else "unsupported_audio" if validated.error_code == "unsupported_format"
                    else "conflicting_metadata" if validated.error_code == "conflicting_metadata"
                    else "invalid_audio"
                )
                message_text = (
                    "Telegram audio metadata conflicts (conflicting_metadata)"
                    if error_code == "conflicting_metadata"
                    else "Telegram audio format could not be validated"
                )
                raise TelegramAudioInputError(
                    message_text, error_code=error_code,
                )
            provider_data = data
            provider_mime = validated.mime_type
            if validated.mime_type in {"audio/l16", "audio/alaw", "audio/mulaw"}:
                from services.connectors.telegram.runtime.runtime import _offload
                provider_data = await _offload(
                    _raw_audio_wav, data, mime_type=validated.mime_type,
                    sample_rate=validated.sample_rate, channels=validated.channels,
                )
                provider_mime = "audio/wav"

            await self._assert_current()
            client = self.gemini_client_factory(single_attempt=True)
            config = _transcription_config()
            part = None
            if _inline_request_size(len(provider_data), provider_mime, config) <= self.inline_request_limit_bytes:
                inline_part = types.Part(
                    inline_data=types.Blob(data=provider_data, mime_type=provider_mime),
                )
                if _request_size(inline_part, config) <= self.inline_request_limit_bytes:
                    part = inline_part
            if part is None:
                temporary_file = tempfile.TemporaryFile(mode="w+b")
                temporary_file.write(provider_data)
                temporary_file.seek(0)
                await self._assert_current()
                uploaded = await client.aio.files.upload(
                    file=temporary_file,
                    config=types.UploadFileConfig(mime_type=provider_mime),
                )
                remote_name = _get(uploaded, "name")
                uri = _get(uploaded, "uri")
                if not isinstance(remote_name, str) or not remote_name:
                    remote_name = None
                if remote_name is None or not isinstance(uri, str) or not uri:
                    raise RuntimeError("Gemini Files upload returned an invalid resource")
                part = types.Part(file_data=types.FileData(file_uri=uri, mime_type=provider_mime))

            await self._assert_current()
            transcript = await transcribe_part(client, part)
            if on_transcript is not None:
                await _await_if_needed(on_transcript(transcript))
                checkpointed = True
            return transcript
        finally:
            if self.defer_cleanup:
                if temporary_file is not None:
                    await self._record_cleanup_resource("local", temporary_file)
                if client is not None and remote_name:
                    await self._record_cleanup_resource("gemini", (client, remote_name))
                if download is not None:
                    await self._record_cleanup_resource("telegram", download)
            else:
                if checkpointed and temporary_file is not None:
                    await self._cleanup_copy("local", temporary_file.close)
            if not self.defer_cleanup and checkpointed and client is not None and remote_name:
                await self._cleanup_copy(
                    "Gemini", lambda: client.aio.files.delete(name=remote_name),
                )
            if not self.defer_cleanup and checkpointed and download is not None:
                await self._cleanup_copy(
                    "Telegram", lambda: self.telegram_client.cleanup_download(download),
                )

    @staticmethod
    async def _cleanup_copy(label: str, delete: Callable[[], Any]) -> bool:
        """Make one deletion attempt and at most two in-request retries."""
        for attempt in range(3):
            try:
                await _await_if_needed(delete())
                return True
            except FileNotFoundError:
                return True
            except Exception as error:
                if _is_confirmed_missing_resource(error):
                    return True
                if attempt == 2:
                    logger.warning("%s temporary audio cleanup exhausted its attempts", label)
                    return False
        return False

    async def _record_cleanup_resource(self, kind: str, resource: Any) -> None:
        if self.on_cleanup_resource is not None:
            await _await_if_needed(self.on_cleanup_resource(kind, resource))

    async def _download_audio(self, file_id: str) -> Any:
        """Fence and download through compatible Telegram client signatures."""
        await self._assert_current()
        download_audio = self.telegram_client.download_audio
        try:
            if self.assert_current is not None and _accepts_keyword(download_audio, "assert_current"):
                return await download_audio(file_id, assert_current=self._assert_current)
            return await download_audio(file_id)
        except TelegramAPIError as error:
            if error.category == "size":
                raise TelegramAudioInputError(
                    "Telegram audio exceeds the supported size", error_code="audio_too_large",
                ) from None
            raise

    async def _assert_current(self) -> None:
        if self.assert_current is None:
            return
        from services.connectors.telegram.runtime.runtime import _offload
        await _offload(self.assert_current)


def _transcription_config() -> types.GenerateContentConfig:
    from core.integrations.gemini.transcription import transcription_config

    return transcription_config()

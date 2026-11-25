"""Pure transcript chunking and identity preparation for Telegram audio previews.

This module deliberately does not send messages or persist preview state. It
produces the stable, bounded manifest that a later publication transaction can
store alongside the verified transcript.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Any


MAX_TELEGRAM_TEXT_LENGTH = 4_000
FALLBACK_PREFIX_ALLOWANCE = 192
MAX_PREPARED_REPLY_LENGTH = MAX_TELEGRAM_TEXT_LENGTH - FALLBACK_PREFIX_ALLOWANCE
_NUMBERING_HEADROOM = 32
_CHUNK_TEXT_LENGTH = MAX_PREPARED_REPLY_LENGTH - _NUMBERING_HEADROOM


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


__all__ = [
    "MAX_TELEGRAM_TEXT_LENGTH",
    "TranscriptManifest",
    "TranscriptPart",
    "TranscriptPartManifest",
    "prepare_transcript_manifest",
    "split_transcript",
]

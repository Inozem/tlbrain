"""Pure contracts for preparing Telegram audio preview manifests."""

from __future__ import annotations

import hashlib

import pytest

from services.connectors.telegram.audio_preview import (
    FALLBACK_PREFIX_ALLOWANCE,
    MAX_PREPARED_REPLY_LENGTH,
    MAX_TELEGRAM_TEXT_LENGTH,
    prepare_transcript_manifest,
    split_transcript,
)


def test_split_transcript_keeps_short_reply_exactly_inline():
    text = "Short transcript with שלום."

    parts = split_transcript(text)

    assert len(parts) == 1
    assert parts[0].part_number == 1
    assert parts[0].text == text
    assert parts[0].body == text


def test_split_transcript_numbers_multipart_bodies_without_losing_text():
    text = "Ж" * (MAX_TELEGRAM_TEXT_LENGTH + 100)

    parts = split_transcript(text)

    assert [part.part_number for part in parts] == list(range(1, len(parts) + 1))
    assert "".join(part.text for part in parts) == text
    assert all(part.text in part.body for part in parts)
    assert all(str(part.part_number) in part.body for part in parts)
    assert all(len(part.body) <= MAX_TELEGRAM_TEXT_LENGTH for part in parts)
    assert all(len(part.body) <= MAX_PREPARED_REPLY_LENGTH for part in parts)
    assert split_transcript(text) == parts


def test_manifest_binds_stable_part_ids_to_source_generation_text_and_target():
    text = "transcript " * 900
    kwargs = {
        "context_id": "context-1",
        "draft_id": "draft-1",
        "source_id": 45,
        "input_epoch": 2,
        "accepted_audio_message_id": 700,
        "original_time_label": "2026-11-24 12:00 UTC",
    }

    first = prepare_transcript_manifest(text, **kwargs)
    same_source_after_draft_composition_change = prepare_transcript_manifest(text, **kwargs)
    changed_generation = prepare_transcript_manifest(text, **{**kwargs, "input_epoch": 3})
    changed_target = prepare_transcript_manifest(text, **{**kwargs, "accepted_audio_message_id": 701})

    assert first == same_source_after_draft_composition_change
    assert [part.notification_id for part in first.parts] != [
        part.notification_id for part in changed_generation.parts
    ]
    assert [part.notification_id for part in first.parts] != [
        part.notification_id for part in changed_target.parts
    ]
    assert first.transcript_sha256 == hashlib.sha256(text.encode("utf-8")).hexdigest()
    assert first.transcript_byte_length == len(text.encode("utf-8"))
    assert first.original_time_label == kwargs["original_time_label"]
    assert [part.part_number for part in first.parts] == list(range(1, len(first.parts) + 1))
    assert len({part.notification_id for part in first.parts}) == len(first.parts)


def test_manifest_projection_is_bounded_metadata_without_transcript_bodies():
    text = "абвгд" * 200_000
    manifest = prepare_transcript_manifest(
        text,
        context_id="context-1",
        draft_id="draft-1",
        source_id=45,
        input_epoch=1,
        accepted_audio_message_id=700,
    )

    projection = manifest.to_dict()
    assert text not in str(projection)
    assert all("text" not in part and "body" not in part for part in projection["parts"])
    assert len(str(projection).encode("utf-8")) < 256 * 1024


def test_fallback_prefix_fits_each_prepared_body_without_changing_part_identity():
    single_part_text = "Y" * MAX_PREPARED_REPLY_LENGTH
    single_part = split_transcript(single_part_text)
    bounded_fallback_prefix = "F" * FALLBACK_PREFIX_ALLOWANCE
    assert len(single_part) == 1
    assert single_part[0].body == single_part_text
    assert len(single_part[0].body) + len(bounded_fallback_prefix) == MAX_TELEGRAM_TEXT_LENGTH

    text = "X" * MAX_TELEGRAM_TEXT_LENGTH
    kwargs = {
        "context_id": "context-1",
        "draft_id": "draft-1",
        "source_id": 45,
        "input_epoch": 1,
        "accepted_audio_message_id": 700,
    }

    parts = split_transcript(text)
    manifest = prepare_transcript_manifest(text, **kwargs)
    assert len(parts) > 1
    assert all(len(part.body) + len(bounded_fallback_prefix) <= MAX_TELEGRAM_TEXT_LENGTH
               for part in parts)
    assert [part.part_number for part in parts] == [part.part_number for part in manifest.parts]
    assert len(parts[0].body) <= MAX_PREPARED_REPLY_LENGTH


def test_split_transcript_rejects_whitespace_only_and_preserves_substantive_whitespace():
    with pytest.raises(ValueError, match="non-whitespace"):
        split_transcript(" \t\n ")

    text = "  transcript with surrounding whitespace \n"
    part, = split_transcript(text)
    assert part.text == text
    assert part.body == text


@pytest.mark.parametrize(
    ("field", "value"),
    [("source_id", 0), ("input_epoch", -1), ("accepted_audio_message_id", True)],
)
def test_manifest_rejects_invalid_positive_identifiers(field, value):
    kwargs = {
        "context_id": "context-1",
        "draft_id": "draft-1",
        "source_id": 45,
        "input_epoch": 1,
        "accepted_audio_message_id": 700,
    }
    kwargs[field] = value

    with pytest.raises(ValueError):
        prepare_transcript_manifest("transcript", **kwargs)

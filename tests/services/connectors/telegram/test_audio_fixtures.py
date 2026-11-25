"""Self-checks for shared synthetic Telegram audio fixtures."""

from __future__ import annotations

import struct

import pytest

from tests.fixtures import telegram_audio_media as media


pytestmark = pytest.mark.offline


def _ogg_pages(data: bytes):
    offset = 0
    pages = []
    while offset < len(data):
        assert data[offset : offset + 4] == b"OggS"
        segment_count = data[offset + 26]
        header_end = offset + 27 + segment_count
        page_end = header_end + sum(data[offset + 27 : header_end])
        page = data[offset:page_end]
        assert len(page) == page_end - offset
        stored_crc = struct.unpack_from("<I", page, 22)[0]
        checked_page = bytearray(page)
        checked_page[22:26] = bytes(4)
        assert media._ogg_crc(checked_page) == stored_crc
        pages.append(page)
        offset = page_end
    assert offset == len(data)
    return pages


def test_ogg_fixtures_have_checkable_opus_and_unsupported_pages():
    pages = _ogg_pages(media.OGG_OPUS)
    assert [struct.unpack_from("<I", page, 18)[0] for page in pages] == list(range(len(pages)))
    first_packet = pages[0][27 + pages[0][26] :]
    assert first_packet.startswith(b"OpusHead")

    unsupported = _ogg_pages(media.OGG_UNSUPPORTED_STREAM)
    assert any(b"\x01vorbis" in page for page in unsupported)
    with pytest.raises(AssertionError):
        _ogg_pages(media.OGG_CORRUPT)


def test_audio_sample_catalog_covers_supported_mime_types():
    from services.connectors.telegram.audio_formats import detect_audio_format

    assert all(isinstance(sample, bytes) and sample for sample in media.AUDIO_SAMPLES.values())
    assert len(media.AUDIO_SAMPLES) == 16
    assert {"audio/mpeg", "audio/opus", "audio/x-m4a", "audio/x-wav"} <= media.AUDIO_SAMPLES.keys()
    for mime_type, sample in media.AUDIO_SAMPLES.items():
        source_mime = f"{mime_type}; rate=48000" if mime_type == "audio/l16" else mime_type
        result = detect_audio_format(sample, source_mime=source_mime)
        assert result.error_code is None and result.mime_type is not None, mime_type
    assert media.AUDIO_SAMPLES["audio/ogg"] == media.OGG_OPUS


def test_boundary_samples_and_sdk_transcripts_are_fixed_and_synthetic():
    assert len(media.size_boundary_sample(media.MAX_AUDIO_BYTES)) == media.MAX_AUDIO_BYTES
    assert len(media.size_boundary_sample(media.MAX_AUDIO_BYTES + 1)) == media.MAX_AUDIO_BYTES + 1
    assert media.BOUNDARY_SAMPLE_MIME_TYPE == "audio/alaw"
    assert media.size_boundary_sample(4) == bytes.fromhex("d5 d5 d5 d5")
    assert media.INLINE_REQUEST_LIMIT_BYTES == 18 * media.MIB
    assert set(media.TRANSCRIPTIONS) == {"russian", "english", "mixed"}

    from tests.fixtures.sdk_fakes import FakeGeminiClient, sdk_fakes

    sdk_fakes.reset()
    client = FakeGeminiClient(api_key="pytest-synthetic-key")
    try:
        for language, expected in media.TRANSCRIPTIONS.items():
            assert media.queue_transcription(sdk_fakes.gemini, language) == expected
            response = client.models.generate_content(
                model="gemini-3.5-transcribe", contents=[], config={},
            )
            assert response == {"text": expected}
        calls = [event for event in sdk_fakes.trace if event["operation"] == "generate_content"]
        assert len(calls) == len(media.TRANSCRIPTIONS)
    finally:
        sdk_fakes.reset()

"""Contract tests for Telegram audio format detection.

The detector is introduced by T008.  Its public test contract is
``detect_audio_format(data, *, source_mime=None, http_mime=None,
extension=None)`` returning an object with ``mime_type``,
``detection_method``, ``sample_rate``, ``channels`` and ``error_code`` fields.
Successful results use ``error_code is None``; ``detection_method`` is
``"content"`` for a reliable container signature and ``"declared"`` for
headerless raw audio.  Failure categories are stable codes, not UI text.

Importing the future detector only when a test invokes it keeps this module
collectable before T008 while making the missing implementation explicit at
test execution time.
"""

from __future__ import annotations

import importlib
import struct

import pytest

from tests.fixtures import telegram_audio_media as media


pytestmark = pytest.mark.offline


def _detect(data, *, source_mime=None, http_mime=None, extension=None):
    try:
        module = importlib.import_module("services.connectors.telegram.audio_formats")
    except ModuleNotFoundError as exc:
        if exc.name == "services.connectors.telegram.audio_formats":
            pytest.fail("audio_formats detector is not implemented yet (T008)")
        raise
    return module.detect_audio_format(
        data,
        source_mime=source_mime,
        http_mime=http_mime,
        extension=extension,
    )


def _assert_valid(result, mime_type, *, method="content", sample_rate=None, channels=None):
    assert result.error_code is None
    assert result.mime_type == mime_type
    assert result.detection_method == method
    assert result.sample_rate == sample_rate
    assert result.channels == channels


def _assert_rejected(result, error_code):
    assert result.mime_type is None
    assert result.detection_method is None
    assert result.error_code == error_code


def _ogg_page(data: bytes) -> tuple[bytearray, int]:
    """Return the first synthetic page and its end offset."""
    assert data[:4] == b"OggS"
    segment_count = data[26]
    header_end = 27 + segment_count
    page_end = header_end + sum(data[27:header_end])
    return bytearray(data[:page_end]), page_end


def _with_page_crc(page: bytearray) -> bytes:
    page[22:26] = bytes(4)
    struct.pack_into("<I", page, 22, media._ogg_crc(page))
    return bytes(page)


def _ogg_with_invalid_opus_head() -> bytes:
    page, page_end = _ogg_page(media.OGG_OPUS)
    packet_offset = 27 + page[26]
    assert page[packet_offset : packet_offset + 8] == b"OpusHead"
    page[packet_offset + 9] = 0  # OpusHead requires at least one channel.
    return _with_page_crc(page) + media.OGG_OPUS[page_end:]


def _ogg_with_orphan_continuation() -> bytes:
    page, page_end = _ogg_page(media.OGG_OPUS)
    page[5] |= 0x01  # First page cannot continue a packet from a prior page.
    return _with_page_crc(page) + media.OGG_OPUS[page_end:]


@pytest.mark.parametrize(
    ("mime_type", "sample", "kwargs"),
    [
        ("audio/aac", media.AUDIO_SAMPLES["audio/aac"], {}),
        ("audio/aiff", media.AUDIO_SAMPLES["audio/aiff"], {}),
        ("audio/flac", media.AUDIO_SAMPLES["audio/flac"], {}),
        ("audio/m4a", media.AUDIO_SAMPLES["audio/m4a"], {}),
        ("audio/mp3", media.AUDIO_SAMPLES["audio/mp3"], {}),
        ("audio/mp4", media.AUDIO_SAMPLES["audio/mp4"], {}),
        ("audio/ogg", media.OGG_OPUS, {}),
        ("audio/wav", media.AUDIO_SAMPLES["audio/wav"], {}),
        ("audio/webm", media.AUDIO_SAMPLES["audio/webm"], {}),
        (
            "audio/l16",
            media.L16[: len(media.L16) - len(media.L16) % 2],
            {"source_mime": "audio/l16; rate=16000", "http_mime": "application/octet-stream"},
        ),
        (
            "audio/alaw",
            media.ALAW,
            {"source_mime": "audio/alaw", "http_mime": "application/octet-stream"},
        ),
        (
            "audio/mulaw",
            media.MULAW,
            {"source_mime": "application/octet-stream", "http_mime": "audio/mulaw"},
        ),
    ],
)
def test_valid_legacy_containers_and_explicit_raw_formats_are_accepted(mime_type, sample, kwargs):
    result = _detect(sample, **kwargs)

    if mime_type in {"audio/l16", "audio/alaw", "audio/mulaw"}:
        rate = 16000 if mime_type == "audio/l16" else 8000
        _assert_valid(result, mime_type, method="declared", sample_rate=rate, channels=1)
    else:
        _assert_valid(result, mime_type)


@pytest.mark.parametrize("http_mime", ["application/octet-stream", None])
def test_generic_or_missing_http_mime_does_not_hide_a_valid_ogg(http_mime):
    result = _detect(media.OGG_OPUS, source_mime="audio/ogg", http_mime=http_mime)
    _assert_valid(result, "audio/ogg")


@pytest.mark.parametrize(
    ("source_mime", "http_mime", "sample", "expected"),
    [
        (" AUDIO/X-WAV ; charset=binary ", None, media.AUDIO_SAMPLES["audio/wav"], "audio/wav"),
        (" AUDIO/X-M4A ; codecs=mp4a.40.2 ", None, media.AUDIO_SAMPLES["audio/m4a"], "audio/m4a"),
        (None, " Audio/MPEG ; codecs=mp3 ", media.AUDIO_SAMPLES["audio/mp3"], "audio/mp3"),
        (" AUDIO/OPUS ", "application/octet-stream", media.OGG_OPUS, "audio/ogg"),
    ],
)
def test_mime_aliases_are_normalized_and_container_content_wins(
    source_mime, http_mime, sample, expected,
):
    result = _detect(sample, source_mime=source_mime, http_mime=http_mime)

    _assert_valid(result, expected)


@pytest.mark.parametrize(
    ("source_mime", "http_mime", "sample", "expected"),
    [
        ("audio/mulaw", "application/octet-stream", media.AUDIO_SAMPLES["audio/wav"], "audio/wav"),
        ("audio/wav", "audio/mulaw", media.AUDIO_SAMPLES["audio/wav"], "audio/wav"),
        ("audio/wav", "audio/mulaw", media.OGG_OPUS, "audio/ogg"),
    ],
)
def test_content_signature_overrides_conflicting_labels_when_it_proves_a_container(
    source_mime, http_mime, sample, expected,
):
    result = _detect(
        sample,
        source_mime=source_mime,
        http_mime=http_mime,
    )

    _assert_valid(result, expected)


def test_conflicting_raw_mime_declarations_are_rejected():
    result = _detect(
        media.L16,
        source_mime="audio/l16; rate=16000",
        http_mime="audio/mulaw",
    )

    _assert_rejected(result, "conflicting_metadata")


def test_headerless_raw_audio_needs_an_explicit_format_declaration():
    result = _detect(
        media.ALAW,
        source_mime="application/octet-stream",
        http_mime="application/octet-stream",
        extension=".alaw",
    )

    _assert_rejected(result, "unsupported_format")


def test_unknown_bytes_are_rejected_even_with_an_audio_extension():
    result = _detect(b"unrecognized binary payload", extension=".ogg")

    _assert_rejected(result, "unsupported_format")


@pytest.mark.parametrize("rate", [8000, 11025, 16000, 22050, 24000, 32000, 44100, 48000])
def test_l16_accepts_only_supported_explicit_sample_rates(rate):
    sample = media.L16[: len(media.L16) - len(media.L16) % 2]
    result = _detect(
        sample,
        source_mime=f"audio/l16; rate={rate}",
        http_mime="application/octet-stream",
    )

    _assert_valid(result, "audio/l16", method="declared", sample_rate=rate, channels=1)


@pytest.mark.parametrize(
    ("source_mime", "expected_error"),
    [
        ("audio/l16", "missing_parameters"),
        ("audio/l16; rate=7999", "invalid_parameters"),
        ("audio/l16; rate=fast", "invalid_parameters"),
        ("audio/alaw; channels=0", "invalid_parameters"),
        ("audio/mulaw; rate=-8000", "invalid_parameters"),
    ],
)
def test_raw_audio_requires_valid_declared_parameters(source_mime, expected_error):
    sample = media.L16 if source_mime.startswith("audio/l16") else media.ALAW
    result = _detect(sample, source_mime=source_mime)

    _assert_rejected(result, expected_error)


@pytest.mark.parametrize(
    ("mime_type", "sample"),
    [("audio/alaw", media.ALAW), ("audio/mulaw", media.MULAW)],
)
def test_g711_defaults_to_mono_8000_hz(mime_type, sample):
    result = _detect(
        sample,
        source_mime=mime_type,
        http_mime="application/octet-stream",
    )

    _assert_valid(result, mime_type, method="declared", sample_rate=8000, channels=1)


@pytest.mark.parametrize(
    ("mime_type", "sample", "source_mime", "http_mime", "rate", "channels"),
    [
        (
            "audio/l16",
            media.L16[: len(media.L16) - len(media.L16) % 4],
            "application/octet-stream",
            "audio/l16; rate=44100; channels=2",
            44100,
            2,
        ),
        (
            "audio/alaw",
            media.ALAW[: len(media.ALAW) - len(media.ALAW) % 3],
            "application/octet-stream",
            "audio/alaw; rate=16000; channels=3",
            16000,
            3,
        ),
        (
            "audio/mulaw",
            media.MULAW[: len(media.MULAW) - len(media.MULAW) % 2],
            "audio/mulaw; rate=22050; channels=2",
            "application/octet-stream",
            22050,
            2,
        ),
    ],
)
def test_raw_audio_parses_explicit_rates_channels_and_http_only_declarations(
    mime_type, sample, source_mime, http_mime, rate, channels,
):
    result = _detect(sample, source_mime=source_mime, http_mime=http_mime)

    _assert_valid(
        result,
        mime_type,
        method="declared",
        sample_rate=rate,
        channels=channels,
    )


def test_conflicting_raw_parameters_are_rejected():
    result = _detect(
        media.ALAW,
        source_mime="audio/alaw; rate=8000; channels=1",
        http_mime="audio/alaw; rate=16000; channels=1",
    )

    _assert_rejected(result, "conflicting_metadata")


@pytest.mark.parametrize(
    ("mime_type", "sample", "source_mime"),
    [
        (
            "audio/l16",
            media.L16[: len(media.L16) - len(media.L16) % 4],
            "audio/l16; rate=16000; channels=2",
        ),
        (
            "audio/alaw",
            media.ALAW[: len(media.ALAW) - len(media.ALAW) % 2],
            "audio/alaw; channels=2",
        ),
        (
            "audio/mulaw",
            media.MULAW[: len(media.MULAW) - len(media.MULAW) % 2],
            "audio/mulaw; channels=2",
        ),
    ],
)
def test_incomplete_multichannel_raw_frames_are_rejected(mime_type, sample, source_mime):
    assert len(sample) >= 2
    incomplete_frame = sample[:-1] if mime_type != "audio/l16" else sample[:-2]
    result = _detect(
        incomplete_frame,
        source_mime=source_mime,
    )

    _assert_rejected(result, "invalid_audio")


@pytest.mark.parametrize(
    ("sample", "error_code"),
    [
        (b"", "empty_input"),
        (b"<html><body>not audio</body></html>  ", "invalid_audio"),
        (b'{"message":"not audio"}  ', "invalid_audio"),
        (b"OggS" + bytes(128), "corrupt_audio"),
        (media.OGG_CORRUPT, "corrupt_audio"),
        (media.OGG_OPUS[:-1], "corrupt_audio"),
    ],
)
def test_empty_html_json_fake_ogg_checksum_and_truncation_are_rejected(sample, error_code):
    result = _detect(
        sample,
        source_mime="audio/ogg",
        http_mime="application/octet-stream",
    )

    _assert_rejected(result, error_code)


@pytest.mark.parametrize(
    "sample",
    [_ogg_with_invalid_opus_head(), _ogg_with_orphan_continuation()],
)
def test_ogg_pages_need_valid_opus_headers_and_continuations(sample):
    result = _detect(sample, source_mime="audio/ogg")

    _assert_rejected(result, "corrupt_audio")


def test_well_formed_ogg_with_unsupported_codec_is_distinct_from_corruption():
    result = _detect(
        media.OGG_UNSUPPORTED_STREAM,
        source_mime="audio/ogg",
    )

    _assert_rejected(result, "unsupported_format")


@pytest.mark.parametrize(
    ("sample", "mime_type", "frame_size"),
    [
        (b"<html><body>bad aligned html</body></html>  ", "audio/alaw", 1),
        (b'{"error":"aligned json"}  ', "audio/l16; rate=16000", 2),
    ],
)
def test_frame_aligned_html_and_json_are_not_accepted_as_raw_audio(sample, mime_type, frame_size):
    sample += b" " * (-len(sample) % frame_size)
    assert len(sample) % frame_size == 0
    result = _detect(
        sample,
        source_mime=mime_type,
        http_mime="application/octet-stream",
    )

    _assert_rejected(result, "invalid_audio")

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


def _make_ogg_page(serial: int, sequence: int, flags: int, granule: int,
                   lacing: bytes, payload: bytes) -> bytes:
    page = bytearray(
        b"OggS\x00" + bytes([flags]) + struct.pack("<QII", granule, serial, sequence)
        + bytes(4) + bytes([len(lacing)]) + lacing + payload
    )
    struct.pack_into("<I", page, 22, media._ogg_crc(page))
    return bytes(page)


def _ogg_with_continued_opus_tags(*, suffix: bytes = bytes(12)) -> bytes:
    head_page, _ = _ogg_page(media.OGG_OPUS)
    packet_offset = 27 + head_page[26]
    head = bytes(head_page[packet_offset:])
    # Reuse the first valid audio packet from the deterministic Ogg fixture.
    offset = 0
    while offset < len(media.OGG_OPUS):
        original_page, end = _ogg_page(media.OGG_OPUS[offset:])
        if original_page[5] & 0x04:
            segment_count = original_page[26]
            payload_start = 27 + segment_count
            audio_packet = bytes(original_page[payload_start:payload_start + original_page[27]])
            break
        offset += end
    comment = b"TITLE=" + b"x" * 300
    tags = (
        b"OpusTags" + struct.pack("<I", 7) + b"fixture" + struct.pack("<I", 1)
        + struct.pack("<I", len(comment)) + comment + suffix
    )
    serial = struct.unpack_from("<I", head_page, 14)[0]
    split = 255
    return b"".join((
        _make_ogg_page(serial, 0, 0x02, 0, bytes([len(head)]), head),
        _make_ogg_page(serial, 1, 0, 0xFFFFFFFFFFFFFFFF, b"\xff", tags[:split]),
        _make_ogg_page(serial, 2, 0x01, 0,
                       bytes([len(tags) - split]), tags[split:]),
        _make_ogg_page(serial, 3, 0x04, 0, bytes([len(audio_packet)]), audio_packet),
    ))


def _opus_pages_with_head(head: bytes) -> bytes:
    first, first_end = _ogg_page(media.OGG_OPUS)
    serial = struct.unpack_from("<I", first, 14)[0]
    head_page = _make_ogg_page(serial, 0, 0x02, 0, bytes([len(head)]), head)
    return head_page + media.OGG_OPUS[first_end:]


def _opus_pages_with_head_granule(granule: int) -> bytes:
    first, first_end = _ogg_page(media.OGG_OPUS)
    serial = struct.unpack_from("<I", first, 14)[0]
    head = bytes(first[27 + first[26]:])
    return _make_ogg_page(serial, 0, 0x02, granule, bytes([len(head)]), head) + media.OGG_OPUS[first_end:]


def _ogg_with_opus_tags_granule(granule: int) -> bytes:
    head, head_end = _ogg_page(media.OGG_OPUS)
    tags, tags_end = _ogg_page(media.OGG_OPUS[head_end:])
    struct.pack_into("<Q", tags, 6, granule)
    return bytes(head) + _with_page_crc(tags) + media.OGG_OPUS[head_end + tags_end:]


def _ogg_with_tags_and_audio_on_same_page() -> bytes:
    head_page, head_end = _ogg_page(media.OGG_OPUS)
    tags_page, tags_end = _ogg_page(media.OGG_OPUS[head_end:])
    audio_page, _ = _ogg_page(media.OGG_OPUS[head_end + tags_end:])
    tag_count = tags_page[26]
    tags_start = 27 + tag_count
    tags = bytes(tags_page[tags_start:])
    audio_count = audio_page[26]
    audio_start = 27 + audio_count
    audio = bytes(audio_page[audio_start:audio_start + audio_page[27]])
    serial = struct.unpack_from("<I", head_page, 14)[0]
    combined = _make_ogg_page(
        serial, 1, 0x04, 0,
        bytes([len(tags), len(audio)]),
        tags + audio,
    )
    return bytes(head_page) + combined


def _mp4_box(kind: bytes, payload: bytes) -> bytes:
    return struct.pack(">I", len(payload) + 8) + kind + payload


def _video_only_mp4() -> bytes:
    ftyp = _mp4_box(b"ftyp", b"isom" + bytes(4) + b"isom")
    handler = _mp4_box(b"hdlr", bytes(8) + b"vide" + bytes(4))
    moov = _mp4_box(b"moov", _mp4_box(b"trak", _mp4_box(b"mdia", handler)))
    return ftyp + moov


def _audio_video_mp4() -> bytes:
    ftyp = _mp4_box(b"ftyp", b"isom" + bytes(4) + b"isom")
    audio_handler = _mp4_box(b"hdlr", bytes(8) + b"soun" + bytes(4))
    video_handler = _mp4_box(b"hdlr", bytes(8) + b"vide" + bytes(4))
    audio_track = _mp4_box(b"trak", _mp4_box(b"mdia", audio_handler))
    video_track = _mp4_box(b"trak", _mp4_box(b"mdia", video_handler))
    moov = _mp4_box(b"moov", audio_track + video_track)
    return ftyp + moov + _mp4_box(b"mdat", b"media")


def _video_only_webm() -> bytes:
    ebml_header = b"\x1a\x45\xdf\xa3\x87\x42\x82\x84webm"
    track_entry = b"\xae\x83\x83\x81\x01"  # TrackEntry { TrackType: video }
    tracks = b"\x16\x54\xae\x6b" + bytes([0x80 | len(track_entry)]) + track_entry
    segment_payload = tracks
    segment = b"\x18\x53\x80\x67" + bytes([0x80 | len(segment_payload)]) + segment_payload
    return ebml_header + segment


def _ogg_with_empty_final_eos_page() -> bytes:
    data = bytearray(media.OGG_OPUS)
    page, end = _ogg_page(data)
    offset = end
    while offset < len(data):
        page, end = _ogg_page(data[offset:])
        if offset + end == len(data):
            page[5] &= ~0x04
            serial = struct.unpack_from("<I", page, 14)[0]
            sequence = struct.unpack_from("<I", page, 18)[0]
            fixed = _with_page_crc(page)
            return bytes(data[:offset]) + fixed + _make_ogg_page(
                serial, sequence + 1, 0x04, 0, b"", b"",
            )
        offset += end
    raise AssertionError("fixture has no final Ogg page")


def _audio_track_without_media_mp4() -> bytes:
    ftyp = _mp4_box(b"ftyp", b"isom" + bytes(4) + b"isom")
    handler = _mp4_box(b"hdlr", bytes(8) + b"soun" + bytes(4))
    moov = _mp4_box(b"moov", _mp4_box(b"trak", _mp4_box(b"mdia", handler)))
    return ftyp + moov


def _misplaced_audio_handler_mp4() -> bytes:
    ftyp = _mp4_box(b"ftyp", b"isom" + bytes(4) + b"isom")
    handler = _mp4_box(b"hdlr", bytes(8) + b"soun" + bytes(4))
    moov = _mp4_box(b"moov", _mp4_box(b"udta", handler))
    return ftyp + moov + _mp4_box(b"mdat", b"media")


def _audio_declared_without_media_webm() -> bytes:
    ebml_header = b"\x1a\x45\xdf\xa3\x87\x42\x82\x84webm"
    track_entry = b"\xae\x86\xd7\x81\x01\x83\x81\x02"  # Track 1, audio.
    tracks = b"\x16\x54\xae\x6b" + bytes([0x80 | len(track_entry)]) + track_entry
    segment = b"\x18\x53\x80\x67" + bytes([0x80 | len(tracks)]) + tracks
    return ebml_header + segment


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


def test_valid_container_wins_over_malformed_raw_mime_parameters():
    result = _detect(
        media.OGG_OPUS,
        source_mime="audio/l16; rate=fast",
        http_mime="audio/mulaw; channels=0",
    )

    _assert_valid(result, "audio/ogg")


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


def test_raw_weak_sync_and_json_array_prefixes_are_handled_by_evidence():
    _assert_valid(
        _detect(b"\xff" * 16, source_mime="audio/mulaw"),
        "audio/mulaw", method="declared", sample_rate=8000, channels=1,
    )
    _assert_rejected(
        _detect(b"[1,2]  ", source_mime="audio/alaw"),
        "invalid_audio",
    )


@pytest.mark.parametrize("prefix", [b"{", b"\xff\xfb"])
def test_unconfirmed_object_and_mpeg_prefixes_do_not_override_explicit_raw(prefix):
    sample = (prefix + bytes(12))
    if len(sample) % 2:
        sample += b"\x00"
    result = _detect(sample, source_mime="audio/l16; rate=16000")

    _assert_valid(result, "audio/l16", method="declared", sample_rate=16000, channels=1)


def test_numeric_raw_parameters_compare_by_value_and_large_channel_count_is_not_arbitrarily_limited():
    result = _detect(
        b"\x00" * 600,
        source_mime="audio/l16; rate=08000; channels=300",
        http_mime="audio/l16; rate=8000; channels=0300",
    )

    _assert_valid(result, "audio/l16", method="declared", sample_rate=8000, channels=300)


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


def test_opus_tags_may_continue_across_valid_ogg_pages():
    result = _detect(_ogg_with_continued_opus_tags(), source_mime="audio/ogg")

    _assert_valid(result, "audio/ogg")


def test_opus_stream_may_end_with_an_empty_eos_page():
    _assert_valid(_detect(_ogg_with_empty_final_eos_page()), "audio/ogg")


def test_opus_tags_must_end_their_page_before_audio_begins():
    _assert_rejected(_detect(_ogg_with_tags_and_audio_on_same_page()), "corrupt_audio")


def test_opus_requires_zero_header_granule_and_allows_binary_tag_suffix():
    _assert_rejected(_detect(_opus_pages_with_head_granule(1)), "corrupt_audio")
    _assert_rejected(_detect(_ogg_with_opus_tags_granule(1)), "corrupt_audio")
    _assert_valid(_detect(_ogg_with_continued_opus_tags(suffix=b"\x00binary")), "audio/ogg")


def test_opus_channel_mapping_bounds_and_future_minor_fields_are_compatible():
    original, _ = _ogg_page(media.OGG_OPUS)
    head = bytes(original[27 + original[26]:])
    compatible_head = bytearray(head + b"\x00\x00")
    compatible_head[8] = 2  # Same major version with a forward-compatible minor version.
    _assert_valid(_detect(_opus_pages_with_head(compatible_head)), "audio/ogg")
    current_minor_with_trailing_data = bytearray(head + b"\x00\x00")
    current_minor_with_trailing_data[8] = 1
    _assert_rejected(
        _detect(_opus_pages_with_head(current_minor_with_trailing_data)),
        "corrupt_audio",
    )

    family_one_nine_channels = (
        b"OpusHead" + bytes([1, 9]) + bytes(8) + bytes([1, 9, 0]) + bytes(range(9))
    )
    _assert_rejected(_detect(_opus_pages_with_head(family_one_nine_channels)), "corrupt_audio")

    family_255_nine_channels = (
        b"OpusHead" + bytes([1, 9]) + bytes(8) + bytes([255, 9, 0]) + bytes(range(9))
    )
    _assert_valid(_detect(_opus_pages_with_head(family_255_nine_channels)), "audio/ogg")


def test_well_formed_ogg_with_unsupported_codec_is_distinct_from_corruption():
    result = _detect(
        media.OGG_UNSUPPORTED_STREAM,
        source_mime="audio/ogg",
    )

    _assert_rejected(result, "unsupported_format")


@pytest.mark.parametrize("sample", [_video_only_mp4(), _video_only_webm()])
def test_video_only_mp4_and_webm_do_not_pass_as_audio(sample):
    result = _detect(sample, source_mime="audio/mp4")

    _assert_rejected(result, "unsupported_format")


@pytest.mark.parametrize(
    "sample",
    [_audio_track_without_media_mp4(), _audio_declared_without_media_webm()],
)
def test_audio_track_without_media_payload_is_not_accepted(sample):
    result = _detect(sample)

    _assert_rejected(result, "unsupported_format")


def test_metadata_only_flac_and_bare_id3_are_not_audio():
    result = _detect(b"fLaC\x80\x00\x00\x22" + bytes(34))
    _assert_rejected(result, "corrupt_audio")
    _assert_rejected(_detect(b"ID3" + bytes(7)), "unsupported_format")


def test_complete_adts_frame_is_required_and_id3_may_precede_aac():
    _assert_rejected(_detect(b"\xff\xf1\x50\x80\x00\xff\xfc"), "unsupported_format")
    adts_frame = bytes.fromhex("fff1508001c0fc") + bytes(7)
    id3_tag = b"ID3\x04\x00\x00\x00\x00\x00\x00"
    _assert_valid(_detect(id3_tag + adts_frame), "audio/aac")
    crc_protected = bytes.fromhex("fff0508001c0fc") + bytes(7)
    _assert_valid(_detect(crc_protected), "audio/aac")
    _assert_rejected(_detect(crc_protected[:7]), "unsupported_format")


@pytest.mark.parametrize("signature", [b"\x89PNG\r\n\x1a\n", b"GIF89a", b"%PDF-"])
def test_recognizable_non_audio_signatures_are_rejected_even_when_frame_aligned(signature):
    sample = signature + bytes(24)
    result = _detect(sample, source_mime="audio/l16; rate=16000")

    _assert_rejected(result, "invalid_audio")


def test_generic_html_and_json_get_specific_invalid_audio_reason():
    _assert_rejected(_detect(b"<html>error</html>"), "invalid_audio")
    _assert_rejected(_detect(b"[1,2,3]"), "invalid_audio")
    deeply_nested = b"[" * 2000 + b"0" + b"]" * 2000
    _assert_rejected(_detect(deeply_nested, source_mime="audio/alaw"), "invalid_audio")
    huge_integer = b"{\"n\":" + b"9" * 5000 + b"}"
    _assert_rejected(_detect(huge_integer), "invalid_audio")


def test_extension_never_overrides_conclusive_content_or_accepts_unknown_bytes():
    _assert_valid(_detect(media.OGG_OPUS, extension=".wav"), "audio/ogg")
    _assert_rejected(_detect(b"not an audio container", extension=".mp3"), "unsupported_format")


def test_m4a_extension_hint_only_narrows_structurally_confirmed_generic_mp4():
    sample = media.AUDIO_SAMPLES["audio/mp4"]
    _assert_valid(_detect(sample, extension=".m4a"), "audio/m4a")
    _assert_valid(_detect(sample, source_mime="audio/mp4", extension=".m4a"), "audio/mp4")
    _assert_valid(_detect(_audio_video_mp4(), extension=".m4a"), "audio/mp4")
    _assert_valid(_detect(media.AUDIO_SAMPLES["audio/m4a"], extension=".mp4"), "audio/m4a")


def test_mp4_audio_handler_must_be_on_a_track_media_path():
    _assert_rejected(_detect(_misplaced_audio_handler_mp4()), "unsupported_format")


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

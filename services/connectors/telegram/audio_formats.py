"""Bounded, local validation and MIME selection for Telegram audio."""

from __future__ import annotations

import json
import re
import struct
from dataclasses import dataclass
from typing import Any


_GENERIC_MIMES = {None, "", "application/octet-stream", "binary/octet-stream"}
_ALIASES = {
    "audio/x-wav": "audio/wav",
    "audio/wave": "audio/wav",
    "audio/x-pn-wav": "audio/wav",
    "audio/x-m4a": "audio/m4a",
    "audio/mp4a-latm": "audio/aac",
    "audio/mpeg": "audio/mp3",
    "audio/opus": "audio/ogg",
}
_SUPPORTED = {
    "audio/aac", "audio/aiff", "audio/alaw", "audio/flac", "audio/l16",
    "audio/m4a", "audio/mp3", "audio/mp4", "audio/ogg", "audio/wav",
    "audio/webm", "audio/mulaw",
}
_L16_RATES = {8000, 11025, 16000, 22050, 24000, 32000, 44100, 48000}
MAX_AUDIO_BYTES = 20 * 1024 * 1024


@dataclass(frozen=True)
class AudioFormatResult:
    mime_type: str | None
    detection_method: str | None
    sample_rate: int | None
    channels: int | None
    error_code: str | None


def _result(mime: str | None = None, method: str | None = None,
            rate: int | None = None, channels: int | None = None,
            error: str | None = None) -> AudioFormatResult:
    return AudioFormatResult(mime, method, rate, channels, error)


def _parse_mime(value: Any) -> tuple[str | None, dict[str, str], str | None]:
    if not isinstance(value, str) or not value.strip():
        return None, {}, None
    parts = value.strip().split(";")
    base = parts[0].strip().lower()
    params: dict[str, str] = {}
    for part in parts[1:]:
        if "=" not in part:
            return base, params, "invalid_parameters"
        key, val = part.split("=", 1)
        key, val = key.strip().lower(), val.strip().strip('"')
        if not key or not val:
            return base, params, "invalid_parameters"
        if key in params and params[key] != val:
            previous = params[key]
            if (key in {"rate", "channels"} and len(previous) <= 20 and len(val) <= 20
                    and re.fullmatch(r"[0-9]+", previous) and re.fullmatch(r"[0-9]+", val)):
                if int(previous) == int(val):
                    continue
            return base, params, "conflicting_metadata"
        params[key] = val
    return _ALIASES.get(base, base), params, None


def _make_ogg_crc_table() -> tuple[int, ...]:
    values = []
    for byte in range(256):
        crc = byte << 24
        for _ in range(8):
            crc = ((crc << 1) ^ (0x04C11DB7 if crc & 0x80000000 else 0)) & 0xFFFFFFFF
        values.append(crc)
    return tuple(values)


_OGG_CRC_TABLE = _make_ogg_crc_table()


def normalize_audio_extension(value: Any) -> str | None:
    """Extract a short lowercase suffix hint from a Telegram filename or path."""
    if not isinstance(value, str) or not value or len(value) > 255:
        return None
    filename = value.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
    parts = filename.rsplit(".", 1)
    if len(parts) != 2 or not parts[1] or len(parts[1]) > 16:
        return None
    suffix = parts[1]
    if not suffix.isascii() or not suffix.isalnum():
        return None
    return "." + suffix.lower()


def _crc_ogg(page: bytes) -> int:
    crc = 0
    for byte in page:
        crc = ((crc << 8) & 0xFFFFFFFF) ^ _OGG_CRC_TABLE[((crc >> 24) & 0xFF) ^ byte]
    return crc


class _OggError(ValueError):
    pass


def _ogg_codec(data: bytes) -> str:
    """Validate bounded Ogg framing and the Opus headers without retaining audio packets."""
    offset = 0
    streams: dict[int, dict[str, Any]] = {}
    pages = 0
    while offset < len(data):
        if len(data) - offset < 27 or data[offset:offset + 4] != b"OggS":
            raise _OggError("page")
        version, flags = data[offset + 4], data[offset + 5]
        if version != 0 or flags & ~0x07:
            raise _OggError("flags")
        count = data[offset + 26]
        head_end = offset + 27 + count
        if head_end > len(data):
            raise _OggError("lacing")
        lacing = data[offset + 27:head_end]
        end = head_end + sum(lacing)
        if end > len(data):
            raise _OggError("payload")
        page = bytearray(data[offset:end])
        expected_crc = struct.unpack_from("<I", page, 22)[0]
        page[22:26] = b"\0\0\0\0"
        if _crc_ogg(page) != expected_crc:
            raise _OggError("crc")
        serial, seq = struct.unpack_from("<II", data, offset + 14)
        state = streams.get(serial)
        if state is None:
            if not flags & 0x02 or seq != 0 or flags & 0x01:
                raise _OggError("sequence")
            state = streams[serial] = {
                "seq": 0, "packet": bytearray(), "in_packet": False,
                "packet_nonempty": False, "bos": True, "eos": False,
                "packet_index": 0, "head": None, "tags": None,
                "audio": False, "tags_page": None, "bos_packets": 0,
                "bos_incomplete": False,
            }
        elif state["eos"] or state["seq"] + 1 != seq:
            raise _OggError("sequence")
        elif bool(flags & 0x01) != state["in_packet"]:
            raise _OggError("continuation")
        if flags & 0x02 and not state["bos"]:
            raise _OggError("bos")
        cursor = head_end
        completed_on_page: list[int] = []
        for segment_index, size in enumerate(lacing):
            if state["packet_index"] < 2:
                state["packet"].extend(data[cursor:cursor + size])
            state["packet_nonempty"] |= size > 0
            cursor += size
            if size < 255:
                packet_index = state["packet_index"]
                completed_on_page.append(packet_index)
                packet = bytes(state["packet"])
                if packet_index == 0:
                    state["head"] = packet
                    if flags & 0x02 and packet.startswith(b"OpusHead"):
                        granule = struct.unpack_from("<Q", data, offset + 6)[0]
                        if granule != 0:
                            raise _OggError("opus head granule")
                elif packet_index == 1:
                    if state["head"] and state["head"].startswith(b"OpusHead"):
                        state["tags"] = packet
                        state["tags_page"] = seq
                        granule = struct.unpack_from("<Q", data, offset + 6)[0]
                        if granule != 0:
                            raise _OggError("opus tags granule")
                    if (state["head"] and state["head"].startswith(b"OpusHead")
                            and segment_index != len(lacing) - 1):
                        raise _OggError("opus tags page")
                elif state["packet_nonempty"]:
                    state["audio"] = True
                    if state["head"] and state["head"].startswith(b"OpusHead") and state["tags_page"] == seq:
                        raise _OggError("opus audio page")
                state["packet"].clear()
                state["packet_nonempty"] = False
                state["in_packet"] = False
                state["packet_index"] += 1
            else:
                state["in_packet"] = True
        if flags & 0x02:
            state["bos_packets"] = len(completed_on_page)
            state["bos_incomplete"] = state["in_packet"]
        if (state["head"] and state["head"].startswith(b"OpusHead")
                and state["tags_page"] == seq and completed_on_page.count(1) != 1):
            raise _OggError("opus tags page")
        state["seq"] = seq
        state["bos"] = False
        if flags & 0x04:
            if state["in_packet"]:
                raise _OggError("eos continuation")
            state["eos"] = True
        pages += 1
        offset = end
    if not pages or any(s["in_packet"] for s in streams.values()) or not all(s["eos"] for s in streams.values()):
        raise _OggError("truncated")
    if len(streams) != 1:
        return "unsupported"
    state = next(iter(streams.values()))
    if state["head"] is None:
        raise _OggError("packets")
    first = state["head"]
    if not first.startswith(b"OpusHead"):
        return "unsupported"
    if state["bos_packets"] != 1 or state["bos_incomplete"]:
        raise _OggError("opus bos page")
    if len(first) < 19:
        raise _OggError("opus head")
    version, channels = first[8], first[9]
    minor_version = version & 0x0F
    forward_compatible_minor = minor_version > 1
    if version >> 4 != 0 or channels == 0:
        raise _OggError("opus head")
    mapping = first[18]
    if mapping == 0:
        if channels > 2 or len(first) < 19 or (not forward_compatible_minor and len(first) != 19):
            raise _OggError("opus mapping")
    else:
        if (mapping == 1 and channels > 8) or len(first) < 21 + channels or (
            not forward_compatible_minor and len(first) != 21 + channels
        ):
            raise _OggError("opus mapping")
        streams_count, coupled = first[19], first[20]
        if streams_count == 0 or coupled > streams_count or streams_count + coupled > 255:
            raise _OggError("opus mapping")
        for channel_map in first[21:21 + channels]:
            if channel_map != 255 and channel_map >= streams_count + coupled:
                raise _OggError("opus mapping")
    tags = state["tags"]
    if state["packet_index"] < 3 or tags is None or not tags.startswith(b"OpusTags"):
        raise _OggError("opus tags")
    if len(tags) < 16:
        raise _OggError("opus tags")
    vendor_length = struct.unpack_from("<I", tags, 8)[0]
    cursor = 12 + vendor_length
    if cursor + 4 > len(tags):
        raise _OggError("opus tags")
    comments = struct.unpack_from("<I", tags, cursor)[0]
    cursor += 4
    if comments > (len(tags) - cursor) // 4:
        raise _OggError("opus tags")
    for _ in range(comments):
        if cursor + 4 > len(tags):
            raise _OggError("opus tags")
        size = struct.unpack_from("<I", tags, cursor)[0]
        cursor += 4 + size
        if cursor > len(tags):
            raise _OggError("opus tags")
    # RFC 7845 permits padding and binary suffix data after the comment list.
    if not state["audio"]:
        raise _OggError("opus audio")
    return "opus"


def _mp4_audio(data: bytes, *, m4a_hint: bool = False) -> tuple[str | None, bool]:
    """Return audio MIME only for a real audio track and nonempty mdat."""
    if len(data) < 16 or data[4:8] != b"ftyp":
        return None, False
    brand = data[8:12]
    def boxes(start: int, end: int) -> list[tuple[bytes, int, int]] | None:
        pos = start
        parsed = []
        while pos < end:
            if pos + 8 > end:
                return None
            size = struct.unpack_from(">I", data, pos)[0]
            kind = data[pos + 4:pos + 8]
            header = 8
            if size == 1:
                if pos + 16 > end:
                    return None
                size = struct.unpack_from(">Q", data, pos + 8)[0]
                header = 16
            elif size == 0:
                size = end - pos
            if size < header or pos + size > end:
                return None
            body_start, body_end = pos + header, pos + size
            parsed.append((kind, body_start, body_end))
            pos = body_end
        return parsed

    top = boxes(0, len(data))
    if top is None:
        return None, True
    has_media = any(kind == b"mdat" and end > body for kind, body, end in top)
    audio = video = False
    for kind, moov_start, moov_end in top:
        if kind != b"moov":
            continue
        moov = boxes(moov_start, moov_end)
        if moov is None:
            return None, True
        for kind, trak_start, trak_end in moov:
            if kind != b"trak":
                continue
            trak = boxes(trak_start, trak_end)
            if trak is None:
                return None, True
            for child_kind, mdia_start, mdia_end in trak:
                if child_kind != b"mdia":
                    continue
                mdia = boxes(mdia_start, mdia_end)
                if mdia is None:
                    return None, True
                for mdia_kind, hdlr_start, hdlr_end in mdia:
                    if mdia_kind == b"hdlr":
                        if hdlr_end - hdlr_start < 12:
                            return None, True
                        handler = data[hdlr_start + 8:hdlr_start + 12]
                        audio |= handler == b"soun"
                        video |= handler == b"vide"
    if not audio or not has_media:
        return None, False
    is_m4a_brand = brand.lower().startswith(b"m4a")
    return ("audio/m4a" if is_m4a_brand or (m4a_hint and not video) else "audio/mp4"), False


def _ebml_vint(data: bytes, pos: int, *, keep_marker: bool) -> tuple[int, int] | None:
    if pos >= len(data) or data[pos] == 0:
        return None
    first = data[pos]
    mask = 0x80
    length = 1
    while length <= 8 and not first & mask:
        mask >>= 1
        length += 1
    if length > 8 or pos + length > len(data):
        return None
    value = first if keep_marker else first & (mask - 1)
    for byte in data[pos + 1:pos + length]:
        value = (value << 8) | byte
    if not keep_marker and value == (1 << (7 * length)) - 1:
        return -1, length
    return value, length


def _webm_audio(data: bytes) -> tuple[bool, bool]:
    """Parse EBML Segment/Tracks/TrackEntry and require a TrackType audio entry."""
    if not data.startswith(b"\x1a\x45\xdf\xa3"):
        return False, False
    if len(data) < 8:
        return False, True
    ebml_size = _ebml_vint(data, 4, keep_marker=False)
    if ebml_size is None or ebml_size[0] < 0:
        return False, True
    pos = 4 + ebml_size[1]
    end = pos + ebml_size[0]
    if end > len(data):
        return False, True

    def element(at: int, limit: int) -> tuple[int, int, int] | None:
        ident = _ebml_vint(data, at, keep_marker=True)
        if ident is None:
            return None
        size = _ebml_vint(data, at + ident[1], keep_marker=False)
        if size is None:
            return None
        payload = at + ident[1] + size[1]
        length = size[0]
        finish = limit if length < 0 else payload + length
        if finish > limit or finish < payload:
            return None
        return ident[0], payload, finish

    doc_type = None
    header_cursor = pos
    while header_cursor < end:
        header_item = element(header_cursor, end)
        if header_item is None:
            return False, True
        if header_item[0] == 0x4282:
            doc_type = data[header_item[1]:header_item[2]]
        header_cursor = header_item[2]
    if doc_type != b"webm":
        return False, False
    pos = end
    audio_tracks: set[int] = set()
    media_tracks: set[int] = set()
    segment = element(pos, len(data))
    if segment is None or segment[0] != 0x18538067:
        return False, True
    cursor = segment[1]
    while cursor < segment[2]:
        item = element(cursor, segment[2])
        if item is None:
            return False, True
        ident, payload, finish = item
        if ident == 0x1654AE6B:  # Tracks
            track_cursor = payload
            while track_cursor < finish:
                entry = element(track_cursor, finish)
                if entry is None:
                    return False, True
                if entry[0] == 0xAE:  # TrackEntry
                    child = entry[1]
                    track_type = None
                    track_number = None
                    while child < entry[2]:
                        field = element(child, entry[2])
                        if field is None:
                            return False, True
                        if field[0] == 0x83:
                            value = data[field[1]:field[2]]
                            if not value or len(value) > 8:
                                return False, True
                            track_type = int.from_bytes(value, "big")
                        elif field[0] == 0xD7:
                            value = data[field[1]:field[2]]
                            if not value or len(value) > 8:
                                return False, True
                            track_number = int.from_bytes(value, "big")
                        child = field[2]
                    if track_type == 2 and track_number:
                        audio_tracks.add(track_number)
                track_cursor = entry[2]
        elif ident == 0x1F43B675:  # Cluster
            block_cursor = payload
            while block_cursor < finish:
                block_element = element(block_cursor, finish)
                if block_element is None:
                    return False, True
                block_id, block_start, block_end = block_element
                block_payload = None
                if block_id == 0xA3:  # SimpleBlock
                    block_payload = (block_start, block_end)
                elif block_id == 0xA0:  # BlockGroup
                    group_cursor = block_start
                    while group_cursor < block_end:
                        group_element = element(group_cursor, block_end)
                        if group_element is None:
                            return False, True
                        if group_element[0] == 0xA1:
                            block_payload = (group_element[1], group_element[2])
                        group_cursor = group_element[2]
                if block_payload is not None:
                    block_start, block_end = block_payload
                    track = _ebml_vint(data, block_start, keep_marker=False)
                    if track is None or track[0] < 0:
                        return False, True
                    if block_end - (block_start + track[1]) >= 4:
                        media_tracks.add(track[0])
                block_cursor = block_end
        cursor = finish
    return bool(audio_tracks & media_tracks), False


def _container(data: bytes, *, m4a_hint: bool = False) -> tuple[str | None, str | None]:
    """Detect a supported container and return (MIME, error) from its structure."""
    if data.startswith(b"OggS"):
        try:
            codec = _ogg_codec(data)
        except _OggError:
            return None, "corrupt_audio"
        return ("audio/ogg", None) if codec == "opus" else (None, "unsupported_format")
    if data.startswith((b"RIFF", b"RF64")) and len(data) >= 12 and data[8:12] != b"WAVE":
        return None, "unsupported_format"
    if data.startswith((b"RIFF", b"RF64")) and len(data) >= 12 and data[8:12] == b"WAVE":
        if len(data) < 44:
            return None, "corrupt_audio"
        declared = struct.unpack_from("<I", data, 4)[0]
        pos, has_fmt, has_data = 12, False, False
        while pos + 8 <= len(data):
            kind, size = data[pos:pos + 4], struct.unpack_from("<I", data, pos + 4)[0]
            end = pos + 8 + size
            if end > len(data):
                return None, "corrupt_audio"
            if kind == b"fmt ":
                has_fmt = size >= 16
            if kind == b"data":
                has_data = size > 0
            pos = end + (size & 1)
        if declared + 8 > len(data) or not has_fmt or not has_data:
            return None, "corrupt_audio"
        return "audio/wav", None
    if data.startswith(b"FORM"):
        if len(data) < 12 or data[8:12] not in {b"AIFF", b"AIFC"}:
            return None, "invalid_audio"
        form_end = struct.unpack_from(">I", data, 4)[0] + 8
        if form_end > len(data) or form_end < 12:
            return None, "corrupt_audio"
        is_aifc = data[8:12] == b"AIFC"
        pos = 12
        has_comm = has_sound = False
        while pos < form_end:
            if pos + 8 > form_end:
                return None, "corrupt_audio"
            kind = data[pos:pos + 4]
            size = struct.unpack_from(">I", data, pos + 4)[0]
            payload_start, payload_end = pos + 8, pos + 8 + size
            if payload_end > form_end:
                return None, "corrupt_audio"
            if kind == b"COMM":
                minimum = 22 if is_aifc else 18
                if size < minimum:
                    return None, "corrupt_audio"
                channels, frames, sample_bits = struct.unpack_from(">HIH", data, payload_start)
                rate_bytes = data[payload_start + 8:payload_start + 18]
                if channels == 0 or frames == 0 or sample_bits == 0 or not any(rate_bytes):
                    return None, "corrupt_audio"
                has_comm = True
            elif kind == b"SSND":
                if size < 9:
                    return None, "corrupt_audio"
                sound_size = size - 8
                sound_offset = struct.unpack_from(">I", data, payload_start)[0]
                if sound_offset >= sound_size:
                    return None, "corrupt_audio"
                has_sound = True
            pos = payload_end + (size & 1)
        if pos != form_end or not has_comm or not has_sound:
            return None, "corrupt_audio"
        return "audio/aiff", None
    if data.startswith(b"fLaC"):
        pos = 4
        if pos + 4 > len(data):
            return None, "corrupt_audio"
        first_header = data[pos]
        first_size = int.from_bytes(data[pos + 1:pos + 4], "big")
        if (first_header & 0x7F) != 0 or first_size != 34 or pos + 4 + first_size > len(data):
            return None, "corrupt_audio"
        pos += 4 + first_size
        last = bool(first_header & 0x80)
        while not last:
            if pos + 4 > len(data):
                return None, "corrupt_audio"
            header = data[pos]
            last = bool(header & 0x80)
            size = int.from_bytes(data[pos + 1:pos + 4], "big")
            pos += 4 + size
            if pos > len(data):
                return None, "corrupt_audio"
        if pos + 2 > len(data) or data[pos] != 0xFF or data[pos + 1] & 0xFC != 0xF8:
            return None, "corrupt_audio"
        return "audio/flac", None
    if _looks_like_mp3(data):
        return "audio/mp3", None
    if _looks_like_adts(data):
        return "audio/aac", None
    if data.startswith(b"\x1aE\xdf\xa3"):
        audio, malformed = _webm_audio(data)
        if audio:
            return "audio/webm", None
        return None, "corrupt_audio" if malformed else "unsupported_format"
    if len(data) >= 8 and data[4:8] == b"ftyp":
        mime, malformed = _mp4_audio(data, m4a_hint=m4a_hint)
        if mime:
            return mime, None
        return None, "corrupt_audio" if malformed else "unsupported_format"
    return None, None


def _recognizable_non_audio(data: bytes) -> bool:
    if data.startswith((b"\x89PNG\r\n\x1a\n", b"GIF87a", b"GIF89a", b"%PDF-")):
        return True
    stripped = data.lstrip()
    if re.match(rb"(?is)^<(?:!doctype\s+html|html|\?xml)", stripped):
        return True
    if stripped.startswith((b"{", b"[")):
        try:
            json.loads(stripped.decode("utf-8"), parse_int=str)
            return True
        except RecursionError:
            return True
        except (UnicodeDecodeError, json.JSONDecodeError):
            return False
    return False


def _looks_like_mp3(data: bytes) -> bool:
    pos = 0
    if data.startswith(b"ID3"):
        if len(data) < 10 or any(byte & 0x80 for byte in data[6:10]):
            return False
        tag_size = (data[6] << 21) | (data[7] << 14) | (data[8] << 7) | data[9]
        pos = 10 + tag_size + (10 if data[5] & 0x10 else 0)
    bitrate_tables = {
        (3, 3): (0, 32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448),
        (3, 2): (0, 32, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384),
        (3, 1): (0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320),
        (0, 3): (0, 32, 48, 56, 64, 80, 96, 112, 128, 144, 160, 176, 192, 224, 256),
        (0, 2): (0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160),
        (0, 1): (0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160),
    }
    sample_rates = (44100, 48000, 32000)
    if pos + 4 > len(data):
        return False
    header = int.from_bytes(data[pos:pos + 4], "big")
    if header >> 21 != 0x7FF:
        return False
    version = (header >> 19) & 3
    layer = (header >> 17) & 3
    bitrate_index = (header >> 12) & 15
    rate_index = (header >> 10) & 3
    if version == 1 or layer == 0 or rate_index == 3 or bitrate_index in {0, 15}:
        return False
    version_key = 3 if version == 3 else 0
    bitrate = bitrate_tables[(version_key, layer)][bitrate_index] * 1000
    rate = sample_rates[rate_index] // (1 if version == 3 else 2 if version == 2 else 4)
    padding = (header >> 9) & 1
    frame_size = ((12 * bitrate // rate + padding) * 4 if layer == 3
                  else (144 if layer == 2 or version == 3 else 72) * bitrate // rate + padding)
    return frame_size >= 4 and pos + frame_size <= len(data)


def _looks_like_adts(data: bytes) -> bool:
    if data.startswith(b"ID3"):
        if len(data) < 10 or any(byte & 0x80 for byte in data[6:10]):
            return False
        size = (data[6] << 21) | (data[7] << 14) | (data[8] << 7) | data[9]
        data = data[10 + size + (10 if data[5] & 0x10 else 0):]
    if len(data) < 7 or data[0] != 0xFF or data[1] & 0xF6 != 0xF0:
        return False
    # Layer is reserved as zero; sampling-frequency index 15 is explicit/reserved.
    if data[1] & 0x06 or (data[2] >> 2) & 0x0F == 0x0F:
        return False
    header_size = 7 if data[1] & 1 else 9
    frame_size = ((data[3] & 0x03) << 11) | (data[4] << 3) | (data[5] >> 5)
    return frame_size > header_size and frame_size <= len(data)


def _raw_parameters(parsed: list[tuple[str | None, dict[str, str], str | None]], data: bytes) -> AudioFormatResult:
    declarations = [(mime, params) for mime, params, err in parsed if mime in {"audio/l16", "audio/alaw", "audio/mulaw"}]
    if not declarations:
        return _result(error="unsupported_format")
    kinds = {mime for mime, _ in declarations}
    if len(kinds) != 1:
        return _result(error="conflicting_metadata")
    mime = next(iter(kinds))
    params: dict[str, str] = {}
    for _kind, values in declarations:
        for key, value in values.items():
            if key in {"rate", "channels"} and key in params and params[key] != value:
                previous = params[key]
                same_number = (
                    len(previous) <= 20 and len(value) <= 20
                    and re.fullmatch(r"[0-9]+", previous)
                    and re.fullmatch(r"[0-9]+", value)
                    and int(previous) == int(value)
                )
                if not same_number:
                    return _result(error="conflicting_metadata")
            params[key] = value
    if any(key not in {"rate", "channels"} for _kind, values in declarations for key in values):
        return _result(error="invalid_parameters")
    if mime == "audio/l16" and "rate" not in params:
        return _result(error="missing_parameters")
    for value in params.values():
        if len(value) > 20 or not re.fullmatch(r"[0-9]+", value) or int(value) <= 0:
            return _result(error="invalid_parameters")
    rate = int(params.get("rate", "8000"))
    channels = int(params.get("channels", "1"))
    if mime == "audio/l16" and rate not in _L16_RATES:
        return _result(error="invalid_parameters")
    frame_bytes = channels * (2 if mime == "audio/l16" else 1)
    if not data or len(data) % frame_bytes:
        return _result(error="invalid_audio")
    return _result(mime, "declared", rate, channels)


def detect_audio_format(data: bytes, *, source_mime: str | None = None,
                        http_mime: str | None = None,
                        extension: str | None = None) -> AudioFormatResult:
    """Select and validate audio from bounded bytes and metadata, without decoding."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        return _result(error="invalid_audio")
    data = bytes(data)
    if not data:
        return _result(error="empty_input")
    if len(data) > MAX_AUDIO_BYTES:
        return _result(error="too_large")
    parsed = [_parse_mime(source_mime), _parse_mime(http_mime)]
    explicit_mimes = {mime for mime, _params, _error in parsed if mime not in _GENERIC_MIMES}
    extension_name = extension.rsplit(".", 1)[-1].strip().lower() if isinstance(extension, str) else ""
    m4a_hint = extension_name == "m4a" and not (explicit_mimes - {"audio/m4a"})
    content_mime, content_error = _container(data, m4a_hint=m4a_hint)
    if content_mime:
        return _result(content_mime, "content")
    # A recognized container with structural damage or a valid non-audio stream
    # is rejected before a headerless codec declaration can mask it.
    if content_error:
        return _result(error=content_error)
    if _recognizable_non_audio(data):
        return _result(error="invalid_audio")
    for mime, _params, error in parsed:
        if error and mime in {"audio/l16", "audio/alaw", "audio/mulaw"}:
            return _result(error=error)
    mimes = [mime for mime, _params, _error in parsed if mime not in _GENERIC_MIMES]
    audio_mimes = {mime for mime in mimes if mime and mime.startswith("audio/")}
    nonraw_audio = {mime for mime in audio_mimes if mime in _SUPPORTED and mime not in {"audio/l16", "audio/alaw", "audio/mulaw"}}
    raw_audio = {mime for mime in audio_mimes if mime in {"audio/l16", "audio/alaw", "audio/mulaw"}}
    if len(audio_mimes) > 1:
        return _result(error="conflicting_metadata")
    if nonraw_audio:
        return _result(error="invalid_audio")
    if raw_audio:
        result = _raw_parameters(parsed, data)
        if result.error_code is None and audio_mimes - raw_audio:
            return _result(error="conflicting_metadata")
        return result
    if audio_mimes:
        return _result(error="unsupported_format")
    # Extension is deliberately not evidence of a format.
    return _result(error="unsupported_format")

"""Offline tests for the narrow Telegram Bot API client."""

from __future__ import annotations

import asyncio
import socket

import httpx
import pytest

from services.connectors.telegram.client import TelegramAPIError, TelegramClient
from services.connectors.telegram.formatting import rich_markdown_safe_chunk_indices
from tests.fixtures.telegram_audio_media import (
    BOUNDARY_SAMPLE_MIME_TYPE, MAX_AUDIO_BYTES, OGG_OPUS, size_boundary_sample,
)


pytestmark = pytest.mark.offline

TOKEN = "synthetic-secret-token"
API = "https://api.telegram.org"


class _CountingChunks(httpx.AsyncByteStream):
    def __init__(self, chunks):
        self.chunks = chunks
        self.read_count = 0

    async def __aiter__(self):
        for chunk in self.chunks:
            self.read_count += 1
            yield chunk

    async def aclose(self):
        return None


class _FailingCloseChunks(_CountingChunks):
    async def aclose(self):
        raise httpx.ReadError(f"close failed: https://api.telegram.org/file/bot{TOKEN}/secret")


def _client(handler, *, timeout=30):
    transport = httpx.MockTransport(handler)
    http = httpx.AsyncClient(transport=transport)
    return TelegramClient(TOKEN, http_client=http, timeout=timeout), http


def _run_local(awaitable):
    if __import__("os").name != "nt":
        return asyncio.run(awaitable)
    old_pair = socket.socketpair
    pairs = []

    def datagram_pair(*_args, **_kwargs):
        reader = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        writer = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        reader.bind(("127.0.0.1", 0))
        writer.bind(("127.0.0.1", 0))
        writer.connect(reader.getsockname())
        reader.connect(writer.getsockname())
        pairs.append((reader, writer))
        return reader, writer

    socket.socketpair = datagram_pair
    try:
        return asyncio.run(awaitable, loop_factory=asyncio.SelectorEventLoop)
    finally:
        socket.socketpair = old_pair
        for reader, writer in pairs:
            reader.close()
            writer.close()


def test_send_edit_and_get_file_use_fixed_origin_and_single_http_attempts():
    requests = []

    def handler(request):
        requests.append(request)
        if request.url.path.endswith("sendMessage"):
            return httpx.Response(200, json={"ok": True, "result": {"message_id": 11}})
        if request.url.path.endswith("editMessageText"):
            return httpx.Response(200, json={"ok": True, "result": {"message_id": 11}})
        return httpx.Response(
            200,
            json={"ok": True, "result": {"file_id": "provider-id", "file_path": "voice/clip.ogg", "file_size": 4}},
        )

    async def run():
        client, http = _client(handler)
        try:
            sent = await client.send_message(10, "hello", message_thread_id=7)
            edited = await client.edit_message_text(10, 11, "updated")
            file = await client.get_file("provider-id")
            return sent, edited, file
        finally:
            await http.aclose()

    sent, edited, file = asyncio.run(run())
    assert sent == {"message_id": 11}
    assert edited == {"message_id": 11}
    assert file.file_id == "provider-id"
    assert file.file_path == "voice/clip.ogg"
    assert len(requests) == 3
    assert all(request.url.scheme == "https" and request.url.host == "api.telegram.org" for request in requests)
    assert all(TOKEN in request.url.path for request in requests)
    assert requests[0].content == b'{"chat_id":10,"text":"hello","message_thread_id":7}'


def test_native_reply_uses_confirmed_target_and_rejects_only_exact_missing_target():
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(200, json={"ok": True, "result": {"message_id": 12}})

    async def run():
        client, http = _client(handler)
        try:
            await client.send_message(10, "transcript", reply_to_message_id=126)
        finally:
            await http.aclose()

    _run_local(run())
    assert requests[0].content == (
        b'{"chat_id":10,"text":"transcript","reply_parameters":'
        b'{"message_id":126,"allow_sending_without_reply":false}}'
    )

    for description in (
        "Bad Request: replied message not found",
        "Bad Request: message to be replied not found",
    ):
        def missing_handler(request, description=description):
            return httpx.Response(200, json={
                "ok": False, "error_code": 400, "description": description,
            })

        async def missing():
            client, http = _client(missing_handler)
            try:
                with pytest.raises(TelegramAPIError) as caught:
                    await client.send_message(10, "transcript", reply_to_message_id=126)
                assert caught.value.category == "reply_target_missing"
            finally:
                await http.aclose()

        _run_local(missing())


def test_reply_target_missing_classifier_does_not_match_other_errors_or_non_reply_sends():
    def handler(request):
        return httpx.Response(400, json={
            "ok": False, "error_code": 400,
            "description": "Bad Request: message to be replied not found: additional detail",
        })

    async def run():
        client, http = _client(handler)
        try:
            with pytest.raises(TelegramAPIError) as caught:
                await client.send_message(10, "plain")
            assert caught.value.category == "provider_error"
            with pytest.raises(TelegramAPIError) as caught:
                await client.send_message(10, "reply", reply_to_message_id=126)
            assert caught.value.category == "provider_error"
        finally:
            await http.aclose()

    _run_local(run())


def test_missing_reply_requires_exact_http_400_error_envelope_without_retry_after():
    def missing_handler(request):
        return httpx.Response(400, json={
            "ok": False, "error_code": 400,
            "description": "Bad Request: message to be replied not found",
        })

    def rate_limited_handler(request):
        return httpx.Response(400, json={
            "ok": False, "error_code": 400,
            "description": "Bad Request: message to be replied not found",
            "parameters": {"retry_after": 4},
        })

    async def run():
        client, http = _client(missing_handler)
        try:
            with pytest.raises(TelegramAPIError) as caught:
                await client.send_message(10, "reply", reply_to_message_id=126)
            assert caught.value.category == "reply_target_missing"
        finally:
            await http.aclose()
        client, http = _client(rate_limited_handler)
        try:
            with pytest.raises(TelegramAPIError) as caught:
                await client.send_message(10, "reply", reply_to_message_id=126)
            assert caught.value.category == "rate_limited"
        finally:
            await http.aclose()

    _run_local(run())


def test_rich_send_and_edit_use_native_payload_without_parse_mode():
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(200, json={"ok": True, "result": {"message_id": 11}})

    async def run():
        client, http = _client(handler)
        try:
            body = "📁 **Root**\n- `file_name` & <value>"
            await client.send_message(
                10, body, message_thread_id=7, presentation="rich_markdown",
            )
            await client.edit_message_text(
                10, 11, body, presentation="rich_markdown",
                reply_markup={"inline_keyboard": []},
            )
        finally:
            await http.aclose()

    asyncio.run(run())
    assert [request.url.path.rsplit("/", 1)[-1] for request in requests] == [
        "sendRichMessage", "editMessageText",
    ]
    assert requests[0].content == (
        '{"chat_id":10,"rich_message":{"markdown":"📁 **Root**\\n- `file_name` & <value>"},'
        '"message_thread_id":7}'
    ).encode()
    assert requests[1].content == (
        '{"chat_id":10,"message_id":11,"rich_message":{"markdown":"📁 **Root**\\n- `file_name` & <value>"},'
        '"reply_markup":{"inline_keyboard":[]}}'
    ).encode()


@pytest.mark.parametrize("kwargs", [
    {"parse_mode": "MarkdownV2"}, {"reply_markup": {"inline_keyboard": []}},
])
def test_rich_send_rejects_unsupported_options_before_http(kwargs):
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(200, json={"ok": True, "result": {"message_id": 11}})

    async def run():
        client, http = _client(handler)
        try:
            with pytest.raises(ValueError):
                await client.send_message(10, "**bold**", presentation="rich_markdown", **kwargs)
        finally:
            await http.aclose()

    asyncio.run(run())
    assert requests == []


def test_rich_chunk_safety_keeps_lists_and_falls_back_for_split_constructs():
    tree = "* **Root & Co**\n  * **Nested_Folder**\n* **Another**"
    assert rich_markdown_safe_chunk_indices([(0, tree)]) == {0}
    assert rich_markdown_safe_chunk_indices([(
        0, "> **Quote**\n1) **Folder**\n- **_unassigned**",
    )]) == {0}
    assert rich_markdown_safe_chunk_indices([(0, "Literal <tag> text")]) == set()

    assert rich_markdown_safe_chunk_indices([
        (0, "**" + "a" * 3998), (1, "b" * 3998 + "**"),
    ]) == set()
    assert rich_markdown_safe_chunk_indices([
        (0, "[label](https://example.test/"), (1, "path)") ,
    ]) == set()
    assert rich_markdown_safe_chunk_indices([
        (0, "```python\n" + "x" * 3989),
        (1, "y" * 4000),
        (2, "z" * 3989 + "\n```"),
    ]) == set()


def test_callback_methods_validate_boolean_results_and_markup_is_sent():
    requests = []

    def handler(request):
        requests.append(request)
        if request.url.path.endswith(("sendMessage", "editMessageText")):
            return httpx.Response(200, json={"ok": True, "result": {"message_id": 11}})
        return httpx.Response(200, json={"ok": True, "result": True})

    async def run():
        client, http = _client(handler)
        try:
            markup = {"inline_keyboard": [[{"text": "Save", "callback_data": "save:token"}]]}
            await client.send_message(10, "ready", reply_markup=markup)
            await client.edit_message_text(10, 11, "saving", reply_markup={"inline_keyboard": []})
            assert await client.answer_callback_query("query-id") is True
            assert await client.send_chat_action(10, "typing") is True
        finally:
            await http.aclose()

    asyncio.run(run())
    assert len(requests) == 4
    assert b'"reply_markup":{"inline_keyboard":[[{"text":"Save","callback_data":"save:token"}]]}' in requests[0].content
    assert b'"reply_markup":{"inline_keyboard":[]}' in requests[1].content
    assert requests[2].url.path.endswith("/answerCallbackQuery")
    assert requests[3].url.path.endswith("/sendChatAction")


def test_boolean_method_rejects_non_boolean_result():
    def handler(_request):
        return httpx.Response(200, json={"ok": True, "result": {}})

    async def run():
        client, http = _client(handler)
        try:
            await client.answer_callback_query("query-id")
        finally:
            await http.aclose()

    with pytest.raises(TelegramAPIError) as caught:
        asyncio.run(run())
    assert caught.value.category == "invalid_response"


@pytest.mark.parametrize("description", [
    "Bad Request: message is not modified",
    ("Bad Request: message is not modified: specified new message content and reply "
     "markup are exactly the same as a current content and reply markup of the message"),
])
@pytest.mark.parametrize("status_code", [200, 400])
def test_message_not_modified_is_only_applied_to_known_edits(description, status_code):
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(status_code, json={
            "ok": False, "error_code": 400,
            "description": description,
        })

    async def run():
        client, http = _client(handler)
        try:
            with pytest.raises(TelegramAPIError) as edited:
                await client.edit_message_text(10, 11, "same")
            with pytest.raises(TelegramAPIError) as sent:
                await client.send_message(10, "same")
            with pytest.raises(TelegramAPIError) as answered:
                await client.answer_callback_query("query-id")
            return edited.value.category, sent.value.category, answered.value.category
        finally:
            await http.aclose()

    assert asyncio.run(run()) == ("not_modified", "provider_error", "provider_error")
    assert [request.url.path.rsplit("/", 1)[-1] for request in requests] == [
        "editMessageText", "sendMessage", "answerCallbackQuery",
    ]


def test_not_modified_lookalike_description_is_not_treated_as_applied_edit():
    def handler(_request):
        return httpx.Response(400, json={
            "ok": False, "error_code": 400,
            "description": "Bad Request: message is not modified because the target changed",
        })

    async def run():
        client, http = _client(handler)
        try:
            await client.edit_message_text(10, 11, "same")
        finally:
            await http.aclose()

    with pytest.raises(TelegramAPIError) as caught:
        asyncio.run(run())
    assert caught.value.category == "provider_error"


@pytest.mark.parametrize("result", [True, False])
def test_delete_webhook_confirms_true_result_without_dropping_pending_updates(result):
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(200, json={"ok": True, "result": result})

    async def run():
        client, http = _client(handler)
        try:
            return await client.delete_webhook()
        finally:
            await http.aclose()

    if result:
        assert asyncio.run(run()) == {"ok": True, "result": True}
    else:
        with pytest.raises(TelegramAPIError) as caught:
            asyncio.run(run())
        assert caught.value.category == "invalid_response"
    assert len(requests) == 1
    assert requests[0].url.path == f"/bot{TOKEN}/deleteWebhook"
    assert requests[0].content == b"{}"


def test_download_uses_only_validated_get_file_path_and_returns_memory_payload():
    requests = []

    def handler(request):
        requests.append(request)
        if request.url.path.startswith("/bot"):
            return httpx.Response(200, json={
                "ok": True, "result": {"file_path": "voice/clip.ogg", "file_size": 4},
            })
        return httpx.Response(200, content=OGG_OPUS, headers={"content-type": "audio/ogg; charset=binary"})

    async def run():
        client, http = _client(handler)
        try:
            result = await client.download_audio("provider-file-id")
            await client.cleanup_download(result)
            return result
        finally:
            await http.aclose()

    result = asyncio.run(run())
    assert {key: result[key] for key in ("data", "mime_type", "size")} == {
        "data": OGG_OPUS, "mime_type": "audio/ogg", "size": len(OGG_OPUS),
    }
    assert result["response_mime_type"] == "audio/ogg; charset=binary"
    assert result["extension"] == ".ogg"
    assert result["file_size"] == 4
    assert result["content_length"] == len(OGG_OPUS)
    assert len(requests) == 2
    assert requests[0].url.path.endswith("/getFile")
    assert requests[1].url.path == f"/file/bot{TOKEN}/voice/clip.ogg"
    assert TOKEN not in repr(result)
    assert "url" not in result and "temporary_url" not in result


def test_download_audio_maps_stream_close_failure_without_exposing_url():
    def handler(request):
        if request.url.path.startswith("/bot"):
            return httpx.Response(200, json={"ok": True, "result": {"file_path": "voice/clip.ogg"}})
        return httpx.Response(
            200, stream=_FailingCloseChunks([OGG_OPUS]), headers={"content-type": "audio/ogg"},
        )

    async def run():
        client, http = _client(handler)
        try:
            await client.download_audio("provider-file-id")
        finally:
            await http.aclose()

    with pytest.raises(TelegramAPIError) as caught:
        asyncio.run(run())
    assert caught.value.category == "transport"
    assert TOKEN not in str(caught.value)
    assert "https://" not in str(caught.value)


def test_streamed_429_keeps_bounded_json_retry_after_despite_content_encoding_header():
    retry_body = b'{"ok":false,"error_code":429,"parameters":{"retry_after":17}}'

    def handler(request):
        if request.url.path.startswith("/bot"):
            return httpx.Response(200, json={"ok": True, "result": {"file_path": "voice/clip.ogg"}})
        return httpx.Response(
            429, stream=_CountingChunks([retry_body]), headers={
                "content-type": "application/json", "content-encoding": "gzip",
            },
        )

    async def run():
        client, http = _client(handler)
        try:
            await client.download_audio("provider-file-id")
        finally:
            await http.aclose()

    with pytest.raises(TelegramAPIError) as caught:
        asyncio.run(run())
    assert caught.value.category == "rate_limited"
    assert caught.value.retry_after == 17


@pytest.mark.parametrize("use_async_guard", [False, True])
@pytest.mark.parametrize("stop_at", ["before_get_file", "before_download"])
def test_download_audio_checks_call_local_guard_around_get_file(use_async_guard, stop_at):
    requests = []
    checks = []

    def handler(request):
        requests.append(request)
        if request.method == "POST":
            return httpx.Response(200, json={"ok": True, "result": {"file_path": "voice/clip.ogg"}})
        return httpx.Response(200, content=OGG_OPUS, headers={"content-type": "audio/ogg"})

    async def run():
        client, http = _client(handler)
        async def async_guard_cb():
            checks.append(len(requests))
            if len(checks) == (1 if stop_at == "before_get_file" else 2):
                raise PermissionError("stale parent")
        def sync_guard():
            checks.append(len(requests))
            if len(checks) == (1 if stop_at == "before_get_file" else 2):
                raise PermissionError("stale parent")
        try:
            with pytest.raises(PermissionError, match="stale parent"):
                await client.download_audio(
                    "provider-id", assert_current=async_guard_cb if use_async_guard else sync_guard,
                )
        finally:
            await http.aclose()

    asyncio.run(run())
    assert len(requests) == (0 if stop_at == "before_get_file" else 1)
    assert checks == ([0] if stop_at == "before_get_file" else [0, 1])


def test_download_audio_rejects_declared_oversize_before_fetching_file_bytes():
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(200, json={
            "ok": True,
            "result": {"file_path": "voice/large.ogg", "file_size": MAX_AUDIO_BYTES + 1},
        })

    async def run():
        client, http = _client(handler)
        try:
            await client.download_audio("provider-file-id")
        finally:
            await http.aclose()

    with pytest.raises(TelegramAPIError):
        asyncio.run(run())
    assert [request.url.path.rsplit("/", 1)[-1] for request in requests] == ["getFile"]


def test_download_audio_accepts_exactly_twenty_mib():
    data = size_boundary_sample(MAX_AUDIO_BYTES)

    def handler(request):
        if request.url.path.startswith("/bot"):
            return httpx.Response(200, json={"ok": True, "result": {
                "file_path": "voice/max.ogg", "file_size": MAX_AUDIO_BYTES,
            }})
        return httpx.Response(200, content=data, headers={"content-type": BOUNDARY_SAMPLE_MIME_TYPE})

    async def run():
        client, http = _client(handler)
        try:
            return await client.download_audio("provider-file-id")
        finally:
            await http.aclose()

    result = asyncio.run(run())
    assert len(result["data"]) == MAX_AUDIO_BYTES
    assert result["size"] == MAX_AUDIO_BYTES


@pytest.mark.parametrize("header", ["", str(MAX_AUDIO_BYTES + 1)])
def test_download_audio_stops_at_first_byte_over_limit(header):
    requests = []
    stream = _CountingChunks([b"a" * MAX_AUDIO_BYTES, b"b", b"must-not-be-read"])

    def handler(request):
        requests.append(request)
        if request.url.path.startswith("/bot"):
            return httpx.Response(200, json={
                "ok": True, "result": {"file_path": "voice/chunked.ogg"},
            })
        headers = {"content-type": "audio/ogg"}
        if header:
            headers["content-length"] = header
        return httpx.Response(200, headers=headers, stream=stream)

    async def run():
        client, http = _client(handler)
        try:
            await client.download_audio("provider-file-id")
        finally:
            await http.aclose()

    with pytest.raises(TelegramAPIError):
        asyncio.run(run())
    assert len(requests) == 2
    assert stream.read_count == (0 if header else 2)


@pytest.mark.parametrize("path", ["../secret", "/foreign/path", "https://evil.test/file", "a%2f..%2fsecret", "a\\b"])
def test_invalid_get_file_paths_never_trigger_download(path):
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(200, json={"ok": True, "result": {"file_path": path}})

    async def run():
        client, http = _client(handler)
        try:
            await client.download_audio("provider-file-id")
        finally:
            await http.aclose()

    with pytest.raises(TelegramAPIError) as caught:
        asyncio.run(run())
    assert caught.value.category == "invalid_response"
    assert len(requests) == 1
    assert TOKEN not in str(caught.value)
    assert "api.telegram.org" not in str(caught.value)


def test_retry_after_is_exposed_safely_and_each_call_has_one_attempt():
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(
            429,
            json={
                "ok": False,
                "error_code": 429,
                "description": f"secret body contains {TOKEN}",
                "parameters": {"retry_after": 17},
            },
        )

    async def run():
        client, http = _client(handler, timeout=120)
        try:
            await client.send_message(10, "hello")
        finally:
            await http.aclose()

    with pytest.raises(TelegramAPIError) as caught:
        asyncio.run(run())
    assert caught.value.category == "rate_limited"
    assert caught.value.retry_after == 17
    assert TOKEN not in str(caught.value)
    assert "secret body" not in str(caught.value)
    assert len(requests) == 1
    configured_timeouts = requests[0].extensions["timeout"]
    assert configured_timeouts
    assert all(value is None or value <= 90 for value in configured_timeouts.values())


def test_redirect_is_not_followed_and_error_does_not_expose_location_url():
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(302, headers={"location": "https://evil.test/"})

    async def run():
        client, http = _client(handler)
        try:
            await client.get_file("provider-file-id")
        finally:
            await http.aclose()

    with pytest.raises(TelegramAPIError) as caught:
        asyncio.run(run())
    assert len(requests) == 1
    assert caught.value.category == "provider_error"
    assert "evil.test" not in str(caught.value)

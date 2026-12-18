"""Narrow asynchronous Telegram Bot API client.

Telegram file identifiers are the durable reference. Download URLs are built
only from Telegram's validated ``getFile`` response and are never returned.
"""

from __future__ import annotations

import inspect
import re
from dataclasses import dataclass
from typing import Any

import httpx

from services.connectors.telegram.audio_formats import MAX_AUDIO_BYTES, normalize_audio_extension


_API_ORIGIN = "https://api.telegram.org"
_FILE_PATH_SEGMENT = re.compile(r"^[A-Za-z0-9_.-]+$")
_DOWNLOAD_CHUNK_BYTES = 64 * 1024
_NOT_MODIFIED_DESCRIPTIONS = frozenset({
    "bad request: message is not modified",
    ("bad request: message is not modified: specified new message content and reply "
     "markup are exactly the same as a current content and reply markup of the message"),
})
_MISSING_REPLY_DESCRIPTIONS = frozenset({
    "bad request: replied message not found",
    "bad request: message to be replied not found",
})


class TelegramAPIError(Exception):
    """Safe provider failure with a stable category and optional retry delay."""

    def __init__(self, category: str, *, retry_after: int | None = None):
        self.category = category
        self.retry_after = retry_after
        super().__init__(f"Telegram request failed ({category})")


@dataclass(frozen=True)
class TelegramFile:
    file_id: str
    file_path: str
    file_size: int | None = None


class TelegramClient:
    """One-request-per-call Telegram client; retries belong to the stage governor."""

    def __init__(
        self,
        bot_token: str,
        *,
        http_client: httpx.AsyncClient | None = None,
        timeout: float = 30.0,
    ) -> None:
        if not isinstance(bot_token, str) or not bot_token or "/" in bot_token:
            raise ValueError("A valid Telegram bot token is required")
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        self._bot_token = bot_token
        self._timeout = min(float(timeout), 90.0)
        self._http = http_client or httpx.AsyncClient(follow_redirects=False)
        self._owns_http = http_client is None
        self._bot_identity: dict[str, Any] | None = None

    async def aclose(self) -> None:
        if self._owns_http:
            await self._http.aclose()

    async def send_message(
        self,
        chat_id: int | str,
        text: str,
        *,
        message_thread_id: int | None = None,
        parse_mode: str | None = None,
        reply_markup: dict[str, Any] | None = None,
        presentation: str | None = None,
        reply_to_message_id: int | None = None,
    ) -> dict[str, Any]:
        if presentation not in (None, "rich_markdown"):
            raise ValueError("presentation is invalid")
        if presentation == "rich_markdown":
            if parse_mode is not None or reply_markup is not None or reply_to_message_id is not None:
                raise ValueError("rich sends do not support parse_mode, reply_markup, or replies")
            payload: dict[str, Any] = {
                "chat_id": chat_id, "rich_message": {"markdown": text},
            }
            method = "sendRichMessage"
        else:
            payload = {"chat_id": chat_id, "text": text}
            method = "sendMessage"
        if message_thread_id is not None:
            payload["message_thread_id"] = message_thread_id
        if presentation is None and parse_mode is not None:
            payload["parse_mode"] = parse_mode
        if presentation is None and reply_markup is not None:
            payload["reply_markup"] = reply_markup
        if reply_to_message_id is not None:
            if type(reply_to_message_id) is not int or reply_to_message_id < 1:
                raise ValueError("reply_to_message_id must be a positive integer")
            payload["reply_parameters"] = {
                "message_id": reply_to_message_id,
                "allow_sending_without_reply": False,
            }
        return await self._call(method, payload)

    async def answer_callback_query(
        self, callback_query_id: str, *, text: str | None = None, show_alert: bool = False,
    ) -> bool:
        """Acknowledge a callback promptly and validate Telegram's boolean result."""
        if not isinstance(callback_query_id, str) or not callback_query_id:
            raise ValueError("callback_query_id is required")
        payload: dict[str, Any] = {"callback_query_id": callback_query_id,
                                   "show_alert": bool(show_alert)}
        if text is not None:
            payload["text"] = text[:200]
        return await self._call_boolean("answerCallbackQuery", payload)

    async def get_me(self) -> dict[str, Any]:
        """Return and cache Telegram's authenticated bot identity."""
        if self._bot_identity is None:
            identity = await self._call("getMe", {})
            if (type(identity.get("id")) is not int or identity["id"] <= 0
                    or identity.get("is_bot") is not True):
                raise TelegramAPIError("invalid_response")
            self._bot_identity = dict(identity)
        return dict(self._bot_identity)

    async def forward_message(
        self, chat_id: int | str, from_chat_id: int | str, message_id: int, *,
        message_thread_id: int | None = None,
    ) -> dict[str, Any]:
        """Forward one exact source message and return its validated carrier."""
        if type(message_id) is not int or message_id < 1:
            raise ValueError("message_id must be a positive integer")
        payload: dict[str, Any] = {
            "chat_id": chat_id, "from_chat_id": from_chat_id,
            "message_id": message_id,
        }
        if message_thread_id is not None:
            payload["message_thread_id"] = message_thread_id
        result = await self._call("forwardMessage", payload)
        if (type(result.get("message_id")) is not int or result["message_id"] < 1
                or type(result.get("date")) is not int or result["date"] <= 0
                or not isinstance(result.get("chat"), dict)
                or result["chat"].get("id") != chat_id
                or (result.get("message_thread_id") not in (None, 0)
                    and result.get("message_thread_id") != message_thread_id)
                or not isinstance(result.get("voice") or result.get("audio"), dict)):
            raise TelegramAPIError("invalid_response")
        return result

    async def send_chat_action(
        self, chat_id: int | str, action: str, *, message_thread_id: int | None = None,
    ) -> bool:
        """Send one best-effort native action; callers own bounded retry policy."""
        payload: dict[str, Any] = {"chat_id": chat_id, "action": action}
        if message_thread_id is not None:
            payload["message_thread_id"] = message_thread_id
        return await self._call_boolean("sendChatAction", payload)

    async def delete_webhook(self) -> dict[str, Any]:
        """Delete this bot's webhook while retaining Telegram's pending updates."""
        url = f"{_API_ORIGIN}/bot{self._bot_token}/deleteWebhook"
        response = await self._request("POST", url, json={})
        if response.status_code >= 300:
            raise self._http_error(response)
        try:
            envelope = response.json()
        except (ValueError, UnicodeDecodeError):
            raise TelegramAPIError("invalid_response") from None
        if not isinstance(envelope, dict) or envelope.get("ok") is not True:
            raise TelegramAPIError("provider_error")
        if envelope.get("result") is not True:
            raise TelegramAPIError("invalid_response")
        return {"ok": True, "result": True}

    async def edit_message_text(
        self,
        chat_id: int | str,
        message_id: int,
        text: str,
        *,
        parse_mode: str | None = None,
        reply_markup: dict[str, Any] | None = None,
        presentation: str | None = None,
    ) -> dict[str, Any]:
        if presentation not in (None, "rich_markdown"):
            raise ValueError("presentation is invalid")
        payload: dict[str, Any] = {"chat_id": chat_id, "message_id": message_id}
        if presentation == "rich_markdown":
            if parse_mode is not None:
                raise ValueError("rich edits do not support parse_mode")
            payload["rich_message"] = {"markdown": text}
        else:
            payload["text"] = text
        if presentation is None and parse_mode is not None:
            payload["parse_mode"] = parse_mode
        if reply_markup is not None:
            payload["reply_markup"] = reply_markup
        return await self._call(
            "editMessageText",
            payload,
        )

    async def _call_boolean(self, method: str, payload: dict[str, Any]) -> bool:
        """Call a Bot API method whose result envelope must contain a bool."""
        url = f"{_API_ORIGIN}/bot{self._bot_token}/{method}"
        response = await self._request("POST", url, json=payload)
        if response.status_code >= 300:
            raise self._http_error(response)
        try:
            envelope = response.json()
        except (ValueError, UnicodeDecodeError):
            raise TelegramAPIError("invalid_response") from None
        if not isinstance(envelope, dict):
            raise TelegramAPIError("invalid_response")
        if envelope.get("ok") is not True:
            code = envelope.get("error_code")
            retry_after = self._retry_after(envelope)
            category = ("rate_limited" if code == 429 or retry_after is not None else
                        "authorization" if code in (401, 403) else
                        "not_found" if code == 404 else "provider_error")
            raise TelegramAPIError(category, retry_after=retry_after)
        if type(envelope.get("result")) is not bool:
            raise TelegramAPIError("invalid_response")
        return envelope["result"]

    async def get_file(self, file_id: str) -> TelegramFile:
        if not isinstance(file_id, str) or not file_id:
            raise ValueError("file_id is required")
        result = await self._call("getFile", {"file_id": file_id})
        file_path = result.get("file_path")
        if not isinstance(file_path, str) or not self._valid_file_path(file_path):
            raise TelegramAPIError("invalid_response")
        result_file_id = result.get("file_id", file_id)
        if not isinstance(result_file_id, str) or not result_file_id:
            raise TelegramAPIError("invalid_response")
        size = result.get("file_size")
        if size is not None and (isinstance(size, bool) or not isinstance(size, int) or size < 0):
            raise TelegramAPIError("invalid_response")
        return TelegramFile(file_id=result_file_id, file_path=file_path, file_size=size)

    async def download_audio(
        self, file_id: str, *, assert_current: Any = None,
    ) -> dict[str, Any]:
        """Download one audio payload, checking an optional per-call parent fence.

        The callback is never retained on this client, which may be shared by
        concurrent Telegram updates.
        """
        await self._check_current(assert_current)
        file = await self.get_file(file_id)
        if file.file_size is not None and file.file_size > MAX_AUDIO_BYTES:
            raise TelegramAPIError("size")
        await self._check_current(assert_current)
        url = f"{_API_ORIGIN}/file/bot{self._bot_token}/{file.file_path}"
        headers = {"Accept-Encoding": "identity"}
        data = bytearray()
        response_mime_type = None
        content_length = None
        try:
            async with self._http.stream(
                "GET", url, timeout=self._timeout, follow_redirects=False, headers=headers,
            ) as response:
                if not self._is_api_origin(response.url) or response.history:
                    raise TelegramAPIError("invalid_response")
                if response.status_code >= 300:
                    if response.is_stream_consumed:
                        error_body = response.content[:_DOWNLOAD_CHUNK_BYTES]
                    else:
                        bounded_error = bytearray()
                        async for chunk in response.aiter_raw(chunk_size=_DOWNLOAD_CHUNK_BYTES):
                            bounded_error.extend(
                                chunk[:max(0, _DOWNLOAD_CHUNK_BYTES - len(bounded_error))]
                            )
                            if len(bounded_error) >= _DOWNLOAD_CHUNK_BYTES:
                                break
                        error_body = bytes(bounded_error)
                    # The request asks for identity encoding. Rebuild from the
                    # bounded bytes without provider headers that could trigger
                    # transparent decompression of an untrusted error body.
                    safe_response = httpx.Response(
                        response.status_code,
                        headers={"content-type": "application/json"},
                        content=error_body,
                    )
                    raise self._http_error(safe_response)
                content_encoding = response.headers.get("content-encoding", "identity").strip().lower()
                if content_encoding not in ("", "identity"):
                    raise TelegramAPIError("invalid_response")
                raw_content_length = response.headers.get("content-length")
                if raw_content_length is not None:
                    if not raw_content_length.isdecimal() or len(raw_content_length) > 20:
                        raise TelegramAPIError("invalid_response")
                    content_length = int(raw_content_length)
                    if content_length > MAX_AUDIO_BYTES:
                        raise TelegramAPIError("size")
                if response.is_stream_consumed:
                    # MockTransport responses may arrive pre-buffered by their producer.
                    buffered = response.content
                    if len(buffered) > MAX_AUDIO_BYTES:
                        raise TelegramAPIError("size")
                    data.extend(buffered)
                else:
                    async for chunk in response.aiter_raw():
                        if len(data) + len(chunk) > MAX_AUDIO_BYTES:
                            raise TelegramAPIError("size")
                        data.extend(chunk)
                raw_mime = response.headers.get("content-type")
                response_mime_type = raw_mime.strip() if isinstance(raw_mime, str) else None
        except TelegramAPIError:
            raise
        except httpx.TimeoutException:
            raise TelegramAPIError("timeout") from None
        except httpx.HTTPError:
            raise TelegramAPIError("transport") from None
        except Exception:
            # Never expose a transport exception that may contain the bot token URL.
            raise TelegramAPIError("transport") from None
        mime_type = (response_mime_type.split(";", 1)[0].strip()
                     if response_mime_type else "application/octet-stream")
        return {
            "data": bytes(data), "mime_type": mime_type, "size": len(data),
            "response_mime_type": response_mime_type,
            "extension": normalize_audio_extension(file.file_path),
            "file_size": file.file_size,
            "content_length": content_length,
        }

    @staticmethod
    async def _check_current(assert_current: Any) -> None:
        if not callable(assert_current):
            return
        result = assert_current()
        if inspect.isawaitable(result):
            await result

    async def cleanup_download(self, item: Any) -> None:
        """Audio downloads are memory-only, so cleanup has no external work."""
        return None

    async def _call(self, method: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{_API_ORIGIN}/bot{self._bot_token}/{method}"
        response = await self._request("POST", url, json=payload)
        if response.status_code >= 300:
            if self._is_not_modified_response(method, response):
                raise TelegramAPIError("not_modified")
            if self._is_missing_reply_response(method, payload, response):
                raise TelegramAPIError("reply_target_missing")
            raise self._http_error(response)
        try:
            envelope = response.json()
        except (ValueError, UnicodeDecodeError):
            raise TelegramAPIError("invalid_response") from None
        if not isinstance(envelope, dict):
            raise TelegramAPIError("invalid_response")
        if envelope.get("ok") is not True:
            description = envelope.get("description")
            if (method == "sendMessage" and "reply_parameters" in payload
                    and envelope.get("ok") is False and envelope.get("error_code") == 400
                    and self._retry_after(envelope) is None
                    and self._is_missing_reply_description(description)):
                raise TelegramAPIError("reply_target_missing")
            if (method == "editMessageText" and envelope.get("error_code") == 400
                    and self._is_not_modified_description(description)):
                raise TelegramAPIError("not_modified")
            code = envelope.get("error_code")
            retry_after = self._retry_after(envelope)
            if code == 429 or retry_after is not None:
                category = "rate_limited"
            elif code in (401, 403):
                category = "authorization"
            elif code == 404:
                category = "not_found"
            else:
                category = "provider_error"
            raise TelegramAPIError(category, retry_after=retry_after)
        result = envelope.get("result")
        if not isinstance(result, dict):
            raise TelegramAPIError("invalid_response")
        return result

    @staticmethod
    def _is_not_modified_response(method: str, response: httpx.Response) -> bool:
        """Recognize only Telegram's exact edit no-op response on HTTP 400."""
        if method != "editMessageText" or response.status_code != 400:
            return False
        try:
            envelope = response.json()
        except (ValueError, UnicodeDecodeError):
            return False
        return (
            isinstance(envelope, dict)
            and envelope.get("error_code") == 400
            and TelegramClient._is_not_modified_description(envelope.get("description"))
        )

    @staticmethod
    def _is_not_modified_description(description: Any) -> bool:
        """Match exact known Telegram no-op descriptions without loose substrings."""
        return (isinstance(description, str)
                and description.casefold().strip() in _NOT_MODIFIED_DESCRIPTIONS)

    @staticmethod
    def _is_missing_reply_description(description: Any) -> bool:
        """Match only Telegram's exact definitive missing-reply descriptions."""
        return (isinstance(description, str)
                and description.casefold().strip() in _MISSING_REPLY_DESCRIPTIONS)

    @classmethod
    def _is_missing_reply_response(
        cls, method: str, payload: dict[str, Any], response: httpx.Response,
    ) -> bool:
        if (method != "sendMessage" or "reply_parameters" not in payload
                or response.status_code != 400):
            return False
        try:
            envelope = response.json()
        except (ValueError, UnicodeDecodeError):
            return False
        return (isinstance(envelope, dict) and envelope.get("ok") is False
                and envelope.get("error_code") == 400
                and cls._retry_after(envelope) is None
                and cls._is_missing_reply_description(envelope.get("description")))

    async def _request(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        """Perform one bounded request without retries or redirect following."""
        try:
            response = await self._http.request(
                method,
                url,
                timeout=self._timeout,
                follow_redirects=False,
                **kwargs,
            )
        except httpx.TimeoutException:
            raise TelegramAPIError("timeout") from None
        except httpx.HTTPError:
            raise TelegramAPIError("transport") from None
        except Exception:
            # Custom transports and provider adapters can include request URLs,
            # response bodies, or credentials in their exception text.
            raise TelegramAPIError("transport") from None
        if not self._is_api_origin(response.url) or response.history:
            raise TelegramAPIError("invalid_response")
        return response

    def _http_error(self, response: httpx.Response) -> TelegramAPIError:
        retry_after = self._retry_after_response(response)
        if response.status_code == 429 or retry_after is not None:
            category = "rate_limited"
        elif response.status_code in (401, 403):
            category = "authorization"
        elif response.status_code == 404:
            category = "not_found"
        elif response.status_code >= 500:
            category = "unavailable"
        else:
            category = "provider_error"
        return TelegramAPIError(category, retry_after=retry_after)

    @staticmethod
    def _retry_after(envelope: dict[str, Any]) -> int | None:
        parameters = envelope.get("parameters")
        value = parameters.get("retry_after") if isinstance(parameters, dict) else None
        return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None

    @classmethod
    def _retry_after_response(cls, response: httpx.Response) -> int | None:
        try:
            envelope = response.json()
        except (ValueError, UnicodeDecodeError):
            return None
        return cls._retry_after(envelope) if isinstance(envelope, dict) else None

    @staticmethod
    def _is_api_origin(url: httpx.URL) -> bool:
        return url.scheme == "https" and url.host == "api.telegram.org" and url.port in (None, 443)

    @classmethod
    def _valid_file_path(cls, path: str) -> bool:
        if not path or path.startswith("/") or "\\" in path or "%" in path or "?" in path or "#" in path:
            return False
        segments = path.split("/")
        return all(
            segment not in ("", ".", "..") and _FILE_PATH_SEGMENT.fullmatch(segment)
            for segment in segments
        )

"""Fast durable intake for forwarded Telegram messages."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any, Mapping

from services.connectors.telegram.commands import parse_command
from services.connectors.telegram.audio_formats import normalize_audio_extension
from services.connectors.telegram.contexts import (
    message_topic_name,
    normalize_thread_id,
    topic_service_event,
)
from services.connectors.telegram.repository import TelegramRepository


def _integer(value: Any) -> int | None:
    return value if type(value) is int else None


def _transport_timestamp(message: Mapping[str, Any]) -> int | None:
    """Read Telegram's whole-second transport time without changing source dates."""
    timestamp = _integer(message.get("date"))
    if timestamp is None or timestamp <= 0:
        return None
    try:
        datetime.fromtimestamp(timestamp, tz=timezone.utc)
    except (OverflowError, OSError, ValueError):
        return None
    return timestamp


_SAVE_CALLBACK = re.compile(r"^s:([A-Za-z0-9_-]{1,48})$")
_PREVIEW_RETRY_CALLBACK = re.compile(r"^rp:([A-Za-z0-9_-]{1,48})$")
_AUDIO_RECOVERY_CALLBACK = re.compile(r"^ar:([A-Za-z0-9_-]{1,64})$")


def _telegram_date(value: Any) -> datetime | None:
    stamp = _integer(value)
    if stamp is None:
        return None
    try:
        return datetime.fromtimestamp(stamp, tz=timezone.utc)
    except (OverflowError, OSError, ValueError):
        return None


def normalize_forward(message: Mapping[str, Any]) -> dict[str, Any]:
    """Map Telegram's forwarded message shape to repository source fields."""
    origin = message.get("forward_origin")
    origin = origin if isinstance(origin, Mapping) else {}
    origin_type = origin.get("type")
    source_chat_id = source_message_id = source_user_id = None
    display_speaker = None
    reliable_author_key = None

    if origin_type == "user":
        sender = origin.get("sender_user")
        sender = sender if isinstance(sender, Mapping) else {}
        source_user_id = _integer(sender.get("id"))
        name = " ".join(str(sender.get(key)).strip() for key in ("first_name", "last_name")
                        if sender.get(key))
        display_speaker = name or (str(sender.get("username")) if sender.get("username") else None)
        if source_user_id is not None:
            reliable_author_key = f"telegram-user:{source_user_id}"
    elif origin_type == "chat":
        sender = origin.get("sender_chat")
        sender = sender if isinstance(sender, Mapping) else {}
        source_chat_id = _integer(sender.get("id"))
        display_speaker = sender.get("title") if isinstance(sender.get("title"), str) else None
        if source_chat_id is not None:
            reliable_author_key = f"telegram-chat:{source_chat_id}"
        source_message_id = _integer(origin.get("message_id"))
    elif origin_type == "channel":
        channel = origin.get("chat")
        channel = channel if isinstance(channel, Mapping) else {}
        channel_id = _integer(channel.get("id"))
        source_chat_id = channel_id
        display_speaker = channel.get("title") if isinstance(channel.get("title"), str) else None
        if channel_id is not None:
            reliable_author_key = f"telegram-chat:{channel_id}"
        source_message_id = _integer(origin.get("message_id"))
    elif origin_type == "hidden_user":
        display_speaker = origin.get("sender_user_name") if isinstance(origin.get("sender_user_name"), str) else None
    elif origin_type == "sender_user_name":
        display_speaker = origin.get("sender_user_name") if isinstance(origin.get("sender_user_name"), str) else None

    audio = message.get("voice") or message.get("audio")
    audio = audio if isinstance(audio, Mapping) else {}
    normalized: dict[str, Any] = {
        "message_id": _integer(message.get("message_id")),
        "original_date": _telegram_date(origin.get("date")) or _telegram_date(message.get("date")),
        "source_chat_id": source_chat_id,
        "source_message_id": source_message_id,
        "source_user_id": source_user_id,
        "reliable_author_key": reliable_author_key,
        "display_speaker": display_speaker,
        "text": message.get("text") if isinstance(message.get("text"), str) else None,
        "caption": message.get("caption") if isinstance(message.get("caption"), str) else None,
        "audio_file_id": audio.get("file_id") if isinstance(audio.get("file_id"), str) else None,
        "audio_file_unique_id": audio.get("file_unique_id") if isinstance(audio.get("file_unique_id"), str) else None,
        "audio_mime_type": audio.get("mime_type") if isinstance(audio.get("mime_type"), str) else None,
        "audio_file_extension": normalize_audio_extension(audio.get("file_name")),
        "audio_file_size": _integer(audio.get("file_size")),
        "transcription_state": "pending" if audio else "not_required",
    }
    return normalized


class TelegramIntake:
    """Validate and durably accept an update, then publish its outbox row."""

    def __init__(
        self,
        repository: TelegramRepository,
        publisher: Any,
        classifier: Any = None,
        semantic_router: Any = None,
        allowed_user_ids: set[int] | frozenset[int] | None = None,
        *,
        clock: Any = None,
    ) -> None:
        self.repository = repository
        self.publisher = publisher
        self.classifier = classifier
        self.semantic_router = semantic_router
        self.allowed_user_ids = frozenset(allowed_user_ids) if allowed_user_ids is not None else None
        self.clock = clock or (lambda: datetime.now(timezone.utc))

    def handle_update(self, update: Mapping[str, Any]) -> Any:
        context = self._validated_update_context(update)
        if context is None:
            return None
        message, update_id, chat_id, user_id, thread_id = context

        recovery_handled, recovery_result = self._route_audio_recovery_reply(
            message, update_id=update_id, chat_id=chat_id,
            user_id=user_id, thread_id=thread_id,
        )
        if recovery_handled:
            self._publish_if_accepted(recovery_result)
            return recovery_result

        handled, result = self._route_topic_event(
            message, update_id=update_id, chat_id=chat_id, thread_id=thread_id
        )
        if handled:
            return result

        if "forward_origin" in message and not isinstance(message.get("forward_origin"), Mapping):
            return None
        if "forward_origin" not in message:
            return self._handle_command(
                message,
                update_id=update_id,
                chat_id=chat_id,
                user_id=user_id,
                thread_id=thread_id,
            )
        return self._handle_forward(
            message, update_id=update_id, chat_id=chat_id, user_id=user_id,
            thread_id=thread_id
        )

    def _route_audio_recovery_reply(
        self, message: Mapping[str, Any], *, update_id: int, chat_id: int,
        user_id: int, thread_id: int | None,
    ) -> tuple[bool, Any]:
        """Consume replies to known recovery prompts before normal intake routing."""
        reply = message.get("reply_to_message")
        if not isinstance(reply, Mapping):
            return False, None
        prompt_id = _integer(reply.get("message_id"))
        if prompt_id is None or prompt_id <= 0:
            return False, None
        audio = message.get("voice") or message.get("audio")
        if not isinstance(audio, Mapping):
            return False, None
        reply_chat = reply.get("chat")
        reference_valid = not (
            reply_chat is not None
            and (not isinstance(reply_chat, Mapping)
                 or _integer(reply_chat.get("id")) != chat_id
                 or (reply_chat.get("type") is not None
                     and reply_chat.get("type") != "private"))
        )
        reply_thread = reply.get("message_thread_id")
        if reply_thread is not None:
            if (type(reply_thread) is not int or reply_thread < 0
                    or normalize_thread_id(reply_thread) != thread_id):
                reference_valid = False

        normalized = normalize_forward(message) if reference_valid else None
        result = self.repository.accept_audio_recovery_reply(
            update_id, chat_id=chat_id, user_id=user_id, thread_id=thread_id,
            reply_to_message_id=prompt_id, message=normalized,
            transport_timestamp=_transport_timestamp(message), now=self.clock(),
        )
        return bool(result.get("matched")), result

    def handle_callback(self, update: Mapping[str, Any]) -> Any:
        """Preserve the established Save callback entry point."""
        return self._handle_callback(update, bot_identity=None)

    def handle_audio_recovery_callback(
        self, update: Mapping[str, Any], *, bot_identity: Mapping[str, Any] | None = None,
    ) -> Any:
        """Validate and reserve one addressed audio recovery callback."""
        return self._handle_callback(update, bot_identity=bot_identity, recovery_only=True)

    def _handle_callback(
        self, update: Mapping[str, Any], *, bot_identity: Mapping[str, Any] | None,
        recovery_only: bool = False,
    ) -> Any:
        """Validate a private-chat Save callback and reserve it as a typed action."""
        if not isinstance(update, Mapping):
            return None
        callback = update.get("callback_query")
        if not isinstance(callback, Mapping):
            return None
        update_id = _integer(update.get("update_id"))
        actor = callback.get("from")
        message = callback.get("message")
        callback_id = callback.get("id")
        if (update_id is None or not isinstance(callback_id, str) or not callback_id
                or len(callback_id) > 256
                or not isinstance(actor, Mapping) or not isinstance(message, Mapping)):
            return None
        user_id = _integer(actor.get("id"))
        chat = message.get("chat")
        chat_id = _integer(chat.get("id")) if isinstance(chat, Mapping) else None
        if (user_id is None or chat_id is None or not isinstance(chat, Mapping)
                or user_id <= 0 or chat_id <= 0
                or chat.get("type") != "private"
                or (self.allowed_user_ids is not None and user_id not in self.allowed_user_ids)):
            return None
        data = callback.get("data")
        recovery_match = (_AUDIO_RECOVERY_CALLBACK.fullmatch(data)
                          if isinstance(data, str) and len(data.encode("utf-8")) <= 64 else None)
        if recovery_match is not None:
            message_id = _integer(message.get("message_id"))
            message_date = _integer(message.get("date"))
            raw_thread = message.get("message_thread_id")
            if (message_id is None or message_id <= 0 or message_date is None or message_date <= 0
                    or (raw_thread is not None and type(raw_thread) is not int)
                    or (type(raw_thread) is int and raw_thread < 0)):
                return None
            thread_id = normalize_thread_id(raw_thread)
            if raw_thread not in (None, 0) and thread_id is None:
                return None
            proof_message = {
                "inline_keyboard": (message.get("reply_markup", {}).get("inline_keyboard")
                                    if isinstance(message.get("reply_markup"), Mapping) else None),
                "_from_id": (_integer(message.get("from", {}).get("id"))
                             if isinstance(message.get("from"), Mapping) else None),
                "_from_is_bot": (message.get("from", {}).get("is_bot")
                                 if isinstance(message.get("from"), Mapping) else None),
                "_message_id": message_id,
            }
            bot_id = _integer(bot_identity.get("id")) if isinstance(bot_identity, Mapping) else None
            return self.repository.accept_audio_recovery_callback(
                update_id, callback_id=callback_id,
                control_token=recovery_match.group(1), user_id=user_id,
                chat_id=chat_id, thread_id=thread_id, message_id=message_id,
                bot_id=bot_id, markup=proof_message, now=self.clock(),
            )
        if recovery_only:
            return None
        preview_retry_match = (
            _PREVIEW_RETRY_CALLBACK.fullmatch(data)
            if isinstance(data, str) and len(data.encode("utf-8")) <= 64 else None
        )
        if preview_retry_match is not None:
            message_id = _integer(message.get("message_id"))
            message_date = _integer(message.get("date"))
            raw_thread = message.get("message_thread_id")
            if (message_id is None or message_id <= 0 or message_date is None or message_date <= 0
                    or (raw_thread is not None and type(raw_thread) is not int)
                    or (type(raw_thread) is int and raw_thread < 0)):
                return None
            thread_id = normalize_thread_id(raw_thread)
            if raw_thread not in (None, 0) and thread_id is None:
                return None
            return self.repository.accept_receipt_preview_retry_callback(
                update_id, chat_id=chat_id, user_id=user_id, thread_id=thread_id,
                message_id=message_id, control_token=preview_retry_match.group(1),
                now=self.clock(),
            )
        match = (_SAVE_CALLBACK.fullmatch(data)
                 if isinstance(data, str) and len(data.encode("utf-8")) <= 64 else None)
        if match is None:
            return None
        message_id = _integer(message.get("message_id"))
        message_date = _integer(message.get("date"))
        raw_thread = message.get("message_thread_id")
        if raw_thread is not None and type(raw_thread) is not int:
            return None
        if type(raw_thread) is int and raw_thread < 0:
            return None
        thread_id = normalize_thread_id(raw_thread)
        if (message_id is None or message_id <= 0 or message_date is None or message_date <= 0
                or (raw_thread not in (None, 0) and thread_id is None)):
            return None
        return self.repository.accept_receipt_save_callback(
            update_id, chat_id=chat_id, user_id=user_id, thread_id=thread_id,
            message_id=message_id, control_token=match.group(1), now=self.clock(),
        )

    def publish_result(self, result: Any) -> None:
        """Publish accepted durable work after the callback spinner was acknowledged."""
        self._publish_if_accepted(result)

    def _validated_update_context(
        self, update: Mapping[str, Any]
    ) -> tuple[Mapping[str, Any], int, int, int, int | None] | None:
        if not isinstance(update, Mapping):
            return None
        message = update.get("message")
        if not isinstance(message, Mapping):
            return None
        chat = message.get("chat")
        sender = message.get("from")
        if not isinstance(chat, Mapping) or not isinstance(sender, Mapping):
            return None
        chat_id = _integer(chat.get("id"))
        user_id = _integer(sender.get("id"))
        update_id = _integer(update.get("update_id"))
        if (chat.get("type") != "private" or chat_id is None or user_id is None
                or (self.allowed_user_ids is not None and user_id not in self.allowed_user_ids)):
            return None
        if update_id is None:
            return None

        raw_thread_id = message.get("message_thread_id")
        thread_id = normalize_thread_id(raw_thread_id)
        # Missing and explicit null both describe a chat's default context.
        # Any other unusable supplied value must not fall through to it.
        if raw_thread_id is not None and thread_id is None:
            return None

        return message, update_id, chat_id, user_id, thread_id

    def _route_topic_event(
        self,
        message: Mapping[str, Any],
        *,
        update_id: int,
        chat_id: int,
        thread_id: int | None,
    ) -> tuple[bool, Any]:
        topic_event = topic_service_event(message)
        if topic_event is not None:
            if thread_id is None:
                return True, None
            event_kind, topic_name = topic_event
            return True, self.repository.record_topic_event(
                update_id,
                chat_id=chat_id,
                thread_id=thread_id,
                event_kind=event_kind,
                topic_name=topic_name,
                now=self.clock(),
            )
        return False, None

    def _handle_command(
        self,
        message: Mapping[str, Any],
        *,
        update_id: int,
        chat_id: int,
        user_id: int,
        thread_id: int | None,
    ) -> Any:
        text = message.get("text")
        if not isinstance(text, str) or not text.strip():
            return None
        reply_to_message_id = None
        if "reply_to_message" in message:
            reply = message.get("reply_to_message")
            if not isinstance(reply, Mapping):
                return None
            reply_to_message_id = _integer(reply.get("message_id"))
            if reply_to_message_id is None or reply_to_message_id <= 0:
                return None
            reply_chat = reply.get("chat")
            if reply_chat is not None:
                if (not isinstance(reply_chat, Mapping)
                        or _integer(reply_chat.get("id")) != chat_id
                        or (reply_chat.get("type") is not None
                            and reply_chat.get("type") != "private")):
                    return None
            reply_thread = reply.get("message_thread_id")
            if reply_thread is not None:
                if (type(reply_thread) is not int or reply_thread <= 0
                        or reply_thread != thread_id):
                    return None
        accepted = self.repository.accept_command(
            update_id,
            chat_id=chat_id,
            user_id=user_id,
            thread_id=thread_id,
            topic_name=message_topic_name(message),
            command=parse_command(text),
            message_id=_integer(message.get("message_id")),
            transport_timestamp=_transport_timestamp(message),
            reply_to_message_id=reply_to_message_id,
            now=self.clock(),
        )
        self._publish_if_accepted(accepted)
        return accepted

    def _handle_forward(
        self,
        message: Mapping[str, Any],
        *,
        update_id: int,
        chat_id: int,
        user_id: int,
        thread_id: int | None,
    ) -> Any:
        normalized = normalize_forward(message)
        if normalized["message_id"] is None:
            return None
        if not _has_forward_content(normalized):
            accepted = self.repository.record_unsupported_forward(
                update_id,
                chat_id=chat_id,
                user_id=user_id,
                thread_id=thread_id,
                topic_name=message_topic_name(message),
                message_id=normalized["message_id"],
                media_group_id=(message.get("media_group_id")
                                if isinstance(message.get("media_group_id"), str) else None),
                transport_timestamp=_transport_timestamp(message),
                now=self.clock(),
            )
            self._publish_if_accepted(accepted)
            return accepted
        accepted = self.repository.accept_forward(
            update_id,
            chat_id=chat_id,
            thread_id=thread_id,
            topic_name=message_topic_name(message),
            message=normalized,
            user_id=user_id,
            media_group_id=(message.get("media_group_id")
                            if isinstance(message.get("media_group_id"), str) else None),
            transport_timestamp=_transport_timestamp(message),
            now=self.clock(),
        )
        self._publish_if_accepted(accepted)
        return accepted

    def _publish_if_accepted(self, result: Any) -> None:
        outbox_id = result.outbox_id if hasattr(result, "outbox_id") else result.get("outbox_id")
        is_accepted = result.accepted if hasattr(result, "accepted") else result.get("accepted")
        publish_rejection = (result.publish_rejection if hasattr(result, "publish_rejection")
                             else result.get("publish_rejection", False))
        should_publish = bool(is_accepted or publish_rejection)
        if should_publish and outbox_id:
            self.publisher.publish(outbox_id)
        additional = (result.additional_outbox_ids if hasattr(result, "additional_outbox_ids")
                      else result.get("additional_outbox_ids", ()))
        if should_publish:
            for extra_id in additional:
                self.publisher.publish(extra_id)


__all__ = ["TelegramIntake", "normalize_forward"]


def _has_forward_content(message: Mapping[str, Any]) -> bool:
    """Accept text-bearing forwards or audio; unsupported media gets a notice."""
    return any(isinstance(message.get(field), str) and message[field].strip()
               for field in ("text", "caption")) or bool(message.get("audio_file_id"))

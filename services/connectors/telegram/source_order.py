"""Versioned Telegram source-order metadata."""

from __future__ import annotations

from typing import Any


TELEGRAM_RECEIVED_MESSAGE_ID_V1 = "telegram_received_message_id_v1"


def original_order_key(message_id: Any) -> int:
    """Validate and return the original Telegram message ID for v1 ordering."""
    if type(message_id) is not int or message_id <= 0:
        raise ValueError("original message ID must be a positive integer")
    return message_id


__all__ = ["TELEGRAM_RECEIVED_MESSAGE_ID_V1", "original_order_key"]

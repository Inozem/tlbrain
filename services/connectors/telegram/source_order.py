"""Versioned Telegram source-order metadata."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


TELEGRAM_RECEIVED_MESSAGE_ID_V1 = "telegram_received_message_id_v1"


def original_order_key(message_id: Any) -> int:
    """Validate and return the original Telegram message ID for v1 ordering."""
    if type(message_id) is not int or message_id <= 0:
        raise ValueError("original message ID must be a positive integer")
    return message_id


def order_message_ids(
    message_ids: Sequence[int], *, order_version: str | None = None,
) -> list[int]:
    """Return source IDs in the draft's order version without mutating storage."""
    rows = list(message_ids)
    if order_version == TELEGRAM_RECEIVED_MESSAGE_ID_V1:
        ordered = [original_order_key(value) for value in rows]
        if len(set(ordered)) != len(ordered):
            raise ValueError("original message IDs must be unique")
        return sorted(ordered)
    return rows


def order_messages(
    messages: Sequence[Any],
    *,
    order_version: str | None = None,
    frozen_message_ids: Sequence[int] | None = None,
) -> list[Any]:
    """Apply the draft's canonical order, preserving a frozen manifest verbatim."""
    rows = list(messages)
    if frozen_message_ids is not None:
        frozen_ids = [original_order_key(message_id) for message_id in frozen_message_ids]
        if len(set(frozen_ids)) != len(frozen_ids):
            raise ValueError("frozen message IDs must be unique")
        positions = {message_id: index for index, message_id in enumerate(frozen_ids)}
        if any(_get(row, "message_id") not in positions for row in rows):
            raise ValueError("message is absent from the frozen source manifest")
        return sorted(rows, key=lambda row: positions[_get(row, "message_id")])

    if order_version == TELEGRAM_RECEIVED_MESSAGE_ID_V1 or (
        order_version is None and rows
        and all(_get(row, "original_order_key") is not None for row in rows)
    ):
        return sorted(rows, key=lambda row: original_order_key(
            _get(row, "original_order_key", _get(row, "message_id"))
        ))

    return sorted(rows, key=lambda row: (
        int(_get(row, "intake_sequence", 0)), int(_get(row, "message_id", 0)),
    ))


def _get(row: Any, name: str, default: Any = None) -> Any:
    return row.get(name, default) if isinstance(row, Mapping) else getattr(row, name, default)


__all__ = [
    "TELEGRAM_RECEIVED_MESSAGE_ID_V1", "order_message_ids", "order_messages",
    "original_order_key",
]

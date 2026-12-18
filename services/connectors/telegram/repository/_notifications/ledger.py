"""Ledger operations for Telegram notifications."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Mapping

from google.cloud import firestore

from services.connectors.telegram.repository._common import (
    NOTIFICATIONS,
    NOTIFICATION_KINDS,
    SESSIONS,
    _identifier,
    _integer,
    _aware,
)


class _NotificationLedgerMixin:
    """Own ledger operations for Telegram notifications."""

    def get_notification(self, notification_id: str) -> dict[str, Any] | None:
        """Load a server-authored notification ledger row by stable ID."""
        notification_id = _identifier(notification_id, "notification_id")
        snapshot = self.client.collection(NOTIFICATIONS).document(notification_id).get()
        return snapshot.to_dict() if snapshot.exists else None


    def revise_notification(
        self, notification_id: str, *, body: str, now: datetime,
        reply_markup: Mapping[str, Any] | None = None,
        presentation: str | None = None,
    ) -> dict[str, Any]:
        """Persist a new body revision without releasing an active delivery lease."""
        notification_id = _identifier(notification_id, "notification_id")
        if not isinstance(body, str) or not body.strip() or len(body) > 4096:
            raise ValueError("body must be non-empty text of at most 4096 characters")
        if presentation not in (None, "rich_markdown"):
            raise ValueError("presentation is invalid")
        now = _aware(now, "now")
        ref = self.client.collection(NOTIFICATIONS).document(notification_id)

        @firestore.transactional
        def _txn(transaction: Any) -> dict[str, Any]:
            snap = ref.get(transaction=transaction)
            if not snap.exists:
                raise ValueError("notification does not exist")
            data = snap.to_dict() or {}
            if data.get("kind") == "clarification":
                raise ValueError("clarification prompts cannot be revised generically")
            if data.get("receipt_terminal") is True:
                raise ValueError("terminal receipt card cannot be revised")
            if data.get("state") in {"failed", "delivery_unknown"}:
                raise ValueError("terminal notification cannot be revised")
            if data.get("kind") in {"final", "error"}:
                raise ValueError("terminal notification cannot be revised")
            if (data.get("kind") == "draft_ack" and not data.get("receipt_card")
                    and data.get("message_id") is not None):
                raise ValueError("delivered draft acknowledgement cannot be revised")
            if reply_markup is not None and not isinstance(reply_markup, Mapping):
                raise ValueError("reply_markup must be a mapping")
            new_revision = _integer(data.get("revision", 1), "revision", minimum=1) + 1
            retry_not_before = (
                data.get("retry_not_before")
                if data.get("last_outcome") == "rate_limited"
                and isinstance(data.get("retry_not_before"), datetime)
                else None
            )
            updates = {"body": body, "presentation": presentation,
                       "revision": new_revision,
                       "desired_status_revision": new_revision,
                       "state": (data.get("state") if data.get("in_flight_attempt_id")
                                 else "pending"),
                       "retry_not_before": retry_not_before, "delivered_at": None,
                       "last_error": None, "updated_at": now}
            if reply_markup is not None:
                updates["reply_markup"] = dict(reply_markup)
            transaction.update(ref, updates)
            return {**data, **updates}

        return _txn(self.client.transaction(max_attempts=5))


    def create_notification(
        self, notification_id: str, *, context_id: str, kind: str, body: str, now: datetime,
        dialog_number: int | None = None, operation_id: str | None = None,
        presentation: str | None = None,
    ) -> dict[str, Any]:
        """Create an explicit notification using only the persisted delivery route."""
        notification_id, context_id = _identifier(notification_id, "notification_id"), _identifier(context_id, "context_id")
        if kind not in NOTIFICATION_KINDS:
            raise ValueError("kind is not an allowed notification kind")
        if kind == "clarification":
            raise ValueError("clarification prompts require atomic publication")
        if not isinstance(body, str) or not body.strip() or len(body) > 4096:
            raise ValueError("body must be non-empty text of at most 4096 characters")
        if dialog_number is not None:
            dialog_number = _integer(dialog_number, "dialog_number", minimum=1)
        if operation_id is not None:
            operation_id = _identifier(operation_id, "operation_id")
        now = _aware(now, "now")
        context_ref = self.client.collection(SESSIONS).document(context_id)
        notification_ref = self.client.collection(NOTIFICATIONS).document(notification_id)

        @firestore.transactional
        def _txn(transaction: Any) -> dict[str, Any]:
            context_snap = context_ref.get(transaction=transaction)
            if not context_snap.exists:
                raise ValueError("notification context does not exist")
            snap = notification_ref.get(transaction=transaction)
            row = self.prepare_notification_in_transaction(
                notification_id, context_id=context_id, kind=kind, body=body, now=now,
                context_data=context_snap.to_dict() or {}, existing_data=(
                    snap.to_dict() or {} if snap.exists else None
                ), dialog_number=dialog_number, operation_id=operation_id,
                presentation=presentation,
            )
            if not snap.exists:
                transaction.set(notification_ref, row)
            return row
        return _txn(self.client.transaction(max_attempts=5))


    def prepare_notification_in_transaction(
        self, notification_id: str, *, context_id: str, kind: str, body: str, now: datetime,
        context_data: Mapping[str, Any], existing_data: Mapping[str, Any] | None = None,
        dialog_number: int | None = None, operation_id: str | None = None,
        presentation: str | None = None,
        presentation_id: str | None = None,
        presentation_conversation_id: str | None = None,
    ) -> dict[str, Any]:
        """Validate/build a notification row after its context and ledger reads."""
        notification_id = _identifier(notification_id, "notification_id")
        context_id = _identifier(context_id, "context_id")
        if kind not in NOTIFICATION_KINDS:
            raise ValueError("kind is not an allowed notification kind")
        if kind == "clarification":
            raise ValueError("clarification prompts require atomic publication")
        if not isinstance(body, str) or not body.strip() or len(body) > 4096:
            raise ValueError("body must be non-empty text of at most 4096 characters")
        if dialog_number is not None:
            dialog_number = _integer(dialog_number, "dialog_number", minimum=1)
        if operation_id is not None:
            operation_id = _identifier(operation_id, "operation_id")
        if presentation not in (None, "rich_markdown"):
            raise ValueError("presentation is invalid")
        if (presentation_id is None) != (presentation_conversation_id is None):
            raise ValueError("presentation notification binding is incomplete")
        if presentation_id is not None:
            presentation_id = _identifier(presentation_id, "presentation_id")
            presentation_conversation_id = _identifier(
                presentation_conversation_id, "presentation_conversation_id",
            )
        now = _aware(now, "now")
        chat_id = context_data.get("chat_id")
        if type(chat_id) is not int:
            raise ValueError("stored chat_id is invalid")
        thread_id = context_data.get("thread_id")
        if thread_id is not None:
            thread_id = None if thread_id == 0 else _integer(thread_id, "thread_id", minimum=1)
        if existing_data is not None:
            identity = (
                existing_data.get("context_id"), existing_data.get("kind"),
                existing_data.get("body"), existing_data.get("chat_id"),
                existing_data.get("thread_id"), existing_data.get("dialog_number"),
                existing_data.get("operation_id"),
            )
            expected = (context_id, kind, body, chat_id, thread_id, dialog_number, operation_id)
            if identity != expected:
                raise ValueError("notification ID already belongs to a different identity")
            if presentation_id is not None and (
                    existing_data.get("presentation_id") != presentation_id
                    or existing_data.get("presentation_conversation_id") != presentation_conversation_id):
                raise ValueError("notification ID already belongs to another presentation")
            return dict(existing_data)
        row = {
            "notification_id": notification_id, "context_id": context_id, "kind": kind,
            "body": body, "chat_id": chat_id, "thread_id": thread_id, "message_id": None,
            "dialog_number": dialog_number, "operation_id": operation_id,
            "state": "pending", "revision": 1, "desired_status_revision": 1,
            "send_attempts_started": 0, "edit_attempts_started": 0,
            "unknown_send_outcome": False, "in_flight_attempt_id": None,
            "attempt_expires_at": None, "last_outcome": None, "retry_not_before": None,
            "terminal_failure": None, "last_error": None, "delivered_at": None,
            "failed_at": None, "created_at": now, "updated_at": now,
        }
        if presentation is not None:
            row["presentation"] = presentation
        if presentation_id is not None:
            row["presentation_id"] = presentation_id
            row["presentation_conversation_id"] = presentation_conversation_id
        return row

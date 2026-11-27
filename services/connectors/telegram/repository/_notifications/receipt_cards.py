"""Receipt card refresh and acknowledgement failure handling."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import hashlib
import secrets
from typing import Any

from google.cloud import firestore

from services.connectors.telegram.models import TelegramDraftState
from services.connectors.telegram.repository._common import (
    NOTIFICATIONS,
    SESSIONS,
    _document_ref,
    _identifier,
    _integer,
    _aware,
    _numbered_retry_preview_binding_projection,
)
from services.connectors.telegram.repository._notifications.preview import (
    _read_audio_preview_readiness_in_transaction,
)


@dataclass(slots=True)
class _AckFailureState:
    context_id: str
    draft_id: str
    context_ref: Any
    draft_ref: Any
    context: dict[str, Any]
    draft: dict[str, Any]


@dataclass(slots=True)
class _AckFailureLinkage:
    parent_id: Any
    save_operation_id: Any
    parent_ref: Any | None = None
    parent: dict[str, Any] | None = None
    next_data: dict[str, Any] | None = None
    save_ref: Any | None = None
    save_operation: dict[str, Any] | None = None
    verified: bool = False


def _stage_receipt_card_revision(
    transaction: Any, *, ref: Any, row: dict[str, Any], body: str,
    markup: dict[str, Any], token: str | None, owner_user_id: Any,
    total_count: int, latest_id: str, control_ref: Any, context_id: str,
    now: datetime, action: str = "save", composition_sha256: str | None = None,
    notification_ids: Any = (),
    versioned: bool = False, old_control_ref: Any | None = None,
    old_control_data: dict[str, Any] | None = None,
) -> bool:
    """Stage one bounded card revision and its server-side Save control binding."""
    changed = (row.get("body") != body or row.get("reply_markup") != markup
               or row.get("receipt_control_token") != token)
    if not changed or row.get("state") in {"failed", "delivery_unknown"}:
        return False
    revision = _integer(row.get("revision", 1), "revision", minimum=1) + 1
    row.update({
        "body": body, "reply_markup": markup,
        "receipt_control_token": token,
        "receipt_control_owner_user_id": owner_user_id if token else None,
        "receipt_accepted_count": total_count,
        "revision": revision, "desired_status_revision": revision,
        "state": row.get("state") if row.get("in_flight_attempt_id") else "pending",
        "delivered_at": None, "last_error": None, "updated_at": now,
    })
    if body.startswith("Dialog #"):
        row["receipt_numbered_revision"] = revision
    old_token = old_control_ref.id if old_control_ref is not None else None
    if (versioned and old_token and old_token != token and row.get("draft_id")
            and old_control_data and old_control_data.get("state") == "active"):
        transaction.update(old_control_ref, {"state": "superseded", "superseded_at": now})
    transaction.set(ref, row)
    if token and ref.id == latest_id and row.get("draft_id") and owner_user_id:
        control = {
            "token": token, "context_id": context_id,
            "notification_id": ref.id, "draft_id": row["draft_id"],
            "dialog_number": row.get("dialog_number"),
            "owner_user_id": owner_user_id,
            "issued_revision": revision, "issued_at": now,
            "state": "active",
        }
        if versioned:
            control.update({
                "action": action,
                "composition_sha256": composition_sha256,
                "eligible_notification_ids": list(notification_ids),
            })
        transaction.set(control_ref, control)
    return True


def _receipt_status_body(
    dialog_number: Any, accepted_count: int, *, ready: bool, skipped_count: int,
) -> str:
    """Format a fixed-English receipt status for a collecting draft."""
    prefix = f"Dialog #{dialog_number}: "
    if ready:
        body = (f"{prefix}Ready - {accepted_count} messages received.\n\n"
                "Forward the remaining messages from this conversation, then press Save.")
    else:
        body = f"{prefix}Thinking... {accepted_count} messages received."
    if skipped_count:
        body += f"\n\nSkipped {skipped_count} unsupported item(s)."
    return body


@dataclass(slots=True)
class _ReceiptRefreshState:
    initial_ref: Any
    initial: dict[str, Any]
    group_ref: Any
    group: dict[str, Any]
    context_ref: Any
    context: dict[str, Any]
    context_id: str
    group_id: str
    draft: dict[str, Any]
    latest_ref: Any
    latest: dict[str, Any]
    latest_draft_id: Any
    latest_draft: dict[str, Any]
    control_ref: Any
    control: dict[str, Any]
    candidate_control_ref: Any
    candidate_control: dict[str, Any]
    preview_readiness: dict[str, Any] | None = None


def _refresh_receipt_card_transaction(
    repository: Any, transaction: Any, initial_ref: Any,
    callback_token: str, now: datetime,
) -> tuple[str, ...] | None:
    """Coordinate one receipt refresh inside its bounded Firestore transaction."""
    state = _read_receipt_refresh_state(
        repository, transaction, initial_ref, callback_token,
    )
    if state is None:
        return None
    if not _close_expired_receipt_group(state, now):
        return (state.initial_ref.id,)
    _load_latest_preview_readiness(repository, transaction, state)
    if _receipt_is_save_owned(state.initial):
        return _refresh_save_owned_receipt_card(
            transaction, state, callback_token, now,
        )
    if not _is_current_receipt_card(state):
        return _refresh_noncurrent_receipt_card(
            transaction, state, callback_token, now,
        )

    accepted_count = len(state.draft.get("ordered_message_ids", []))
    _stage_current_receipt_card(transaction, state, callback_token, now, accepted_count)
    # The current-card branch stages the card before publishing group/context closure.
    transaction.set(state.group_ref, state.group)
    transaction.set(state.context_ref, state.context)
    return (state.latest_ref.id,)


def _refresh_save_owned_receipt_card(
    transaction: Any, state: _ReceiptRefreshState,
    callback_token: str, now: datetime,
) -> tuple[str, ...]:
    targets = [state.initial_ref.id]
    if _can_refresh_latest_after_save_owned_group(state):
        _stage_latest_receipt_status(
            transaction, state, callback_token, now,
            total_count=len(state.latest_draft.get("ordered_message_ids", [])),
        )
        targets.append(state.latest_ref.id)
    # Save-owned groups stage the newer card before publishing closure rows.
    transaction.set(state.group_ref, state.group)
    transaction.set(state.context_ref, state.context)
    return tuple(targets)


def _refresh_noncurrent_receipt_card(
    transaction: Any, state: _ReceiptRefreshState,
    callback_token: str, now: datetime,
) -> tuple[str, ...]:
    targets: list[str] = []
    accepted_count = len(state.draft.get("ordered_message_ids", []))
    if state.group.get("state") == "closed" and state.initial_ref.id != state.latest_ref.id:
        _stage_superseded_group_card(transaction, state, accepted_count, now)
        targets.append(state.initial_ref.id)

    if state.group.get("state") == "closed":
        # Preserve old-card ordering: stage the initial card, publish closure,
        # then stage the latest card.
        transaction.set(state.group_ref, state.group)
        transaction.set(state.context_ref, state.context)

    latest, latest_draft = state.latest, state.latest_draft
    latest_count = len(latest_draft.get("ordered_message_ids", []))
    if (targets and latest
            and latest.get("save_operation_id") is None
            and latest.get("receipt_terminal") is not True
            and state.context.get("active_draft_id") == latest.get("draft_id")
            and latest_draft.get("state") == TelegramDraftState.COLLECTING.value
            and latest_count > 0):
        _stage_latest_receipt_status(
            transaction, state, callback_token, now, total_count=latest_count,
        )
        targets.append(state.latest_ref.id)
    return tuple(targets) or (state.initial_ref.id,)


def _is_current_receipt_card(state: _ReceiptRefreshState) -> bool:
    latest = state.latest
    return (
        latest.get("receipt_card") is True
        and state.latest_ref.id == state.initial_ref.id
        and state.latest_ref.id == state.context.get("latest_receipt_notification_id")
    )


def _read_receipt_refresh_state(
    repository: Any, transaction: Any, initial_ref: Any, callback_token: str,
) -> _ReceiptRefreshState | None:
    """Read the receipt card and all linked rows before transaction writes."""
    initial_snapshot = initial_ref.get(transaction=transaction)
    if not initial_snapshot.exists:
        return None
    initial = initial_snapshot.to_dict() or {}
    group_id = initial.get("receipt_group_id")
    context_id = initial.get("context_id")
    if (not initial.get("receipt_card") or not isinstance(group_id, str)
            or not isinstance(context_id, str)):
        return None

    group_ref = _document_ref(
        repository.client, f"{SESSIONS}/{context_id}/receipt_groups/{group_id}",
    )
    context_ref = repository.client.collection(SESSIONS).document(context_id)
    group_snapshot = group_ref.get(transaction=transaction)
    context_snapshot = context_ref.get(transaction=transaction)
    if not group_snapshot.exists or not context_snapshot.exists:
        return None
    group = group_snapshot.to_dict() or {}
    context = context_snapshot.to_dict() or {}

    draft_id = group.get("draft_id")
    draft_ref = (
        _document_ref(repository.client, f"{SESSIONS}/{context_id}/drafts/{draft_id}")
        if isinstance(draft_id, str) and draft_id else None
    )
    draft_snapshot = draft_ref.get(transaction=transaction) if draft_ref is not None else None
    draft = (
        draft_snapshot.to_dict() or {}
        if draft_snapshot is not None and draft_snapshot.exists else {}
    )

    latest_id = context.get("latest_receipt_notification_id")
    latest_ref = (
        repository.client.collection(NOTIFICATIONS).document(latest_id)
        if isinstance(latest_id, str) else initial_ref
    )
    latest_snapshot = (
        latest_ref.get(transaction=transaction)
        if latest_ref.id != initial_ref.id else initial_snapshot
    )
    latest = latest_snapshot.to_dict() or {} if latest_snapshot.exists else {}
    latest_draft_id = latest.get("draft_id")
    if latest_draft_id == draft_id:
        latest_draft = draft
    else:
        latest_draft_ref = (
            _document_ref(repository.client, f"{SESSIONS}/{context_id}/drafts/{latest_draft_id}")
            if isinstance(latest_draft_id, str) and latest_draft_id else None
        )
        latest_draft_snapshot = (
            latest_draft_ref.get(transaction=transaction)
            if latest_draft_ref is not None else None
        )
        latest_draft = (
            latest_draft_snapshot.to_dict() or {}
            if latest_draft_snapshot is not None and latest_draft_snapshot.exists else {}
        )

    control_token = latest.get("receipt_control_token")
    if not isinstance(control_token, str):
        control_token = callback_token
    control_ref = _document_ref(
        repository.client, f"{SESSIONS}/{context_id}/receipt_controls/{control_token}",
    )
    control_snapshot = control_ref.get(transaction=transaction)
    candidate_control_ref = _document_ref(
        repository.client, f"{SESSIONS}/{context_id}/receipt_controls/{callback_token}",
    )
    candidate_control_snapshot = control_snapshot
    if (latest_draft.get("audio_preview_version") == 1
            and candidate_control_ref.id != control_ref.id):
        candidate_control_snapshot = candidate_control_ref.get(transaction=transaction)
    return _ReceiptRefreshState(
        initial_ref=initial_ref,
        initial=initial,
        group_ref=group_ref,
        group=group,
        context_ref=context_ref,
        context=context,
        context_id=context_id,
        group_id=group_id,
        draft=draft,
        latest_ref=latest_ref,
        latest=latest,
        latest_draft_id=latest_draft_id,
        latest_draft=latest_draft,
        control_ref=control_ref,
        control=control_snapshot.to_dict() or {} if control_snapshot.exists else {},
        candidate_control_ref=candidate_control_ref,
        candidate_control=(candidate_control_snapshot.to_dict() or {}
                           if candidate_control_snapshot.exists else {}),
    )


def _load_latest_preview_readiness(
    repository: Any, transaction: Any, state: _ReceiptRefreshState,
) -> None:
    """Read all preview parts before any card/group writes are staged."""
    if (state.latest.get("receipt_card") is True
            and state.latest.get("draft_id") == state.latest_draft_id
            and state.latest_draft.get("audio_preview_version") == 1):
        state.preview_readiness = _read_audio_preview_readiness_in_transaction(
            repository, transaction, context_id=state.context_id,
            draft_id=state.latest_draft_id, context=state.context,
            draft=state.latest_draft,
            just_closed_group_id=(state.group_id if state.group.get("state") == "closed"
                                  and state.group.get("draft_id") == state.latest_draft_id else None),
            just_closed_group=(state.group if state.group.get("state") == "closed"
                               and state.group.get("draft_id") == state.latest_draft_id else None),
        )


def _close_expired_receipt_group(state: _ReceiptRefreshState, now: datetime) -> bool:
    """Close an expired group and update its in-memory context counters."""
    group, context = state.group, state.context
    if group.get("state") != "open":
        return True
    deadline = group.get("deadline_at")
    if not isinstance(deadline, datetime) or deadline > now:
        return False
    group.update({"state": "closed", "closed_at": now, "updated_at": now})
    context["pending_receipt_groups"] = max(
        0, _integer(context.get("pending_receipt_groups", 0), "pending_receipt_groups") - 1,
    )
    if context.get("open_text_receipt_group_id") == state.group_id:
        context["open_text_receipt_group_id"] = None
    return True


def _receipt_is_save_owned(initial: dict[str, Any]) -> bool:
    return (isinstance(initial.get("save_operation_id"), str)
            or initial.get("receipt_terminal") is True)


def _can_refresh_latest_after_save_owned_group(state: _ReceiptRefreshState) -> bool:
    latest, context, draft = state.latest, state.context, state.latest_draft
    return (
        state.group.get("state") == "closed"
        and state.latest_ref.id != state.initial_ref.id
        and latest.get("receipt_card") is True
        and latest.get("save_operation_id") is None
        and latest.get("receipt_terminal") is not True
        and context.get("latest_receipt_notification_id") == state.latest_ref.id
        and context.get("active_draft_id") == state.latest_draft_id
        and draft.get("state") == TelegramDraftState.COLLECTING.value
        and len(draft.get("ordered_message_ids", [])) > 0
    )


def _stage_latest_receipt_status(
    transaction: Any, state: _ReceiptRefreshState,
    callback_token: str, now: datetime, *, total_count: int,
) -> None:
    latest, draft, context = state.latest, state.latest_draft, state.context
    skipped = _integer(latest.get("receipt_skipped_count", 0), "receipt_skipped_count")
    presentation = _receipt_card_presentation(
        state, callback_token=callback_token, accepted_count=total_count,
        skipped_count=skipped, current_draft=True,
    )
    _stage_receipt_card_revision(
        transaction, ref=state.latest_ref, row=latest, body=presentation["body"],
        markup=presentation["markup"], token=(
            presentation["token"] if isinstance(presentation["token"], str) else None
        ),
        owner_user_id=latest.get("receipt_owner_user_id"), total_count=total_count,
        latest_id=state.latest_ref.id, control_ref=presentation["control_ref"],
        context_id=state.context_id, now=now,
        action=presentation["action"],
        composition_sha256=presentation["composition_sha256"],
        notification_ids=presentation["notification_ids"],
        versioned=presentation["versioned"],
        old_control_ref=presentation["old_control_ref"],
        old_control_data=presentation["old_control_data"],
    )


def _receipt_card_presentation(
    state: _ReceiptRefreshState, *, callback_token: str,
    accepted_count: int, skipped_count: int, current_draft: bool,
) -> dict[str, Any]:
    """Share legacy and version-1 status/control selection across refresh branches."""
    latest, draft, context = state.latest, state.latest_draft, state.context
    preview = state.preview_readiness or {"enabled": False, "ready": True}
    versioned = draft.get("audio_preview_version") == 1 and preview.get("enabled") is True
    ready = bool(current_draft and context.get("pending_receipt_groups", 0) == 0)
    if versioned:
        ready = ready and bool(preview.get("ready"))
    retry_ids = tuple(preview.get("retry_notification_ids", ())) if versioned else ()
    retry = bool(versioned and current_draft
                 and context.get("pending_receipt_groups", 0) == 0
                 and not ready and retry_ids)
    if not current_draft:
        body = latest.get("body", "This forwarded item was skipped.")
        if skipped_count:
            body = ("This forwarded group has no supported messages. "
                    f"Skipped {skipped_count} unsupported item(s).")
        return {
            "body": body, "markup": {"inline_keyboard": []}, "token": None,
            "action": "save", "composition_sha256": None, "notification_ids": (),
            "control_ref": state.control_ref,
            "versioned": False, "old_control_ref": None, "old_control_data": None,
        }
    if versioned and retry:
        body = (f"Dialog #{draft.get('dialog_number')}: Audio preview delivery is incomplete. "
                f"{accepted_count} messages received. Press Retry preview to resend "
                "unconfirmed parts.")
    elif versioned and not ready:
        body = (f"Dialog #{draft.get('dialog_number')}: Preparing audio preview. "
                f"{accepted_count} messages received.")
    else:
        body = _receipt_status_body(
            draft.get("dialog_number"), accepted_count, ready=ready,
            skipped_count=skipped_count,
        )
    if versioned and not ready and skipped_count:
        body += f"\n\nSkipped {skipped_count} unsupported item(s)."
    action = "preview_retry" if retry else "save"
    composition_sha256 = preview.get("composition_sha256") if versioned else None
    old_token = latest.get("receipt_control_token")
    token = None
    control_ref = state.control_ref
    old_control_ref = state.control_ref if isinstance(old_token, str) else None
    old_control_data = state.control if old_control_ref is not None else None
    if not versioned:
        token = (old_token or callback_token) if ready else None
    elif ready or retry:
        expected_ids = list(retry_ids)
        active_matches = bool(
            isinstance(old_token, str) and state.control.get("state") == "active"
            and state.control.get("token") == old_token
            and state.control.get("context_id") == state.context_id
            and state.control.get("draft_id") == draft.get("draft_id")
            and state.control.get("notification_id") == state.latest_ref.id
            and state.control.get("owner_user_id") == latest.get("receipt_owner_user_id")
            and state.control.get("dialog_number") == draft.get("dialog_number")
            and state.control.get("action") == action
            and state.control.get("composition_sha256") == composition_sha256
            and state.control.get("eligible_notification_ids", []) == expected_ids
            and state.control.get("issued_revision") == latest.get("revision")
        )
        if active_matches:
            token = old_token
        elif not state.candidate_control:
            token = callback_token
            control_ref = state.candidate_control_ref
    markup = ({"inline_keyboard": [[{
        "text": "Retry preview" if retry else "Save",
        "callback_data": f"rp:{token}" if retry else f"s:{token}",
    }]]} if token else {"inline_keyboard": []})
    return {
        "body": body, "markup": markup, "token": token, "action": action,
        "composition_sha256": composition_sha256,
        "notification_ids": retry_ids, "control_ref": control_ref,
        "versioned": versioned,
        "old_control_ref": old_control_ref, "old_control_data": old_control_data,
    }


def _stage_superseded_group_card(
    transaction: Any, state: _ReceiptRefreshState, accepted_count: int, now: datetime,
) -> None:
    initial, group = state.initial, state.group
    group_count = len(group.get("accepted_message_ids", []))
    skipped = _integer(initial.get("receipt_skipped_count", 0), "receipt_skipped_count")
    if initial.get("draft_id") and accepted_count:
        body = (f"Dialog #{initial.get('dialog_number')}: Received "
                f"{group_count} forwarded message(s). {accepted_count} messages "
                "are accepted in this draft. Forward the remaining messages "
                "from this conversation, then press Save on the latest card.")
        if skipped:
            body += f"\n\nSkipped {skipped} unsupported item(s)."
    else:
        body = ("This forwarded group has no supported messages. "
                f"Skipped {skipped} unsupported item(s).")
    _stage_receipt_card_revision(
        transaction, ref=state.initial_ref, row=initial, body=body,
        markup={"inline_keyboard": []}, token=None, owner_user_id=None,
        total_count=accepted_count, latest_id=state.latest_ref.id,
        control_ref=state.control_ref, context_id=state.context_id, now=now,
    )


def _stage_current_receipt_card(
    transaction: Any, state: _ReceiptRefreshState,
    callback_token: str, now: datetime, accepted_count: int,
) -> None:
    latest, draft, context = state.latest, state.draft, state.context
    skipped = _integer(latest.get("receipt_skipped_count", 0), "receipt_skipped_count")
    current_draft = (
        context.get("active_draft_id") == latest.get("draft_id")
        and draft.get("state") == TelegramDraftState.COLLECTING.value
        and latest.get("save_operation_id") is None
        and latest.get("receipt_terminal") is not True
        and accepted_count > 0
    )
    presentation = _receipt_card_presentation(
        state, callback_token=callback_token, accepted_count=accepted_count,
        skipped_count=skipped, current_draft=current_draft,
    )

    _stage_receipt_card_revision(
        transaction, ref=state.latest_ref, row=latest, body=presentation["body"],
        markup=presentation["markup"], token=(
            presentation["token"] if isinstance(presentation["token"], str) else None
        ),
        owner_user_id=(latest.get("receipt_owner_user_id") if current_draft else None),
        total_count=accepted_count, latest_id=state.latest_ref.id,
        control_ref=presentation["control_ref"], context_id=state.context_id, now=now,
        action=presentation["action"],
        composition_sha256=presentation["composition_sha256"],
        notification_ids=presentation["notification_ids"],
        versioned=presentation["versioned"],
        old_control_ref=presentation["old_control_ref"],
        old_control_data=presentation["old_control_data"],
    )



class _NotificationReceiptCardMixin:
    """Own receipt cards operations for Telegram notifications."""

    def activate_numbered_retry_save_control(
        self, context_id: str, draft_id: str, *, now: datetime,
    ) -> str | None:
        """Issue a scoped Save control without changing chat focus."""
        context_id = _identifier(context_id, "context_id")
        draft_id = _identifier(draft_id, "draft_id")
        now = _aware(now, "now")
        context_ref = self.client.collection(SESSIONS).document(context_id)
        draft_ref = context_ref.collection("drafts").document(draft_id)

        @firestore.transactional
        def _txn(transaction: Any) -> str | None:
            context_snapshot = context_ref.get(transaction=transaction)
            draft_snapshot = draft_ref.get(transaction=transaction)
            if not context_snapshot.exists or not draft_snapshot.exists:
                return None
            context = context_snapshot.to_dict() or {}
            draft = draft_snapshot.to_dict() or {}
            binding = draft.get("numbered_retry_preview_requirement")
            if (not isinstance(binding, dict)
                    or binding.get("context_id") != context_id
                    or binding.get("draft_id") != draft_id
                    or binding.get("manifest_digest") != draft.get("manifest_digest")
                    or binding.get("ordered_message_ids") != draft.get("ordered_message_ids")
                    or binding.get("save_intent_id") != draft.get("immutable_save_intent_id")
                    or binding.get("state") not in {"awaiting_preview", "ready"}
                    or type(binding.get("owner_user_id")) is not int
                    or binding["owner_user_id"] <= 0):
                return None
            readiness = _read_audio_preview_readiness_in_transaction(
                self, transaction, context_id=context_id, draft_id=draft_id,
                context=context, draft=draft, allow_numbered_recovery=True,
            )
            if not readiness.get("ready"):
                return None
            if binding.get("state") == "ready":
                issued_notification_id = binding.get("save_notification_id")
                issued_token = binding.get("save_control_token")
                if isinstance(issued_notification_id, str) and isinstance(issued_token, str):
                    issued_ref = self.client.collection(NOTIFICATIONS).document(
                        issued_notification_id,
                    )
                    issued_snapshot = issued_ref.get(transaction=transaction)
                    issued = (issued_snapshot.to_dict() or {}
                              if issued_snapshot.exists else {})
                    if (issued.get("context_id") == context_id
                            and issued.get("draft_id") == draft_id
                            and issued.get("numbered_retry_save_control") is True
                            and issued.get("receipt_control_token") == issued_token
                            and issued.get("state") in {"pending", "retry"}):
                        # Reuse the durable control while the send/edit is
                        # retryable. Do not invalidate its token on each retry.
                        return issued_notification_id
                    if (issued.get("context_id") == context_id
                            and issued.get("draft_id") == draft_id
                            and issued.get("receipt_control_token") == issued_token
                            and issued.get("state") == "delivered"):
                        return None
            request = None
            from services.connectors.telegram.repository._audio_recovery import (
                AUDIO_RECOVERY_REQUESTS,
            )
            request_ids = binding.get("recovery_request_ids", ())
            if not isinstance(request_ids, (list, tuple)):
                request_ids = ()
            if isinstance(binding.get("recovery_request_id"), str):
                request_ids = (*request_ids, binding["recovery_request_id"])
            for request_id in dict.fromkeys(request_ids):
                if not isinstance(request_id, str):
                    continue
                request_ref = self.client.collection(AUDIO_RECOVERY_REQUESTS).document(request_id)
                request_snapshot = request_ref.get(transaction=transaction)
                candidate = request_snapshot.to_dict() or {} if request_snapshot.exists else {}
                if (candidate.get("context_id") == context_id
                        and candidate.get("draft_id") == draft_id
                        and candidate.get("source_id") in binding["ordered_message_ids"]
                        and candidate.get("kind") == "awaiting_resend"):
                    request = candidate
                    break
            notification_id = request.get("notification_id") if isinstance(request, dict) else None
            if isinstance(notification_id, str) and notification_id:
                notification_ref = self.client.collection(NOTIFICATIONS).document(notification_id)
                notification_snapshot = notification_ref.get(transaction=transaction)
                notification = notification_snapshot.to_dict() or {} if notification_snapshot.exists else {}
                recovery_prompt = True
            else:
                # Fully checkpointed legacy audio has no resend request. Give
                # it a separate receipt card so transcript delivery proofs stay
                # immutable and current.
                retry_id = binding.get("retry_operation_id")
                if not isinstance(retry_id, str) or not retry_id:
                    return None
                identity = hashlib.sha256(
                    f"{context_id}\0{draft_id}\0{retry_id}\0{binding['manifest_digest']}".encode(
                        "utf-8",
                    )
                ).hexdigest()
                notification_id = "tgrecoverysave-" + identity
                notification_ref = self.client.collection(NOTIFICATIONS).document(notification_id)
                notification_snapshot = notification_ref.get(transaction=transaction)
                new_save_card = not notification_snapshot.exists
                notification = {}
                recovery_prompt = False
                if notification_snapshot.exists:
                    notification = notification_snapshot.to_dict() or {}
                else:
                    body = (f"Dialog #{draft.get('dialog_number')}: Audio preview is complete. "
                            f"{len(binding['ordered_message_ids'])} messages received. Press Save to continue.")
                    notification = self.prepare_notification_in_transaction(
                        notification_id, context_id=context_id, kind="receipt_card",
                        body=body, now=now, context_data=context,
                        dialog_number=draft.get("dialog_number"),
                    )
                    notification.update({
                        "draft_id": draft_id,
                        "numbered_retry_save_control": True,
                    })
            owner = binding["owner_user_id"]
            if ((recovery_prompt and (notification_snapshot is None
                                      or not notification_snapshot.exists))
                    or notification.get("context_id") != context_id
                    or notification.get("draft_id") != draft_id
                    or (recovery_prompt and notification.get("audio_recovery_request_id")
                        != request.get("request_id"))
                    or notification.get("state") not in (
                        {"delivered", "pending"} if recovery_prompt
                        else ({"pending"} if new_save_card else {"delivered"})
                    )
                    or (recovery_prompt and notification.get("message_id") is None)):
                return None
            if (binding.get("state") == "ready"
                    and (notification.get("receipt_control_token") == binding.get("save_control_token")
                         or notification.get("save_operation_id") is not None)):
                return None
            old_token = notification.get("receipt_control_token")
            old_ref = (context_ref.collection("receipt_controls").document(old_token)
                       if isinstance(old_token, str) else None)
            old_snapshot = old_ref.get(transaction=transaction) if old_ref is not None else None
            old_control = old_snapshot.to_dict() or {} if old_snapshot is not None and old_snapshot.exists else {}
            token = secrets.token_urlsafe(18)
            revision = _integer(notification.get("revision", 1), "revision", minimum=1) + 1
            body = (f"Dialog #{draft.get('dialog_number')}: Audio preview is complete. "
                    f"{len(binding['ordered_message_ids'])} messages received. Press Save to continue."
                    if recovery_prompt else notification.get("body"))
            if not isinstance(body, str) or not body:
                return None
            notification.update({
                "receipt_card": True,
                "receipt_owner_user_id": owner,
                "receipt_control_token": token,
                "receipt_control_owner_user_id": owner,
                "receipt_accepted_count": len(binding["ordered_message_ids"]),
                "receipt_composition_sha256": readiness.get("composition_sha256"),
                "numbered_retry_save_control": True,
                "body": body,
                "reply_markup": {"inline_keyboard": [[{
                    "text": "Save", "callback_data": f"s:{token}",
                }]]},
                "revision": revision,
                "desired_status_revision": revision,
                "receipt_numbered_revision": revision,
                "state": notification.get("state") if notification.get("in_flight_attempt_id") else "pending",
                "delivered_at": None,
                "updated_at": now,
            })
            binding.update({
                "state": "ready",
                "composition_sha256": readiness.get("composition_sha256"),
                "save_notification_id": notification_id,
                "save_control_token": token,
                "save_control_revision": revision,
            })
            transaction.set(notification_ref, notification)
            if old_ref is not None and old_control.get("state") == "active":
                transaction.update(old_ref, {"state": "superseded", "superseded_at": now})
            control_ref = context_ref.collection("receipt_controls").document(token)
            transaction.set(control_ref, {
                "token": token, "context_id": context_id,
                "notification_id": notification_id, "draft_id": draft_id,
                "dialog_number": draft.get("dialog_number"),
                "owner_user_id": owner, "issued_revision": revision,
                "issued_at": now, "state": "active", "action": "save",
                "composition_sha256": readiness.get("composition_sha256"),
                "numbered_retry_preview_binding": _numbered_retry_preview_binding_projection(
                    binding,
                ),
            })
            transaction.set(draft_ref, draft)
            return notification_id

        return _txn(self.client.transaction(max_attempts=5))

    def refresh_receipt_card(self, notification_id: str, *, now: datetime) -> tuple[str, ...] | None:
        """Close an expired group and refresh its result plus the latest eligible card."""
        notification_id = _identifier(notification_id, "notification_id")
        now = _aware(now, "now")
        callback_token = secrets.token_urlsafe(18)
        initial_ref = self.client.collection(NOTIFICATIONS).document(notification_id)

        @firestore.transactional
        def _txn(transaction: Any) -> tuple[str, ...] | None:
            return _refresh_receipt_card_transaction(
                self, transaction, initial_ref, callback_token, now,
            )

        return _txn(self.client.transaction(max_attempts=5))


    def _settle_terminal_ack_failure(
        self, transaction: Any, notification: dict[str, Any], now: datetime,
    ) -> dict[str, Any] | None:
        """Fail only a sealed draft waiting on its first acknowledgement barrier."""
        state = self._load_ack_failure_state(transaction, notification)
        if state is None:
            return None
        linkage = self._read_ack_failure_linkage(transaction, state)
        return self._write_ack_failure(transaction, state, linkage, now)


    def _load_ack_failure_state(
        self, transaction: Any, notification: dict[str, Any],
    ) -> _AckFailureState | None:
        """Load an eligible sealed draft and its context before any writes."""
        context_id, draft_id = notification.get("context_id"), notification.get("draft_id")
        if not isinstance(context_id, str) or not isinstance(draft_id, str):
            return None
        context_ref = self.client.collection(SESSIONS).document(context_id)
        draft_ref = _document_ref(self.client, f"{SESSIONS}/{context_id}/drafts/{draft_id}")
        context_snap, draft_snap = context_ref.get(transaction=transaction), draft_ref.get(transaction=transaction)
        if not draft_snap.exists:
            return None
        draft = draft_snap.to_dict() or {}
        if not draft.get("sealed_at") or not draft.get("manifest_ref") or not draft.get("manifest_digest"):
            return None
        if draft.get("first_ack_confirmed_at") is not None:
            return None
        if draft.get("state") in {TelegramDraftState.COMPLETED.value, TelegramDraftState.CLEANED.value}:
            return None
        context = context_snap.to_dict() or {}
        return _AckFailureState(context_id, draft_id, context_ref, draft_ref, context, draft)


    def _read_ack_failure_linkage(
        self, transaction: Any, state: _AckFailureState,
    ) -> _AckFailureLinkage:
        """Verify queue and save-operation links before the transaction writes."""
        context_id, draft_id = state.context_id, state.draft_id
        context, draft = state.context, state.draft
        save_operation_id = draft.get("active_save_operation_id")
        parent_id = context.get("reserved_operation_id")
        linkage = _AckFailureLinkage(parent_id, save_operation_id)
        if isinstance(parent_id, str) and parent_id:
            linkage.parent_ref = _document_ref(
                self.client, f"{SESSIONS}/{context_id}/operations/{parent_id}",
            )
            parent_snap = linkage.parent_ref.get(transaction=transaction)
            if parent_snap.exists:
                linkage.parent = parent_snap.to_dict() or {}
                linkage.verified = (
                    linkage.parent.get("operation_id") == parent_id
                    and linkage.parent.get("target_draft_id") == draft_id
                    and linkage.parent.get("save_operation_id") == save_operation_id
                    and bool(save_operation_id)
                    and context.get("head_sequence") == linkage.parent.get("sequence")
                    and linkage.parent.get("state") not in {"completed", "failed"}
                )
                next_id = linkage.parent.get("next_operation_id")
                if linkage.verified and next_id:
                    next_ref = _document_ref(
                        self.client, f"{SESSIONS}/{context_id}/operations/{next_id}",
                    )
                    next_snap = next_ref.get(transaction=transaction)
                    if next_snap.exists:
                        linkage.next_data = next_snap.to_dict() or {}
                        if (linkage.next_data.get("operation_id") != next_id
                                or linkage.next_data.get("state") in {"completed", "failed"}):
                            linkage.verified = False
                    else:
                        linkage.verified = False
                if linkage.verified:
                    linkage.save_ref = self.client.collection("dialog_operations").document(save_operation_id)
                    save_snap = linkage.save_ref.get(transaction=transaction)
                    if save_snap.exists:
                        linkage.save_operation = save_snap.to_dict() or {}
                        if linkage.save_operation.get("operation_id") != save_operation_id:
                            linkage.verified = False
        return linkage


    def _write_ack_failure(
        self,
        transaction: Any,
        state: _AckFailureState,
        linkage: _AckFailureLinkage,
        now: datetime,
    ) -> dict[str, Any]:
        """Fail the draft and release its queue only when every link verified."""
        context, draft = state.context, state.draft
        draft.update({"state": TelegramDraftState.FAILED.value, "ack_failure": "notification_delivery_failed",
                      "updated_at": now})
        if context.get("active_draft_id") == state.draft_id:
            context.update({"active_draft_id": None, "draft_status": None})
        transaction.set(state.draft_ref, draft)
        action = {"context_id": state.context_id, "draft_id": state.draft_id,
                  "dialog_number": draft.get("dialog_number"),
                  "operation_id": linkage.save_operation_id, "parent_operation_id": linkage.parent_id,
                  "queue_release_required": not linkage.verified}
        if linkage.verified and linkage.parent_ref is not None and linkage.parent is not None:
            linkage.parent.update({"state": "failed", "failure_code": "ack_delivery_failed", "finished_at": now})
            context.update({"active_operation_id": None, "lock_owner": None, "lock_expires_at": None})
            if linkage.next_data is not None:
                context.update({"reserved_operation_id": linkage.next_data.get("operation_id"),
                                "head_sequence": linkage.next_data.get("sequence")})
            else:
                context.update({"reserved_operation_id": None, "head_sequence": None,
                                "queue_tail_operation_id": None})
            transaction.set(linkage.parent_ref, linkage.parent)
            if (linkage.save_ref is not None and linkage.save_operation is not None
                    and linkage.save_operation.get("state") not in {"completed", "failed"}):
                linkage.save_operation.update({
                    "state": "failed", "stage": "notification", "finished_at": now,
                    "updated_at": now, "status_updated_at": now,
                    "lease_owner": None, "lease_expires_at": None,
                    "error": {"code": "ack_delivery_failed", "category": "notification",
                              "sanitized_message": "The initial acknowledgement could not be delivered.",
                              "retryable": False, "service": "telegram", "stage": "notification",
                              "occurred_at": now, "failures": 1,
                              "operation_id": linkage.save_operation_id},
                })
                transaction.set(linkage.save_ref, linkage.save_operation)
        transaction.set(state.context_ref, context)
        return action

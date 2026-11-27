"""Fenced persistence boundary for router-confirmed Telegram saves."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Mapping

from google.cloud import firestore

from core.integrations.firestore.operation_queue import OPERATIONS_SUBCOLLECTION
from services.connectors.telegram.models import TelegramDraftState
from services.connectors.telegram.source_order import (
    TELEGRAM_RECEIVED_MESSAGE_ID_V1,
    order_message_ids,
)
from services.connectors.telegram.repository._common import (
    SESSIONS,
    _aware,
    _document_ref,
    _identifier,
    _integer,
    _numbered_retry_preview_binding_projection,
)


@dataclass(slots=True)
class _SaveConfirmationState:
    context_ref: Any
    operation_ref: Any
    draft_ref: Any
    manifest_ref: Any
    receipt_card_ref: Any | None
    receipt_card: dict[str, Any] | None
    receipt_control_ref: Any | None
    receipt_control: dict[str, Any] | None
    context: dict[str, Any]
    operation: dict[str, Any]
    draft: dict[str, Any]
    manifest: dict[str, Any] | None
    command: Mapping[str, Any]
    draft_id: str
    message_ids: list[int]
    manifest_path: str
    manifest_digest: str | None


def _manifest_digest(draft_id: str, message_ids: list[int]) -> str:
    """Compute the canonical digest for the captured ordered source IDs."""
    return hashlib.sha256(json.dumps(
        {"draft_id": draft_id, "message_ids": message_ids},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")).hexdigest()


def _valid_message_id_list(value: Any) -> bool:
    return (
        isinstance(value, list)
        and all(type(message_id) is int and message_id > 0 for message_id in value)
        and len(set(value)) == len(value)
    )


def _route_identity_matches(operation: Mapping[str, Any], draft_id: str) -> bool:
    """Check route kind and immutable draft/save identity before target reads."""
    route = operation.get("route_result")
    if route is not None and (
        not isinstance(route, Mapping)
        or route.get("kind") != "save"
        or route.get("target_draft_id") not in (None, draft_id)
    ):
        return False
    return (
        operation.get("target_draft_id") in (None, draft_id)
        and operation.get("save_operation_id") in (None, operation.get("operation_id"))
    )


def _route_targets_match(operation: Mapping[str, Any], draft: Mapping[str, Any]) -> bool:
    """Reject stored route targets that point away from the captured draft."""
    route = operation.get("route_result")
    target_fields = {
        "target_draft_id": draft.get("draft_id"),
        "target_dialog_number": draft.get("dialog_number"),
        "target_conversation_id": draft.get("conversation_id"),
        "target_doc_id": draft.get("doc_id"),
    }
    records = [operation]
    if isinstance(route, Mapping):
        records.append(route)
    return all(
        record.get(field) in (None, expected)
        for record in records
        for field, expected in target_fields.items()
    )


def _load_head_state(
    client: Any,
    transaction: Any,
    *,
    context_ref: Any,
    operation_ref: Any,
    context_id: str,
    operation_id: str,
    owner: str,
    fence: int,
    now: datetime,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]] | None:
    """Read and validate the live queue head and its server-bound command."""
    context_snapshot = context_ref.get(transaction=transaction)
    operation_snapshot = operation_ref.get(transaction=transaction)
    if not context_snapshot.exists or not operation_snapshot.exists:
        return None
    context = context_snapshot.to_dict() or {}
    operation = operation_snapshot.to_dict() or {}
    expiry = context.get("lock_expires_at")
    if (
        operation.get("operation_id") != operation_id
        or operation.get("state") != "running"
        or context.get("reserved_operation_id") != operation_id
        or context.get("active_operation_id") != operation_id
        or context.get("lock_owner") != owner
        or context.get("fence") != fence
        or not isinstance(expiry, datetime)
        or expiry <= now
    ):
        return None
    input_ref = operation.get("input_ref")
    path_parts = input_ref.split("/") if isinstance(input_ref, str) else []
    if len(path_parts) != 4 or path_parts[:3] != [SESSIONS, context_id, "commands"]:
        return None
    try:
        _identifier(path_parts[3], "command_id")
    except ValueError:
        return None
    command_ref = _document_ref(client, input_ref)
    command_snapshot = command_ref.get(transaction=transaction)
    if not command_snapshot.exists:
        return None
    command = command_snapshot.to_dict() or {}
    if (
        command.get("context_id") != context_id
        or command.get("operation_id") != operation_id
        or command.get("kind") not in {"freeform", "save"}
    ):
        return None
    return context, operation, command


def _load_seal_state(
    transaction: Any,
    *,
    client: Any,
    context_ref: Any,
    operation_ref: Any,
    context: dict[str, Any],
    operation: dict[str, Any],
    command: Mapping[str, Any],
    operation_id: str,
    context_id: str,
) -> _SaveConfirmationState | None:
    """Read the captured draft and manifest and validate their route binding."""
    draft_id = command.get("draft_id")
    message_ids = command.get("cutoff_message_ids")
    if not isinstance(draft_id, str) or not isinstance(message_ids, list) or not message_ids:
        return None
    try:
        _identifier(draft_id, "draft_id")
        captured_ids = [_integer(value, "message_id", minimum=1) for value in message_ids]
    except ValueError:
        return None
    if len(set(captured_ids)) != len(captured_ids) or not _route_identity_matches(operation, draft_id):
        return None

    draft_ref = context_ref.collection("drafts").document(draft_id)
    manifest_ref = draft_ref.collection("save_manifests").document(operation_id)
    draft_snapshot = draft_ref.get(transaction=transaction)
    manifest_snapshot = manifest_ref.get(transaction=transaction)
    if not draft_snapshot.exists:
        return None
    draft = draft_snapshot.to_dict() or {}
    manifest = manifest_snapshot.to_dict() or {} if manifest_snapshot.exists else None
    if draft.get("draft_id") != draft_id or not _route_targets_match(operation, draft):
        return None
    receipt_card_ref = receipt_control_ref = None
    receipt_card = receipt_control = None
    action_metadata = command.get("action_metadata")
    recovery_control = (
        action_metadata.get("numbered_retry_preview_binding")
        if isinstance(action_metadata, Mapping) else None
    )
    latest_id = context.get("latest_receipt_notification_id")
    if isinstance(recovery_control, Mapping):
        candidate_notification_id = action_metadata.get("notification_id")
        if (recovery_control == _numbered_retry_preview_binding_projection(
                draft.get("numbered_retry_preview_requirement") or {},
            )
                and isinstance(candidate_notification_id, str)):
            latest_id = candidate_notification_id
    if isinstance(latest_id, str):
        receipt_card_ref = client.collection("notification_outbox").document(latest_id)
        card_snapshot = receipt_card_ref.get(transaction=transaction)
        candidate = card_snapshot.to_dict() or {} if card_snapshot.exists else {}
        if (candidate.get("receipt_card") is True and candidate.get("context_id") == context_id
                and candidate.get("draft_id") == draft_id):
            receipt_card = candidate
            token = candidate.get("receipt_control_token")
            if isinstance(token, str) and token:
                receipt_control_ref = context_ref.collection("receipt_controls").document(token)
                control_snapshot = receipt_control_ref.get(transaction=transaction)
                receipt_control = (control_snapshot.to_dict() or {}
                                  if control_snapshot.exists else None)
    return _SaveConfirmationState(
        context_ref=context_ref,
        operation_ref=operation_ref,
        draft_ref=draft_ref,
        manifest_ref=manifest_ref,
        receipt_card_ref=receipt_card_ref,
        receipt_card=receipt_card,
        receipt_control_ref=receipt_control_ref,
        receipt_control=receipt_control,
        context=context,
        operation=operation,
        draft=draft,
        manifest=manifest,
        command=command,
        draft_id=draft_id,
        message_ids=captured_ids,
        manifest_path=f"{SESSIONS}/{context_id}/drafts/{draft_id}/save_manifests/{operation_id}",
        manifest_digest=None,
    )


def _matching_seal(state: _SaveConfirmationState, operation_id: str) -> bool:
    """Check whether the captured draft and manifest already prove this save."""
    draft, manifest = state.draft, state.manifest
    frozen_ids = draft.get("ordered_message_ids")
    manifest_ids = manifest.get("ordered_message_ids") if manifest is not None else None
    versioned = draft.get("order_version") == TELEGRAM_RECEIVED_MESSAGE_ID_V1
    same_composition = (
        _valid_message_id_list(frozen_ids) and _valid_message_id_list(manifest_ids)
        and (set(frozen_ids) == set(state.message_ids) if versioned
             else frozen_ids == state.message_ids)
    )
    exact_frozen_manifest = (
        _valid_message_id_list(frozen_ids) and frozen_ids == manifest_ids
        and draft.get("manifest_digest") == _manifest_digest(state.draft_id, manifest_ids)
        and manifest is not None
        and manifest.get("manifest_digest") == draft.get("manifest_digest")
    )
    recovery = draft.get("numbered_retry_preview_requirement")
    intent_matches = (
        draft.get("immutable_save_intent_id") == operation_id
        or (isinstance(recovery, Mapping)
            and recovery.get("save_intent_id") == draft.get("immutable_save_intent_id")
            and state.operation.get("save_intent_id") == recovery.get("save_intent_id"))
    )
    return (
        draft.get("state") == TelegramDraftState.PROCESSING.value
        and same_composition
        and exact_frozen_manifest
        and draft.get("manifest_ref") == state.manifest_path
        and draft.get("active_save_operation_id") == operation_id
        and intent_matches
        and manifest is not None
        and manifest.get("draft_id") == state.draft_id
        and manifest.get("save_operation_id") == operation_id
    )


def _captured_membership_matches(state: _SaveConfirmationState) -> bool:
    """Keep the accepted cutoff exact while allowing its v1 order to be canonicalized."""
    current = state.draft.get("ordered_message_ids")
    if not _valid_message_id_list(current) or len(current) != len(state.message_ids):
        return False
    if state.draft.get("order_version") == TELEGRAM_RECEIVED_MESSAGE_ID_V1:
        return set(current) == set(state.message_ids)
    return current == state.message_ids


def _route_is_bound(state: _SaveConfirmationState, operation_id: str) -> bool:
    """Check whether the existing save route and pending hint already agree."""
    route = state.operation.get("route_result") or {}
    return (
        state.operation.get("target_draft_id") == state.draft_id
        and state.operation.get("save_operation_id") == operation_id
        and route.get("kind") == "save"
        and route.get("target_draft_id") == state.draft_id
        and state.context.get("pending_save_operation_id") == operation_id
    )


def _receipt_save_binding_matches(
    state: _SaveConfirmationState, operation_id: str,
    *, action: Mapping[str, Any], control: Mapping[str, Any],
    composition_sha256: str,
) -> bool:
    """Recheck the consumed callback and its saving card before first sealing."""
    card = state.receipt_card
    if card is None:
        return False
    token = action.get("control_token")
    notification_id = action.get("notification_id")
    revision = action.get("card_revision")
    return bool(
        isinstance(token, str) and token
        and isinstance(notification_id, str) and notification_id
        and type(revision) is int and revision > 0
        and action.get("action") == "receipt_save"
        and state.operation.get("typed_action") == action
        and action.get("draft_id") == state.draft_id
        and action.get("user_id") == state.command.get("user_id")
        and action.get("user_id") == card.get("receipt_owner_user_id")
        and action.get("user_id") == control.get("owner_user_id")
        and control.get("state") == "consumed"
        and control.get("action") == "save"
        and control.get("token") == token
        and control.get("context_id") == state.command.get("context_id")
        and control.get("notification_id") == notification_id
        and control.get("draft_id") == state.draft_id
        and control.get("dialog_number") == action.get("dialog_number")
        and control.get("dialog_number") == state.draft.get("dialog_number")
        and control.get("composition_sha256") == composition_sha256
        and control.get("issued_revision") == revision
        and control.get("operation_id") == operation_id
        and state.context.get("latest_receipt_notification_id") == notification_id
        and card.get("notification_id") == notification_id
        and card.get("receipt_card") is True
        and card.get("context_id") == control.get("context_id")
        and card.get("draft_id") == state.draft_id
        and card.get("dialog_number") == action.get("dialog_number")
        and card.get("message_id") == action.get("card_message_id")
        and card.get("revision") == revision + 1
        and card.get("save_operation_id") == operation_id
        and card.get("operation_id") == operation_id
        and card.get("receipt_control_token") is None
        and card.get("chat_id") == state.context.get("chat_id")
        and card.get("thread_id") == state.context.get("thread_id")
    )


def _numbered_retry_receipt_save_binding_matches(
    state: _SaveConfirmationState, operation_id: str,
    *, action: Mapping[str, Any], control: Mapping[str, Any],
    composition_sha256: str,
) -> bool:
    """Verify a recovered-draft Save control that does not own chat-wide focus."""
    binding = state.draft.get("numbered_retry_preview_requirement")
    card = state.receipt_card
    return bool(
        isinstance(binding, Mapping) and card is not None
        and binding.get("state") == "ready"
        and binding.get("context_id") == state.command.get("context_id")
        and binding.get("draft_id") == state.draft_id
        and binding.get("manifest_digest") == state.draft.get("manifest_digest")
        and binding.get("ordered_message_ids") == state.draft.get("ordered_message_ids")
        and binding.get("save_intent_id") == state.draft.get("immutable_save_intent_id")
        and binding.get("composition_sha256") == composition_sha256
        and state.command.get("numbered_retry_preview_binding")
            == _numbered_retry_preview_binding_projection(binding)
        and state.operation.get("typed_action") == action
        and action.get("action") == "receipt_save"
        and action.get("notification_id") == card.get("notification_id")
        and action.get("draft_id") == state.draft_id
        and action.get("dialog_number") == state.draft.get("dialog_number")
        and action.get("user_id") == state.command.get("user_id")
        and action.get("user_id") == card.get("receipt_owner_user_id")
        and action.get("card_message_id") == card.get("message_id")
        and card.get("revision") == action.get("card_revision", 0) + 1
        and card.get("numbered_retry_save_control") is True
        and card.get("receipt_card") is True
        and card.get("context_id") == state.command.get("context_id")
        and card.get("draft_id") == state.draft_id
        and card.get("chat_id") == state.context.get("chat_id")
        and card.get("thread_id") == state.context.get("thread_id")
        and card.get("receipt_composition_sha256") == composition_sha256
        and card.get("receipt_control_token") is None
        and card.get("save_operation_id") == operation_id
        and action.get("card_revision") == control.get("issued_revision")
        and control.get("state") == "consumed"
        and control.get("action") == "save"
        and control.get("token") == action.get("control_token")
        and control.get("context_id") == state.command.get("context_id")
        and control.get("notification_id") == card.get("notification_id")
        and control.get("draft_id") == state.draft_id
        and control.get("dialog_number") == state.draft.get("dialog_number")
        and control.get("owner_user_id") == action.get("user_id")
        and control.get("composition_sha256") == composition_sha256
        and control.get("numbered_retry_preview_binding")
            == _numbered_retry_preview_binding_projection(binding)
        and control.get("operation_id") == operation_id
    )


def _versioned_preview_save_matches(
    state: _SaveConfirmationState,
    *,
    repository: Any,
    transaction: Any,
    context_id: str,
    operation_id: str,
) -> bool:
    """Validate current preview readiness and any native Save receipt at first seal."""
    command = state.command
    numbered_recovery = state.draft.get("numbered_retry_preview_requirement")
    recovery_enabled = bool(
        isinstance(numbered_recovery, Mapping)
        and numbered_recovery.get("context_id") == context_id
        and numbered_recovery.get("draft_id") == state.draft_id
        and numbered_recovery.get("dialog_number") == state.draft.get("dialog_number")
        and numbered_recovery.get("manifest_digest") == state.draft.get("manifest_digest")
        and numbered_recovery.get("ordered_message_ids") == state.draft.get("ordered_message_ids")
        and numbered_recovery.get("save_intent_id") == state.draft.get("immutable_save_intent_id")
        and numbered_recovery.get("state") in {"awaiting_preview", "ready"}
        and state.draft.get("state") in {"collecting", "processing"}
        and state.draft.get("active_save_operation_id")
            == numbered_recovery.get("retry_operation_id")
        and command.get("numbered_retry_preview_binding")
            == _numbered_retry_preview_binding_projection(numbered_recovery)
        and command.get("cutoff_message_ids") == numbered_recovery.get("ordered_message_ids")
    )
    if (
        (state.draft.get("audio_preview_version") != 1 and not recovery_enabled)
        or command.get("observed_preview_ready") is not True
        or not isinstance(command.get("observed_preview_composition_sha256"), str)
        or (not recovery_enabled and (
            state.context.get("active_draft_id") != state.draft_id
            or state.context.get("draft_status") != TelegramDraftState.COLLECTING.value
        ))
    ):
        return False

    from services.connectors.telegram.repository._notifications.preview import (
        _read_audio_preview_readiness_in_transaction,
    )

    preview = _read_audio_preview_readiness_in_transaction(
        repository, transaction, context_id=context_id, draft_id=state.draft_id,
        context=state.context, draft=state.draft,
        allow_numbered_recovery=recovery_enabled,
    )
    observed_composition = command.get("observed_preview_composition_sha256")
    if (
        not preview.get("ready")
        or preview.get("composition_sha256") != observed_composition
    ):
        return False

    action = command.get("action_metadata")
    typed_action = state.operation.get("typed_action")
    if recovery_enabled and command.get("kind") == "save":
        if (not isinstance(action, Mapping) or not isinstance(typed_action, Mapping)
                or dict(action) != dict(typed_action)
                or action.get("numbered_retry_preview_binding")
                    != _numbered_retry_preview_binding_projection(numbered_recovery)):
            return False
        token = action.get("control_token")
        if not isinstance(token, str) or not token:
            return False
        control_ref = state.context_ref.collection("receipt_controls").document(token)
        control_snapshot = control_ref.get(transaction=transaction)
        control = control_snapshot.to_dict() or {} if control_snapshot.exists else {}
        return _numbered_retry_receipt_save_binding_matches(
            state, operation_id, action=action, control=control,
            composition_sha256=observed_composition,
        )
    if command.get("kind") == "save":
        if (
            not isinstance(action, Mapping)
            or not isinstance(typed_action, Mapping)
            or dict(action) != dict(typed_action)
            or action.get("action") != "receipt_save"
        ):
            return False
        token = action.get("control_token")
        if not isinstance(token, str) or not token:
            return False
        control_ref = state.context_ref.collection("receipt_controls").document(token)
        control_snapshot = control_ref.get(transaction=transaction)
        control = control_snapshot.to_dict() or {} if control_snapshot.exists else {}
        return _receipt_save_binding_matches(
            state, operation_id, action=action, control=control,
            composition_sha256=observed_composition,
        )
    if command.get("kind") == "freeform":
        return action is None and typed_action is None
    return False


def _persist_confirmation(
    transaction: Any,
    *,
    state: _SaveConfirmationState,
    repository: Any,
    context_id: str,
    operation_id: str,
    now: datetime,
) -> bool:
    """Persist an exact seal or bind missing route links on a verified legacy seal."""
    if _matching_seal(state, operation_id):
        if _route_is_bound(state, operation_id):
            return True
        route = dict(state.operation.get("route_result") or {})
        route.update({"kind": "save", "target_draft_id": state.draft_id})
        state.operation.update({
            "target_draft_id": state.draft_id,
            "save_operation_id": operation_id,
            "route_result": route,
        })
        state.context["pending_save_operation_id"] = operation_id
        transaction.set(state.operation_ref, state.operation)
        transaction.set(state.context_ref, state.context)
        return True

    if (
        (state.draft.get("state") != TelegramDraftState.COLLECTING.value
         and not isinstance(state.draft.get("numbered_retry_preview_requirement"), Mapping))
        or not _captured_membership_matches(state)
        or state.manifest is not None
        or (not isinstance(state.draft.get("numbered_retry_preview_requirement"), Mapping)
            and (state.draft.get("manifest_ref") is not None
                 or state.draft.get("manifest_digest") is not None
                 or state.draft.get("active_save_operation_id") is not None
                 or state.draft.get("immutable_save_intent_id") is not None))
    ):
        return False

    recovery_binding = state.draft.get("numbered_retry_preview_requirement")
    numbered_recovery = isinstance(recovery_binding, Mapping)
    if numbered_recovery and not _versioned_preview_save_matches(
        state, repository=repository, transaction=transaction,
        context_id=context_id, operation_id=operation_id,
    ):
        return False

    observed_preview = (
        "observed_preview_ready" in state.command
        or "observed_preview_composition_sha256" in state.command
    )
    if (state.draft.get("audio_preview_version") == 1 or observed_preview) and not numbered_recovery and not (
        _versioned_preview_save_matches(
            state, repository=repository, transaction=transaction,
            context_id=context_id, operation_id=operation_id,
        )
    ):
        return False

    # Older accepted commands may still carry the FIFO cutoff. Preserve that
    # command record, but canonicalize its identical composition on first seal.
    state.message_ids = order_message_ids(
        state.message_ids, order_version=state.draft.get("order_version"),
    )
    state.manifest_digest = _manifest_digest(state.draft_id, state.message_ids)

    route = dict(state.operation.get("route_result") or {})
    route.update({"kind": "save", "target_draft_id": state.draft_id})
    state.operation.update({
        "target_draft_id": state.draft_id,
        "save_operation_id": operation_id,
        "route_result": route,
    })
    original_intent_id = (
        recovery_binding.get("save_intent_id") if numbered_recovery else operation_id
    )
    state.draft.update({
        "state": TelegramDraftState.PROCESSING.value,
        "ordered_message_ids": state.message_ids,
        "sealed_at": now,
        "manifest_ref": state.manifest_path,
        "manifest_digest": state.manifest_digest,
        "active_save_operation_id": operation_id,
        "immutable_save_intent_id": original_intent_id,
    })
    if state.context.get("active_draft_id") == state.draft_id:
        state.context.update({"active_draft_id": None, "draft_status": None})
    state.context["pending_save_operation_id"] = operation_id
    if numbered_recovery:
        state.operation["save_intent_id"] = original_intent_id
        state.operation["numbered_retry_preview_binding"] = dict(recovery_binding)
    if state.receipt_card is not None and state.receipt_card_ref is not None:
        card = state.receipt_card
        state.operation["receipt_card_notification_id"] = card["notification_id"]
        if card.get("save_operation_id") != operation_id:
            revision = _integer(card.get("revision", 1), "revision", minimum=1) + 1
            card.update({
                "body": f"Dialog #{state.draft.get('dialog_number')}: Saving…",
                "reply_markup": {"inline_keyboard": []},
                "receipt_control_token": None,
                "receipt_control_owner_user_id": None,
                "save_operation_id": operation_id,
                "operation_id": operation_id,
                "revision": revision,
                "desired_status_revision": revision,
                "state": card.get("state") if card.get("in_flight_attempt_id") else "pending",
                "delivered_at": None,
                "updated_at": now,
            })
            transaction.set(state.receipt_card_ref, card)
            if state.receipt_control_ref is not None and state.receipt_control is not None:
                transaction.update(state.receipt_control_ref, {
                    "state": "consumed", "operation_id": operation_id,
                    "consumed_at": now,
                })
    transaction.set(state.manifest_ref, {
        "draft_id": state.draft_id,
        "ordered_message_ids": state.message_ids,
        "manifest_digest": state.manifest_digest,
        "save_operation_id": operation_id,
        "sealed_at": now,
    })
    transaction.set(state.draft_ref, state.draft)
    transaction.set(state.operation_ref, state.operation)
    transaction.set(state.context_ref, state.context)
    return True


class _TelegramSaveCommandMixin:
    """Seal only a candidate confirmed by a trusted structured router result."""

    def confirm_save_command(
        self,
        context_id: str,
        operation_id: str,
        *,
        owner: str,
        fence: int,
        now: datetime,
    ) -> bool:
        """Bind a live queue head to its captured nonempty draft and seal atomically."""
        context_id = _identifier(context_id, "context_id")
        operation_id = _identifier(operation_id, "operation_id")
        if not isinstance(owner, str) or not owner:
            raise ValueError("owner must be a non-empty string")
        fence = _integer(fence, "fence", minimum=1)
        now = _aware(now, "now")
        context_ref = self.client.collection(SESSIONS).document(context_id)
        operation_ref = context_ref.collection(OPERATIONS_SUBCOLLECTION).document(operation_id)

        @firestore.transactional
        def _txn(transaction: firestore.Transaction) -> bool:
            head = _load_head_state(
                self.client, transaction, context_ref=context_ref, operation_ref=operation_ref,
                context_id=context_id, operation_id=operation_id, owner=owner, fence=fence, now=now,
            )
            if head is None:
                return False
            context, operation, command = head
            state = _load_seal_state(
                transaction, client=self.client,
                context_ref=context_ref, operation_ref=operation_ref,
                context=context, operation=operation, command=command,
                operation_id=operation_id, context_id=context_id,
            )
            if state is None:
                return False
            return _persist_confirmation(
                transaction, state=state, repository=self, context_id=context_id,
                operation_id=operation_id, now=now,
            )

        return _txn(self.client.transaction(max_attempts=5))


__all__ = ["_TelegramSaveCommandMixin"]

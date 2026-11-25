"""Fenced persistence tests for structured-router save confirmation."""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timedelta, timezone
import hashlib
import json

import pytest

from core.integrations.firestore.operation_queue import claim_head
from services.connectors.telegram.commands import parse_command
from services.connectors.telegram.repository import SESSIONS, TelegramRepository


pytestmark = pytest.mark.offline
NOW = datetime(2026, 10, 22, tzinfo=timezone.utc)


def _setup(firestore_fake, *, with_source=True):
    client = firestore_fake.client_class()
    repository = TelegramRepository(client=client)
    if with_source:
        forward = repository.accept_forward(
            1, chat_id=42, message={"message_id": 101, "text": "captured source"}, now=NOW,
        )
        draft_id = forward.draft_id
    else:
        forward = None
        draft_id = None
    accepted = repository.accept_command(
        2, chat_id=42, user_id=7, command=parse_command('"save"'), now=NOW,
    )
    context_ref = client.collection(SESSIONS).document(accepted.context_id)
    lease = claim_head(client, context_ref, owner="router-worker", now=NOW)
    assert lease is not None
    return client, repository, accepted, context_ref, lease, draft_id


def _all_documents(firestore_fake):
    return deepcopy(firestore_fake.documents)


def test_confirmation_seals_only_the_captured_candidate_and_replays_idempotently(firestore_fake):
    client, repository, accepted, context_ref, lease, draft_id = _setup(firestore_fake)
    context_ref.update({"active_draft_id": "newer", "draft_status": "collecting",
                        "selected_dialog_number": 9, "selection_sequence": 12,
                        "pending_save_operation_id": "stale-save-operation"})
    context_ref.collection("drafts").document("newer").set({
        "draft_id": "newer", "state": "collecting", "ordered_message_ids": [202],
    })
    stale_child = repository.accept_command(
        3, chat_id=42, user_id=7, command=parse_command("keep this snapshot"), now=NOW,
    )
    stale_child_command_ref = context_ref.collection("commands").document("3")
    stale_child_snapshot = stale_child_command_ref.get().to_dict()
    assert "pending_save_candidate_operation_id" not in stale_child_snapshot
    assert repository.confirm_save_command(
        accepted.context_id, lease.operation_id, owner=lease.owner, fence=lease.fence, now=NOW,
    ) is True
    draft = repository.get_draft(accepted.context_id, draft_id)
    assert draft["state"] == "processing"
    assert draft["ordered_message_ids"] == [101]
    assert draft["active_save_operation_id"] == lease.operation_id
    assert draft["immutable_save_intent_id"] == lease.operation_id
    assert context_ref.get().to_dict()["active_draft_id"] == "newer"
    assert context_ref.get().to_dict()["selected_dialog_number"] == 9
    assert context_ref.get().to_dict()["pending_save_operation_id"] == lease.operation_id
    assert stale_child_command_ref.get().to_dict() == stale_child_snapshot
    assert stale_child.operation_id != lease.operation_id
    operation = context_ref.collection("operations").document(lease.operation_id).get().to_dict()
    assert operation["route_result"] == {"kind": "save", "target_draft_id": draft_id}
    assert operation["target_draft_id"] == draft_id
    assert context_ref.get().to_dict()["pending_save_operation_id"] == lease.operation_id
    following = repository.accept_command(
        4, chat_id=42, user_id=7, command=parse_command("move last"), now=NOW,
    )
    candidate = context_ref.collection("operations").document(following.operation_id).get().to_dict()
    assert candidate["predecessor_operation_id"] == stale_child.operation_id
    assert candidate["pending_save_candidate_operation_id"] == lease.operation_id

    manifest_ref = context_ref.collection("drafts").document(draft_id).collection(
        "save_manifests"
    ).document(lease.operation_id)
    before = manifest_ref.get().to_dict()
    assert repository.confirm_save_command(
        accepted.context_id, lease.operation_id, owner=lease.owner, fence=lease.fence, now=NOW,
    ) is True
    assert manifest_ref.get().to_dict() == before
    assert repository.get_draft(accepted.context_id, draft_id)["sealed_at"] == NOW


def test_freeform_save_seal_disables_the_latest_receipt_control_on_the_same_card(firestore_fake):
    client = firestore_fake.client_class()
    repository = TelegramRepository(client=client)
    forward = repository.accept_forward(
        101, chat_id=42, user_id=7, message={"message_id": 201, "text": "captured source"},
        now=NOW,
    )
    repository.refresh_receipt_card(forward.notification_id, now=NOW + timedelta(seconds=2))
    card = repository.get_notification(forward.notification_id)
    card["message_id"] = 901
    client.collection("notification_outbox").document(forward.notification_id).set(card)
    accepted = repository.accept_command(
        102, chat_id=42, user_id=7, command=parse_command("save this dialog"),
        now=NOW + timedelta(seconds=2),
    )
    context_ref = client.collection(SESSIONS).document(accepted.context_id)
    lease = claim_head(client, context_ref, owner="router-worker", now=NOW + timedelta(seconds=2))
    assert lease is not None

    assert repository.confirm_save_command(
        accepted.context_id, lease.operation_id, owner=lease.owner, fence=lease.fence,
        now=NOW + timedelta(seconds=2),
    ) is True

    updated = repository.get_notification(forward.notification_id)
    operation = context_ref.collection("operations").document(lease.operation_id).get().to_dict()
    control = context_ref.collection("receipt_controls").document(
        card["receipt_control_token"],
    ).get().to_dict()
    assert updated["body"] == "Dialog #1: Saving…"
    assert updated["reply_markup"] == {"inline_keyboard": []}
    assert updated["receipt_control_token"] is None
    assert updated["save_operation_id"] == lease.operation_id
    assert operation["receipt_card_notification_id"] == forward.notification_id
    assert control["state"] == "consumed"

    class Telegram:
        def __init__(self):
            self.edited = []

        async def edit_message_text(self, chat_id, message_id, text, **kwargs):
            self.edited.append((chat_id, message_id, text, kwargs.get("reply_markup")))
            return {"message_id": message_id}

    from services.connectors.telegram.notifications import TelegramNotificationPublisher
    telegram = Telegram()
    publisher = TelegramNotificationPublisher(
        repository, telegram, clock=lambda: NOW + timedelta(seconds=3),
    )
    import asyncio
    from tests.services.connectors.telegram.test_notifications import _run
    assert _run(publisher.publish(forward.notification_id)) == "delivered"
    assert len(telegram.edited) == 1
    assert telegram.edited[0][:2] == (card["chat_id"], card["message_id"])
    assert telegram.edited[0][2] == updated["body"]
    assert telegram.edited[0][3] == {"inline_keyboard": []}


def test_routed_command_candidate_cleanup_preserves_save_cutoff_and_confirmation(firestore_fake):
    client, repository, accepted, context_ref, lease, draft_id = _setup(firestore_fake)
    command_ref = context_ref.collection("commands").document("2")
    original = command_ref.get().to_dict()
    raw_candidate = original["candidate"]

    assert repository.persist_route(
        lease.operation_id,
        {
            "status": "ok", "kind": "save", "target_draft_id": draft_id,
            "text": raw_candidate, "substantive_text": raw_candidate,
        },
        context_id=accepted.context_id, owner=lease.owner,
        fence=lease.fence, now=NOW,
    ) is True
    operation = context_ref.collection("operations").document(lease.operation_id).get().to_dict()
    assert operation["route_control"] == {
        "status": "ok", "kind": "save", "target_draft_id": draft_id,
    }
    assert raw_candidate not in repr(operation["route_control"])
    assert "route_result" not in operation
    assert command_ref.get().to_dict()["candidate"] == raw_candidate
    same_route = {
        "status": "ok", "kind": "save", "target_draft_id": draft_id,
    }
    assert repository.persist_route(
        lease.operation_id, same_route, context_id=accepted.context_id,
        owner=lease.owner, fence=lease.fence, now=NOW,
    ) is True
    assert repository.persist_route(
        lease.operation_id,
        {**same_route, "status": "success"},
        context_id=accepted.context_id, owner=lease.owner,
        fence=lease.fence, now=NOW,
    ) is False
    assert repository.persist_route(
        lease.operation_id,
        {**same_route, "target_doc_id": "different-target"},
        context_id=accepted.context_id, owner=lease.owner,
        fence=lease.fence, now=NOW,
    ) is False

    assert repository.clear_command_candidate(
        accepted.context_id, lease.operation_id, owner=lease.owner,
        fence=lease.fence, now=NOW,
    ) is True
    cleared = command_ref.get().to_dict()
    assert "candidate" not in cleared
    for field in (
        "kind", "draft_id", "cutoff_message_ids", "cutoff_intake_sequence",
        "operation_id", "context_id", "update_id",
    ):
        assert cleared[field] == original[field]

    assert repository.clear_command_candidate(
        accepted.context_id, lease.operation_id, owner=lease.owner,
        fence=lease.fence, now=NOW,
    ) is True
    assert repository.confirm_save_command(
        accepted.context_id, lease.operation_id, owner=lease.owner,
        fence=lease.fence, now=NOW,
    ) is True
    confirmed = context_ref.collection("operations").document(lease.operation_id).get().to_dict()
    assert confirmed["route_result"] == {"kind": "save", "target_draft_id": draft_id}


@pytest.mark.parametrize("failure", [
    "uncommitted", "invalid_route", "wrong_owner", "wrong_fence", "expired",
    "malformed_route", "persistence_failure",
])
def test_candidate_cleanup_fails_closed_and_retains_command_text(firestore_fake, failure):
    client, repository, accepted, context_ref, lease, draft_id = _setup(firestore_fake)
    command_ref = context_ref.collection("commands").document("2")
    candidate = command_ref.get().to_dict()["candidate"]

    if failure == "invalid_route":
        assert repository.persist_route(
            lease.operation_id, {"status": "invalid_route", "kind": "save"},
            context_id=accepted.context_id, owner=lease.owner,
            fence=lease.fence, now=NOW,
        ) is True
    elif failure == "malformed_route":
        with pytest.raises(ValueError):
            repository.persist_route(
                lease.operation_id,
                {"status": "ok", "kind": []},
                context_id=accepted.context_id, owner=lease.owner,
                fence=lease.fence, now=NOW,
            )
    elif failure == "persistence_failure":
        firestore_fake.fail_next(
            "commit", path=f"telegram_sessions/{accepted.context_id}/operations/{lease.operation_id}",
        )
        with pytest.raises(RuntimeError):
            repository.persist_route(
                lease.operation_id, {"status": "ok", "kind": "save"},
                context_id=accepted.context_id, owner=lease.owner,
                fence=lease.fence, now=NOW,
            )
    elif failure != "uncommitted":
        assert repository.persist_route(
            lease.operation_id, {"status": "ok", "kind": "save"},
            context_id=accepted.context_id, owner=lease.owner,
            fence=lease.fence, now=NOW,
        ) is True

    owner, fence, now = lease.owner, lease.fence, NOW
    if failure == "wrong_owner":
        owner = "stale-worker"
    elif failure == "wrong_fence":
        fence += 1
    elif failure == "expired":
        now = NOW + timedelta(minutes=10)
    assert repository.clear_command_candidate(
        accepted.context_id, lease.operation_id, owner=owner,
        fence=fence, now=now,
    ) is False
    assert command_ref.get().to_dict()["candidate"] == candidate
    if failure == "invalid_route":
        assert repository.persist_route(
            lease.operation_id, {"status": "ok", "kind": "save"},
            context_id=accepted.context_id, owner=lease.owner,
            fence=lease.fence, now=NOW,
        ) is True
        assert repository.clear_command_candidate(
            accepted.context_id, lease.operation_id, owner=lease.owner,
            fence=lease.fence, now=NOW,
        ) is True
        assert "candidate" not in command_ref.get().to_dict()


@pytest.mark.parametrize("failure", [
    "wrong_owner", "wrong_fence", "expired", "changed_sources", "route_conflict",
    "terminal_operation", "non_head_operation", "foreign_input_ref", "mismatched_command",
    "manifest_conflict", "target_draft_conflict", "target_dialog_conflict",
    "target_conversation_conflict", "target_doc_conflict",
])
def test_rejected_confirmation_is_write_free(firestore_fake, failure):
    client, repository, accepted, context_ref, lease, draft_id = _setup(firestore_fake)
    confirm_now = NOW
    owner, fence = lease.owner, lease.fence
    if failure == "wrong_owner":
        owner = "other-worker"
    elif failure == "wrong_fence":
        fence += 1
    elif failure == "expired":
        confirm_now = lease.expires_at + timedelta(seconds=1)
    elif failure == "changed_sources":
        context_ref.collection("drafts").document(draft_id).update({"ordered_message_ids": [999]})
    elif failure == "route_conflict":
        context_ref.collection("operations").document(lease.operation_id).update({
            "route_result": {"kind": "freeform", "target_draft_id": draft_id},
        })
    elif failure == "terminal_operation":
        context_ref.collection("operations").document(lease.operation_id).update({"state": "completed"})
    elif failure == "non_head_operation":
        child = repository.accept_command(
            9, chat_id=42, user_id=7, command=parse_command("queued"), now=NOW,
        )
        context_ref.update({"reserved_operation_id": child.operation_id})
    elif failure == "foreign_input_ref":
        context_ref.collection("operations").document(lease.operation_id).update({
            "input_ref": "telegram_sessions/foreign_context/commands/2",
        })
    elif failure == "mismatched_command":
        context_ref.collection("commands").document("2").update({"operation_id": "foreign-op"})
    elif failure == "manifest_conflict":
        context_ref.collection("drafts").document(draft_id).collection(
            "save_manifests"
        ).document(lease.operation_id).set({"manifest_digest": "foreign-manifest"})
    elif failure.startswith("target_"):
        field, value = {
            "target_draft_conflict": ("target_draft_id", "foreign-draft"),
            "target_dialog_conflict": ("target_dialog_number", 999),
            "target_conversation_conflict": ("target_conversation_id", "foreign-conversation"),
            "target_doc_conflict": ("target_doc_id", "foreign-doc"),
        }[failure]
        context_ref.collection("operations").document(lease.operation_id).update({
            "route_result": {"kind": "save", field: value},
        })
    before = _all_documents(firestore_fake)

    assert repository.confirm_save_command(
        accepted.context_id, lease.operation_id, owner=owner, fence=fence, now=confirm_now,
    ) is False
    assert firestore_fake.documents == before


def test_empty_candidate_confirmation_creates_no_draft_or_manifest(firestore_fake):
    client, repository, accepted, context_ref, lease, _ = _setup(firestore_fake, with_source=False)
    before = _all_documents(firestore_fake)

    assert repository.confirm_save_command(
        accepted.context_id, lease.operation_id, owner=lease.owner, fence=lease.fence, now=NOW,
    ) is False
    assert firestore_fake.documents == before


def test_matching_legacy_seal_binds_missing_route_without_rewriting_progress(firestore_fake):
    client, repository, accepted, context_ref, lease, draft_id = _setup(firestore_fake)
    draft_ref = context_ref.collection("drafts").document(draft_id)
    draft = draft_ref.get().to_dict()
    digest = hashlib.sha256(json.dumps(
        {"draft_id": draft_id, "message_ids": [101]},
        sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")).hexdigest()
    manifest_ref = draft_ref.collection("save_manifests").document(lease.operation_id)
    manifest_path = (
        f"{SESSIONS}/{accepted.context_id}/drafts/{draft_id}/save_manifests/{lease.operation_id}"
    )
    draft.update({
        "state": "processing", "sealed_at": NOW, "manifest_ref": manifest_path,
        "manifest_digest": digest, "active_save_operation_id": lease.operation_id,
        "immutable_save_intent_id": lease.operation_id, "doc_id": "existing-doc",
        "prepared_count": 3, "required_audio_count": 1, "completed_audio_ids": [101],
        "context_capacity": 25, "preparation_digest": "preserve-preparation",
    })
    manifest = {
        "draft_id": draft_id, "ordered_message_ids": [101], "manifest_digest": digest,
        "save_operation_id": lease.operation_id, "sealed_at": NOW,
    }
    draft_ref.set(draft)
    manifest_ref.set(manifest)
    context_ref.update({"pending_save_operation_id": "stale-save-operation"})
    operation_ref = context_ref.collection("operations").document(lease.operation_id)
    operation_ref.update({
        "target_doc_id": "existing-doc",
        "target_dialog_number": draft["dialog_number"],
        "target_conversation_id": draft["conversation_id"],
    })
    before_draft = draft_ref.get().to_dict()
    before_manifest = manifest_ref.get().to_dict()

    assert repository.confirm_save_command(
        accepted.context_id, lease.operation_id, owner=lease.owner, fence=lease.fence, now=NOW,
    ) is True
    assert draft_ref.get().to_dict() == before_draft
    assert manifest_ref.get().to_dict() == before_manifest
    operation = operation_ref.get().to_dict()
    assert operation["route_result"] == {"kind": "save", "target_draft_id": draft_id}
    assert operation["target_doc_id"] == "existing-doc"
    assert context_ref.get().to_dict()["pending_save_operation_id"] == lease.operation_id


@pytest.mark.offline
def test_early_freeform_save_remains_no_save_after_preview_finishes(
    firestore_fake, sdk_fakes, monkeypatch,
):
    """Late routing cannot turn a pre-preview Save command into a delayed save."""
    from core.integrations.firestore.operation_queue import claim_head, complete_head
    from services.connectors.telegram.commands import parse_command
    from tests.services.connectors.telegram.test_audio_preview import (
        _PreviewSystem, _accepted_draft, _assert_no_pre_save_analysis,
        _forward, _queue_transcript,
    )

    system = _PreviewSystem(
        firestore_fake=firestore_fake, sdk_fakes=sdk_fakes, monkeypatch=monkeypatch,
    )
    app = system.add_worker_app()
    assert system.webhook(app, _forward(
        801, 1801, kind="audio", file_id="audio-801",
    )).status_code == 200
    context_id, draft_id = _accepted_draft(system, [801])
    system.drain_deliveries()

    early = system.repository.accept_command(
        1802, chat_id=77, user_id=7, thread_id=5,
        command=parse_command("save"), now=system.clock(),
    )
    context_ref = system.db.collection("telegram_sessions").document(context_id)

    _queue_transcript(sdk_fakes, "early save must not be deferred")
    assert system.dispatch_source(801, app).status_code == 200
    from tests.services.connectors.telegram.test_notifications import _drive_preview_deliveries
    _drive_preview_deliveries(system, app)
    from tests.services.connectors.telegram.test_audio_preview import _assert_transcript
    assert _assert_transcript(system.repository, context_id, draft_id, 801) == (
        "early save must not be deferred"
    )
    assert [payload["text"] for payload in system.replies_to(801)] == [
        "early save must not be deferred",
    ]

    ready_card = system.latest_card(context_id)
    assert ready_card is not None
    assert ready_card["reply_markup"]["inline_keyboard"][0][0]["text"] == "Save"
    early_lease = claim_head(system.db, context_ref, owner="early-save-router", now=system.clock())
    assert early_lease is not None and early_lease.operation_id == early.operation_id

    # Route the exact command accepted before the transcript receipt. Its
    # original intake snapshot must keep the no-save outcome after preview.
    assert system.repository.confirm_save_command(
        context_id, early.operation_id, owner=early_lease.owner,
        fence=early_lease.fence, now=system.clock(),
    ) is False
    draft_ref = context_ref.collection("drafts").document(draft_id)
    assert list(draft_ref.collection("save_manifests").stream()) == []
    assert draft_ref.get().to_dict().get("state") == "collecting"
    assert system.repository.get_context(context_id).get("pending_save_operation_id") is None
    _assert_no_pre_save_analysis(system, expected_audio_calls=1)

    assert complete_head(
        system.db, context_ref, operation_id=early.operation_id,
        owner=early_lease.owner, fence=early_lease.fence, now=system.clock(),
    ) is True
    fresh = system.repository.accept_command(
        1803, chat_id=77, user_id=7, thread_id=5,
        command=parse_command("save"), now=system.clock(),
    )
    fresh_lease = claim_head(
        system.db, context_ref, owner="fresh-save-router", now=system.clock(),
    )
    assert fresh_lease is not None and fresh_lease.operation_id == fresh.operation_id
    assert system.repository.confirm_save_command(
        context_id, fresh.operation_id, owner=fresh_lease.owner,
        fence=fresh_lease.fence, now=system.clock(),
    ) is True
    assert draft_ref.get().to_dict().get("state") == "processing"
    assert list(draft_ref.collection("save_manifests").stream())


@pytest.mark.offline
def test_preview_late_audio_rejects_old_save_action_and_keeps_one_current_control(
    firestore_fake, sdk_fakes, monkeypatch,
):
    from tests.services.connectors.telegram.test_audio_preview import (
        _PreviewSystem, _accepted_draft, _forward, _queue_transcript,
    )
    from tests.services.connectors.telegram.test_notifications import _drive_preview_deliveries

    system = _PreviewSystem(
        firestore_fake=firestore_fake, sdk_fakes=sdk_fakes, monkeypatch=monkeypatch,
    )
    app = system.add_worker_app()
    assert system.webhook(app, _forward(
        903, 1903, kind="audio", file_id="audio-C", date=1_793_200_000,
    )).status_code == 200
    context_id, draft_id = _accepted_draft(system, [903])
    system.drain_deliveries()
    _queue_transcript(sdk_fakes, "C transcript")
    assert system.dispatch_source(903, app).status_code == 200
    _drive_preview_deliveries(system, app)

    old_card = system.latest_card(context_id)
    assert old_card is not None
    assert old_card["reply_markup"]["inline_keyboard"][0][0]["text"] == "Save"
    old_token = old_card["receipt_control_token"]
    old_card_message_id = old_card["message_id"]

    assert system.webhook(app, _forward(
        902, 1902, kind="audio", file_id="audio-B", date=1_793_200_000,
    )).status_code == 200
    assert _accepted_draft(system, [902, 903]) == (context_id, draft_id)
    system.drain_deliveries()
    waiting = system.latest_card(context_id)
    assert waiting is not None
    assert waiting.get("receipt_control_token") is None
    assert "Save" not in repr(waiting.get("reply_markup"))

    stale = {
        "update_id": 2901,
        "callback_query": {
            "id": "old-preview-save", "from": {"id": 7},
            "message": {
                "message_id": old_card_message_id, "date": 1_793_000_000,
                "chat": {"id": 77, "type": "private"}, "message_thread_id": 5,
            },
            "chat_instance": "private-77", "data": f"s:{old_token}",
        },
    }
    assert system.webhook(app, stale).status_code == 200
    stale_receipt = (system.db.collection("telegram_sessions").document(context_id)
                     .collection("updates").document("2901").get().to_dict())
    assert stale_receipt is not None and stale_receipt["accepted"] is False
    assert system.repository.get_context(context_id).get("pending_save_operation_id") is None

    _queue_transcript(sdk_fakes, "B transcript")
    assert system.dispatch_source(902, app).status_code == 200
    _drive_preview_deliveries(system, app)
    assert system.replies_to(903)[0]["text"] == "C transcript"
    assert system.replies_to(902)[0]["text"] == "B transcript"

    earlier_card = system.latest_card(context_id)
    assert earlier_card is not None
    assert system.webhook(app, _forward(
        904, 1904, kind="text", text="later forwarding group",
        date=1_793_300_000,
    )).status_code == 200
    assert _accepted_draft(system, [902, 903, 904]) == (context_id, draft_id)
    system.drain_deliveries()

    current = system.latest_card(context_id)
    assert current is not None
    assert current["notification_id"] != earlier_card["notification_id"]
    controls = current["reply_markup"]["inline_keyboard"]
    assert [[button["text"] for button in row] for row in controls] == [["Save"]]
    cards = [snapshot.to_dict() or {}
             for snapshot in system.db.collection("notification_outbox").stream()]
    cards = [row for row in cards if row.get("draft_id") == draft_id
             and row.get("receipt_card") is True]
    save_cards = [row for row in cards
                  if any(button.get("text") == "Save"
                         for keyboard_row in row.get("reply_markup", {}).get("inline_keyboard", [])
                         for button in keyboard_row)]
    assert [row["notification_id"] for row in save_cards] == [current["notification_id"]]
    current_token = current["receipt_control_token"]
    assert current_token and current_token != old_token
    message_id = current["message_id"]

    system.intake.allowed_user_ids = frozenset({7, 8})
    foreign = {
        "update_id": 2902,
        "callback_query": {
            "id": "same-allowlist-foreign-actor", "from": {"id": 8},
            "message": {
                "message_id": message_id, "date": 1_793_000_000,
                "chat": {"id": 77, "type": "private"}, "message_thread_id": 5,
            },
            "chat_instance": "private-77", "data": f"s:{current_token}",
        },
    }
    assert system.webhook(app, foreign).status_code == 200
    foreign_receipt = (system.db.collection("telegram_sessions").document(context_id)
                       .collection("updates").document("2902").get().to_dict())
    assert foreign_receipt is not None and foreign_receipt["accepted"] is False
    wrong_card = system.repository.accept_receipt_save_callback(
        2903, chat_id=77, user_id=7, thread_id=5, message_id=message_id + 1,
        control_token=current_token, now=system.clock(),
    )
    wrong_topic = system.repository.accept_receipt_save_callback(
        2906, chat_id=77, user_id=7, thread_id=6, message_id=message_id,
        control_token=current_token, now=system.clock(),
    )
    assert wrong_card.accepted is False
    assert wrong_topic.accepted is False
    accepted = system.repository.accept_receipt_save_callback(
        2904, chat_id=77, user_id=7, thread_id=5, message_id=message_id,
        control_token=current_token, now=system.clock(),
    )
    duplicate = system.repository.accept_receipt_save_callback(
        2905, chat_id=77, user_id=7, thread_id=5, message_id=message_id,
        control_token=current_token, now=system.clock(),
    )
    assert accepted.accepted is True
    assert duplicate.accepted is False
    assert system.repository.get_notification(current["notification_id"])[
        "receipt_control_token"
    ] is None

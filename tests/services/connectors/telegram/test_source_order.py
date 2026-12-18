"""Source ordering contracts for Telegram intake and document preparation.

These tests intentionally use the public intake, repository read, and
preprocessing boundaries.
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib
import json
import os
import socket
from datetime import datetime, timedelta, timezone

import pytest
from google.cloud import firestore
from core.integrations.firestore.operation_queue import claim_head


pytestmark = pytest.mark.offline

NOW = datetime(2026, 11, 24, 12, 0, 0, tzinfo=timezone.utc)
CHAT_ID = 42
USER_ID = 7


class _Publisher:
    def __init__(self):
        self.outbox_ids = []

    def publish(self, outbox_id):
        self.outbox_ids.append(outbox_id)


def _repository(firestore_fake, *, client=None):
    repository_type = importlib.import_module(
        "services.connectors.telegram.repository"
    ).TelegramRepository
    client = client or firestore_fake.client_class()
    return repository_type(client=client), client


def _intake(repository, *, clock=lambda: NOW):
    intake_type = importlib.import_module(
        "services.connectors.telegram.intake"
    ).TelegramIntake
    return intake_type(repository=repository, publisher=_Publisher(), clock=clock)


def _forward(update_id, message_id, *, thread_id=None, date=None, original_date=None, text=None):
    message = {
        "message_id": message_id,
        "date": int(NOW.timestamp()) if date is None else date,
        "chat": {"id": CHAT_ID, "type": "private"},
        "from": {"id": USER_ID},
        "forward_origin": {
            "type": "user",
            "date": int(NOW.timestamp()) - 86_400 if original_date is None else original_date,
            "sender_user": {"id": 91, "first_name": "Synthetic"},
        },
        "text": f"source-{message_id}" if text is None else text,
    }
    if thread_id is not None:
        message["message_thread_id"] = thread_id
    return {"update_id": update_id, "message": message}


def _value(record, name):
    return record[name] if isinstance(record, dict) else getattr(record, name)


def _utc_timestamp(value):
    """Normalize Firestore datetime, epoch, or ISO timestamp values to UTC seconds."""
    if isinstance(value, datetime):
        assert value.tzinfo is not None and value.utcoffset() is not None
        return int(value.astimezone(timezone.utc).timestamp())
    if type(value) is int:
        return value
    if isinstance(value, str):
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        assert parsed.tzinfo is not None and parsed.utcoffset() is not None
        return int(parsed.astimezone(timezone.utc).timestamp())
    pytest.fail(f"unsupported timestamp representation: {value!r}")


def _prepared_ids(messages):
    preprocess = importlib.import_module(
        "services.connectors.telegram.preprocessing"
    ).preprocess_messages
    prepared = preprocess(messages)
    return [
        source_id
        for utterance in prepared
        for source_id in _value(utterance, "source_message_ids")
    ], prepared


def _selector_loop():
    """Create a selector loop compatible with Windows pytest runners."""
    if os.name != "nt":
        return asyncio.SelectorEventLoop()
    original_socketpair = socket.socketpair

    def local_pair(*_args, **_kwargs):
        reader = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        writer = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        reader.bind(("127.0.0.1", 0))
        writer.bind(("127.0.0.1", 0))
        writer.connect(reader.getsockname())
        reader.connect(writer.getsockname())
        return reader, writer

    socket.socketpair = local_pair
    try:
        return asyncio.SelectorEventLoop()
    finally:
        socket.socketpair = original_socketpair


def _forwarded_abc(intake):
    forwarded_time = int(NOW.timestamp())
    old_original_time = forwarded_time - 180 * 86_400
    # Message IDs give the original received order A/B/C. All three Telegram
    # transport dates share one second; B's forwarded source date is much older.
    updates = {
        "A": _forward(101, 501, date=forwarded_time,
                      original_date=forwarded_time - 120 * 86_400),
        "B": _forward(102, 502, date=forwarded_time,
                      original_date=old_original_time),
        "C": _forward(103, 503, date=forwarded_time,
                      original_date=forwarded_time - 30 * 86_400),
    }
    updates["B"]["message"].pop("text")
    updates["B"]["message"]["voice"] = {
        "file_id": "synthetic-voice-B",
        "file_unique_id": "synthetic-voice-B-unique",
        "mime_type": "audio/ogg",
    }
    delivered = {}
    for label in ("C", "A", "B"):
        delivered[label] = intake.handle_update(updates[label])
    # Mark the accepted synthetic voice as a completed checkpoint directly in
    # the offline Firestore fake. This keeps the ordering test independent of
    # save-queue fencing while preparation still consumes a persisted transcript.
    context_id = _value(delivered["A"], "context_id")
    draft_id = _value(delivered["A"], "draft_id")
    (intake.repository.client.collection("telegram_sessions").document(context_id)
     .collection("drafts").document(draft_id).collection("messages").document("502")
     .update({"transcription_state": "completed", "transcription_text": "transcribed voice B"}))
    return updates, delivered


def test_mixed_sources_use_received_ids_not_arrival_or_forwarded_date(
    firestore_fake,
):
    repository, _ = _repository(firestore_fake)
    intake = _intake(repository)
    _, accepted = _forwarded_abc(intake)

    assert all(_value(result, "accepted") for result in accepted.values())
    context_id = _value(accepted["A"], "context_id")
    draft_id = _value(accepted["A"], "draft_id")
    assert {_value(result, "draft_id") for result in accepted.values()} == {draft_id}

    messages = repository.list_messages(context_id, draft_id)
    source_ids = [row["message_id"] for row in messages]

    assert source_ids == [501, 502, 503]
    assert [row.get("text") for row in messages] == ["source-501", None, "source-503"]
    assert messages[1]["transcription_text"] == "transcribed voice B"
    assert messages[1]["intake_sequence"] != messages[0]["intake_sequence"]


def test_source_id_forward_time_original_date_and_server_receipt_are_separate(firestore_fake):
    repository, _ = _repository(firestore_fake)
    first_receipt_times = {
        "C": NOW,
        "A": NOW + timedelta(seconds=1),
        "B": NOW + timedelta(seconds=2),
    }
    receipt_clock = iter(first_receipt_times.values())
    _, accepted = _forwarded_abc(_intake(repository, clock=lambda: next(receipt_clock)))
    context_id = _value(accepted["A"], "context_id")
    draft_id = _value(accepted["A"], "draft_id")
    messages = repository.list_messages(context_id, draft_id)
    by_id = {row["message_id"]: row for row in messages}
    forwarded_time = int(NOW.timestamp())

    assert set(by_id) == {501, 502, 503}
    expected_original_times = {
        501: forwarded_time - 120 * 86_400,
        502: forwarded_time - 180 * 86_400,
        503: forwarded_time - 30 * 86_400,
    }
    assert {
        message_id: _utc_timestamp(row["original_date"])
        for message_id, row in by_id.items()
    } == expected_original_times
    assert all("received_at" in row for row in messages)
    assert {
        message_id: _utc_timestamp(row["received_at"])
        for message_id, row in by_id.items()
    } == {
        503: _utc_timestamp(first_receipt_times["C"]),
        501: _utc_timestamp(first_receipt_times["A"]),
        502: _utc_timestamp(first_receipt_times["B"]),
    }
    assert all("telegram_sent_at" in row for row in messages), (
        "intake must persist Telegram's forwarding time separately"
    )
    assert {_utc_timestamp(row["telegram_sent_at"]) for row in messages} == {forwarded_time}


def test_new_draft_persists_versioned_original_order_metadata(firestore_fake):
    repository, _ = _repository(firestore_fake)
    accepted = _intake(repository).handle_update(_forward(301, 801))
    draft = repository.get_draft(_value(accepted, "context_id"), _value(accepted, "draft_id"))
    message = repository.list_messages(
        _value(accepted, "context_id"), _value(accepted, "draft_id")
    )[0]

    assert draft["order_version"] == "telegram_received_message_id_v1"
    assert message["original_order_key"] == 801
    assert message["telegram_sent_at"] == NOW


def test_missing_transport_date_omits_sent_time(
    firestore_fake,
):
    repository, _ = _repository(firestore_fake)
    update = _forward(302, 802)
    update["message"]["date"] = "not-a-timestamp"

    accepted = _intake(repository).handle_update(update)

    message = repository.list_messages(
        _value(accepted, "context_id"), _value(accepted, "draft_id")
    )[0]
    assert message["original_date"] == NOW - timedelta(days=1)
    assert "telegram_sent_at" not in message


def test_appending_to_unversioned_collecting_draft_adds_no_order_metadata(firestore_fake):
    repository, client = _repository(firestore_fake)
    intake = _intake(repository)
    first = intake.handle_update(_forward(311, 811))
    context_id = _value(first, "context_id")
    draft_id = _value(first, "draft_id")
    draft_ref = (client.collection("telegram_sessions").document(context_id)
                 .collection("drafts").document(draft_id))
    draft_ref.update({"order_version": firestore.DELETE_FIELD})
    source_ref = draft_ref.collection("messages").document("811")
    source_ref.update({
        "original_order_key": firestore.DELETE_FIELD,
        "telegram_sent_at": firestore.DELETE_FIELD,
    })

    second = intake.handle_update(_forward(312, 810))

    assert _value(second, "draft_id") == draft_id
    assert "order_version" not in repository.get_draft(context_id, draft_id)
    rows = repository.list_messages(context_id, draft_id)
    assert [row["message_id"] for row in rows] == [811, 810]
    for row in rows:
        assert "original_order_key" not in row
        assert "telegram_sent_at" not in row


def test_document_preparation_uses_the_canonical_mixed_source_order(firestore_fake):
    repository, _ = _repository(firestore_fake)
    _, accepted = _forwarded_abc(_intake(repository))
    context_id = _value(accepted["A"], "context_id")
    draft_id = _value(accepted["A"], "draft_id")

    # Repository reads and document preparation are both contract boundaries;
    # exercise preparation independently so an intake ordering failure cannot
    # mask a second regression in the consumer.
    messages = repository.list_messages(context_id, draft_id)
    canonical_input = sorted(messages, key=lambda row: row["message_id"])
    assert [row["message_id"] for row in canonical_input] == [501, 502, 503]
    assert [row["intake_sequence"] for row in canonical_input] == [2, 3, 1]
    prepared_ids, _ = _prepared_ids(canonical_input)

    assert prepared_ids == [501, 502, 503]


def test_duplicate_delivery_and_repository_recreation_keep_order(firestore_fake):
    repository, client = _repository(firestore_fake)
    first_receipt_times = [
        NOW, NOW + timedelta(seconds=1), NOW + timedelta(seconds=2),
        NOW + timedelta(seconds=20), NOW + timedelta(seconds=21),
    ]
    receipt_clock = iter(first_receipt_times)
    intake = _intake(repository, clock=lambda: next(receipt_clock))
    updates, accepted = _forwarded_abc(intake)
    first = accepted["C"]

    replay = intake.handle_update(updates["C"])
    restarted_repository, _ = _repository(firestore_fake, client=client)
    restarted_intake = _intake(
        restarted_repository, clock=lambda: first_receipt_times[4]
    )
    replay_after_restart = restarted_intake.handle_update(updates["C"])

    assert _value(replay, "draft_id") == _value(first, "draft_id")
    assert _value(replay_after_restart, "draft_id") == _value(first, "draft_id")
    assert _value(replay_after_restart, "accepted") is True
    assert len(restarted_repository.list_messages(
        _value(first, "context_id"), _value(first, "draft_id")
    )) == 3
    messages = restarted_repository.list_messages(
        _value(first, "context_id"), _value(first, "draft_id")
    )
    by_id = {row["message_id"]: row for row in messages}
    assert _utc_timestamp(by_id[503]["received_at"]) == _utc_timestamp(first_receipt_times[0])
    assert _utc_timestamp(by_id[501]["received_at"]) == _utc_timestamp(first_receipt_times[1])
    assert _utc_timestamp(by_id[502]["received_at"]) == _utc_timestamp(first_receipt_times[2])
    assert _utc_timestamp(by_id[503]["received_at"]) < _utc_timestamp(first_receipt_times[3])
    prepared_ids, _ = _prepared_ids(messages)
    assert [row["message_id"] for row in messages] == [501, 502, 503]
    assert prepared_ids == [501, 502, 503]


def test_topic_sources_with_distinct_ids_keep_isolated_content_and_order(firestore_fake):
    repository, _ = _repository(firestore_fake)
    intake = _intake(repository)
    first_b = intake.handle_update(_forward(201, 602, thread_id=11, text="first topic B"))
    first_a = intake.handle_update(_forward(202, 601, thread_id=11, text="first topic A"))
    second_b = intake.handle_update(_forward(203, 702, thread_id=12, text="second topic B"))
    second_a = intake.handle_update(_forward(204, 701, thread_id=12, text="second topic A"))

    assert _value(first_a, "context_id") != _value(second_a, "context_id")
    assert {_value(first_a, "draft_id"), _value(first_b, "draft_id")} == {
        _value(first_a, "draft_id")
    }
    assert {_value(second_a, "draft_id"), _value(second_b, "draft_id")} == {
        _value(second_a, "draft_id")
    }
    first_messages = repository.list_messages(
        _value(first_a, "context_id"), _value(first_a, "draft_id")
    )
    second_messages = repository.list_messages(
        _value(second_a, "context_id"), _value(second_a, "draft_id")
    )
    assert {row["message_id"]: row["text"] for row in first_messages} == {
        601: "first topic A", 602: "first topic B",
    }
    assert {row["message_id"]: row["text"] for row in second_messages} == {
        701: "second topic A", 702: "second topic B",
    }
    assert [row["message_id"] for row in first_messages] == [601, 602]
    assert [row["message_id"] for row in second_messages] == [701, 702]


def test_unversioned_legacy_sources_keep_intake_order_and_frozen_manifest(
    firestore_fake,
):
    repository, client = _repository(firestore_fake)
    intake = _intake(repository)
    updates, accepted = _forwarded_abc(intake)
    context_id = _value(accepted["A"], "context_id")
    draft_id = _value(accepted["A"], "draft_id")

    # Model an already-open pre-feature draft by removing all version and
    # source-order additions, even when the current intake default writes them.
    draft_ref = (client.collection("telegram_sessions").document(context_id)
                 .collection("drafts").document(draft_id))
    draft = repository.get_draft(context_id, draft_id)
    draft_feature_fields = {
        key: firestore.DELETE_FIELD for key, value in draft.items()
        if key == "audio_preview_version" or "order_version" in key
        or value == "telegram_received_message_id_v1"
    }
    if draft_feature_fields:
        draft_ref.update(draft_feature_fields)
    for row in repository.list_messages(context_id, draft_id):
        source_ref = draft_ref.collection("messages").document(str(row["message_id"]))
        source_feature_fields = {
            key: firestore.DELETE_FIELD for key in row
            if key in {"original_order_key", "telegram_sent_at"}
            or "order_version" in key
            or row[key] == "telegram_received_message_id_v1"
        }
        if source_feature_fields:
            source_ref.update(source_feature_fields)
    legacy_draft = repository.get_draft(context_id, draft_id)
    assert not any(key == "audio_preview_version" or "order_version" in key
                   or value == "telegram_received_message_id_v1"
                   for key, value in legacy_draft.items())
    for row in repository.list_messages(context_id, draft_id):
        assert not any(key in {"original_order_key", "telegram_sent_at"}
                       or "order_version" in key
                       or value == "telegram_received_message_id_v1"
                       for key, value in row.items())

    # Existing legacy ordering remains the arrival/audit order, then Save freezes
    # it. A restart/read must not recompute that already-sealed composition.
    legacy_messages = repository.list_messages(context_id, draft_id)
    prepared_ids, _ = _prepared_ids(legacy_messages)
    assert prepared_ids == [503, 501, 502]

    save = intake.handle_update({
        "update_id": 104,
        "message": {
            "message_id": 504,
            "date": int(NOW.timestamp()),
            "chat": {"id": CHAT_ID, "type": "private"},
            "from": {"id": USER_ID},
            "text": "save",
        },
    })
    snapshot_ids = tuple(_value(save, "snapshot_message_ids"))
    context_ref = client.collection("telegram_sessions").document(context_id)
    lease = claim_head(client, context_ref, owner="source-order-legacy", now=NOW)
    assert lease is not None
    assert repository.confirm_save_command(
        context_id, lease.operation_id, owner=lease.owner, fence=lease.fence, now=NOW,
    ) is True
    sealed = repository.get_draft(context_id, draft_id)
    frozen_ids = tuple(sealed["ordered_message_ids"])
    frozen_digest = sealed["manifest_digest"]

    from services.connectors.telegram.runtime.save_repository import FirestoreTelegramSaveRepository

    save_repository = FirestoreTelegramSaveRepository(
        repository, context_id=context_id, operation_id=lease.operation_id,
        owner=lease.owner, fence=lease.fence, clock=lambda: NOW,
    )
    loaded = asyncio.run(
        save_repository.load_sealed_draft(draft_id), loop_factory=_selector_loop
    )

    assert snapshot_ids == (503, 501, 502)
    assert frozen_ids == snapshot_ids
    assert loaded is not None
    assert loaded["ordered_message_ids"] == list(frozen_ids)
    assert loaded["manifest_digest"] == frozen_digest
    loaded_ids = [row["message_id"] for row in loaded["messages"]]
    prepared_ids, _ = _prepared_ids(loaded["messages"])
    assert loaded_ids == list(frozen_ids)
    assert prepared_ids == list(frozen_ids)


def test_prior_fifo_cutoff_seals_canonically_and_confirm_replay_is_exact(firestore_fake):
    repository, client = _repository(firestore_fake)
    intake = _intake(repository)
    _, accepted = _forwarded_abc(intake)
    context_id = _value(accepted["A"], "context_id")
    draft_id = _value(accepted["A"], "draft_id")
    save_command = intake.handle_update({
        "update_id": 104,
        "message": {
            "message_id": 504, "date": int(NOW.timestamp()),
            "chat": {"id": CHAT_ID, "type": "private"},
            "from": {"id": USER_ID}, "text": "save",
        },
    })
    assert tuple(_value(save_command, "snapshot_message_ids")) == (501, 502, 503)
    context_ref = client.collection("telegram_sessions").document(context_id)
    draft_ref = context_ref.collection("drafts").document(draft_id)
    # New public reads are canonical, while storage remains FIFO until sealing.
    assert repository.get_draft(context_id, draft_id)["ordered_message_ids"] == [501, 502, 503]
    assert draft_ref.get().to_dict()["ordered_message_ids"] == [503, 501, 502]

    # Recreate a command accepted by the pre-T004 path. The accepted cutoff is
    # immutable even though first sealing canonicalizes its exact composition.
    command_ref = context_ref.collection("commands").document("104")
    command_ref.update({"cutoff_message_ids": [503, 501, 502]})
    lease = claim_head(client, context_ref, owner="source-order-cutoff", now=NOW)
    assert lease is not None
    assert repository.confirm_save_command(
        context_id, lease.operation_id, owner=lease.owner, fence=lease.fence, now=NOW,
    ) is True

    sealed = repository.get_draft(context_id, draft_id)
    digest = sealed["manifest_digest"]
    intent = sealed["immutable_save_intent_id"]
    manifest = draft_ref.collection("save_manifests").document(lease.operation_id).get().to_dict()
    assert sealed["ordered_message_ids"] == [501, 502, 503]
    assert manifest["ordered_message_ids"] == [501, 502, 503]
    assert manifest["manifest_digest"] == digest
    assert command_ref.get().to_dict()["cutoff_message_ids"] == [503, 501, 502]

    assert repository.confirm_save_command(
        context_id, lease.operation_id, owner=lease.owner, fence=lease.fence, now=NOW,
    ) is True
    replayed = repository.get_draft(context_id, draft_id)
    replay_manifest = draft_ref.collection("save_manifests").document(lease.operation_id).get().to_dict()
    assert replayed["ordered_message_ids"] == [501, 502, 503]
    assert replayed["manifest_digest"] == digest
    assert replayed["immutable_save_intent_id"] == intent
    assert replay_manifest["ordered_message_ids"] == [501, 502, 503]
    assert replay_manifest["manifest_digest"] == digest


def test_frozen_manifest_order_wins_over_v1_and_intake_order(firestore_fake):
    repository, client = _repository(firestore_fake)
    intake = _intake(repository)
    _, accepted = _forwarded_abc(intake)
    context_id = _value(accepted["A"], "context_id")
    draft_id = _value(accepted["A"], "draft_id")
    save_command = intake.handle_update({
        "update_id": 104,
        "message": {
            "message_id": 504, "date": int(NOW.timestamp()),
            "chat": {"id": CHAT_ID, "type": "private"},
            "from": {"id": USER_ID}, "text": "save",
        },
    })
    assert tuple(_value(save_command, "snapshot_message_ids")) == (501, 502, 503)
    context_ref = client.collection("telegram_sessions").document(context_id)
    lease = claim_head(client, context_ref, owner="source-order-frozen", now=NOW)
    assert lease is not None
    assert repository.confirm_save_command(
        context_id, lease.operation_id, owner=lease.owner, fence=lease.fence, now=NOW,
    ) is True

    # Model a previously sealed manifest whose order differs from both the
    # original intake order (C/A/B) and v1 message-ID order (A/B/C).
    frozen_ids = [501, 503, 502]
    digest = hashlib.sha256(json.dumps(
        {"draft_id": draft_id, "message_ids": frozen_ids},
        sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")).hexdigest()
    draft_ref = context_ref.collection("drafts").document(draft_id)
    draft_ref.update({"ordered_message_ids": frozen_ids, "manifest_digest": digest})
    manifest_ref = draft_ref.collection("save_manifests").document(lease.operation_id)
    manifest_ref.update({"ordered_message_ids": frozen_ids, "manifest_digest": digest})

    # Numbered retries publish a manifest for the active operation while
    # retaining the original save intent.
    retry_manifest_path = (
        f"telegram_sessions/{context_id}/drafts/{draft_id}/"
        "save_manifests/retry-operation-2"
    )
    draft_ref.update({
        "active_save_operation_id": "retry-operation-2",
        "manifest_ref": retry_manifest_path,
    })
    assert repository.get_draft(context_id, draft_id)["ordered_message_ids"] == frozen_ids
    assert [row["message_id"] for row in repository.list_messages(context_id, draft_id)] == frozen_ids
    draft_ref.update({
        "active_save_operation_id": lease.operation_id,
        "manifest_ref": f"telegram_sessions/{context_id}/drafts/{draft_id}/"
                        f"save_manifests/{lease.operation_id}",
    })

    from services.connectors.telegram.runtime.save_repository import FirestoreTelegramSaveRepository
    save_repository = FirestoreTelegramSaveRepository(
        repository, context_id=context_id, operation_id=lease.operation_id,
        owner=lease.owner, fence=lease.fence, clock=lambda: NOW,
    )
    loaded = asyncio.run(
        save_repository.load_sealed_draft(draft_id), loop_factory=_selector_loop
    )
    assert loaded is not None
    public_draft = repository.get_draft(context_id, draft_id)
    assert public_draft["ordered_message_ids"] == frozen_ids
    assert public_draft["manifest_digest"] == digest
    assert public_draft["immutable_save_intent_id"] == lease.operation_id

    # Runtime reorders from its verified manifest IDs even if list_messages
    # returns an arbitrary order.
    original_list_messages = repository.list_messages
    repository.list_messages = lambda *args: list(reversed(original_list_messages(*args)))
    try:
        loaded = asyncio.run(
            save_repository.load_sealed_draft(draft_id), loop_factory=_selector_loop
        )
    finally:
        repository.list_messages = original_list_messages
    assert loaded is not None
    loaded_ids = [row["message_id"] for row in loaded["messages"]]
    assert loaded_ids == frozen_ids
    prepared = importlib.import_module(
        "services.connectors.telegram.preprocessing"
    ).preprocess_messages(loaded["messages"], frozen_message_ids=frozen_ids)
    prepared_ids = [
        source_id for utterance in prepared for source_id in _value(utterance, "source_message_ids")
    ]
    assert prepared_ids == frozen_ids

    from services.connectors.telegram.audio import TelegramAudioTranscriber

    analyzed_ids = asyncio.run(
        TelegramAudioTranscriber(telegram_client=None, repository=None).process_messages(
            loaded["messages"], draft_id=draft_id, frozen_message_ids=frozen_ids,
            analyze=lambda rows: [row["message_id"] for row in rows],
        ),
        loop_factory=_selector_loop,
    )
    assert analyzed_ids == frozen_ids

from datetime import datetime, timedelta, timezone
import hashlib
from uuid import uuid4

import pytest
from google.cloud import firestore

from core.operations.retries import RetryBudgetExceeded, RetryGovernor
from core.integrations.firestore.input_parts import (
    publish_source_input_manifest,
    stage_source_input_parts,
)
from services.connectors.telegram.models import (
    TelegramAudioProcessingState,
    TelegramAudioSourceLease,
    TelegramAudioTextCheckpointState,
    TelegramAudioTranscriptCommitResult,
)
from services.connectors.telegram.repository import TelegramRepository


NOW = datetime(2026, 11, 25, tzinfo=timezone.utc)


def _seed_audio_source(client, context_id: str, draft_id: str, source_id: int, *, epoch: int = 1):
    client.collection("telegram_sessions").document(context_id).set({
        "active_draft_id": draft_id,
    })
    client.collection("telegram_sessions").document(context_id).collection("drafts").document(
        draft_id
    ).set({
        "draft_id": draft_id, "audio_preview_version": 1,
        "state": "collecting", "ordered_message_ids": [source_id],
    })
    client.collection("telegram_sessions").document(context_id).collection("drafts").document(
        draft_id
    ).collection("messages").document(str(source_id)).set({
        "message_id": source_id, "input_epoch": epoch,
        "transcription_state": "pending", "audio_file_id": "synthetic-audio",
        "audio_input_state": "pending",
        "audio_processing": {"stage": "pending", "fence": 0},
    })


def _reserved_transcript_attempt(repo, context_id: str, draft_id: str, source_id: int):
    lease = repo.claim_audio_source_work(
        context_id, draft_id, source_id, 1, owner="transcriber", now=NOW,
    )
    assert lease is not None
    store = repo.audio_source_retry_store(lease)
    stage = store.reserve_attempt(
        operation_id=store.operation_id, stage_key="transcribe", owner=lease.owner,
        fence=lease.fence, attempt_id="attempt-1", now=NOW,
    )
    assert stage is not None
    return lease


def _source(client, context_id: str, draft_id: str, source_id: int):
    return (client.collection("telegram_sessions").document(context_id).collection("drafts")
            .document(draft_id).collection("messages").document(str(source_id)).get().to_dict())


def test_source_claim_schedules_metadata_only_check_without_marking_input_started(firestore_fake):
    client = firestore_fake.client_class()
    repo = TelegramRepository(client)
    _seed_audio_source(client, "42_default", "draft-1", 101)
    assert repo.audio_source_text_checkpoint_state(
        "42_default", "draft-1", 101, 1,
    ) is TelegramAudioTextCheckpointState.ABSENT

    lease = repo.claim_audio_source_work(
        "42_default", "draft-1", 101, 1, owner="worker-1", now=NOW,
    )

    assert isinstance(lease, TelegramAudioSourceLease)
    assert lease.lease_check_outbox_id
    source = _source(client, "42_default", "draft-1", 101)
    assert source.get("input_started_at") is None
    assert source["audio_processing"]["stage"] == TelegramAudioProcessingState.PROCESSING.value
    task = client.collection("task_outbox").document(lease.lease_check_outbox_id).get().to_dict()
    metadata = client.collection("telegram_audio_source_checks").document(
        lease.lease_check_outbox_id
    ).get().to_dict()
    assert task["target_kind"] == "telegram_dispatch"
    assert task["context_id"] == "42_default"
    assert metadata == {
        "outbox_id": lease.lease_check_outbox_id,
        "context_id": "42_default", "draft_id": "draft-1", "source_id": 101,
        "input_epoch": 1, "owner": "worker-1", "fence": lease.fence,
        "lease_expires_at": lease.expires_at,
        "slot_id": lease.slot_id,
        "rpc_deadline_at": lease.rpc_deadline_at,
    }
    assert repo.is_audio_source_work_current(lease, now=NOW)
    assert repo.mark_audio_input_started(
        lease, now=NOW + timedelta(seconds=1), local_input_instance="worker-incarnation-1",
    )
    assert repo.mark_audio_input_started(lease, now=NOW + timedelta(seconds=2))
    source = _source(client, "42_default", "draft-1", 101)
    assert source["input_started_at"] == NOW + timedelta(seconds=1)
    assert source["local_input_instance"] == "worker-incarnation-1"


def test_global_admission_has_two_slots_across_contexts_and_waiting_is_not_an_attempt(
    firestore_fake,
):
    client = firestore_fake.client_class()
    repo = TelegramRepository(client)
    _seed_audio_source(client, "1_default", "draft-1", 101)
    _seed_audio_source(client, "2_default", "draft-2", 202)
    _seed_audio_source(client, "3_default", "draft-3", 303)

    first = repo.claim_audio_source_work("1_default", "draft-1", 101, 1,
                                         owner="worker-1", now=NOW)
    second = repo.claim_audio_source_work("2_default", "draft-2", 202, 1,
                                          owner="worker-2", now=NOW)
    waiting = repo.claim_audio_source_work("3_default", "draft-3", 303, 1,
                                           owner="worker-3", now=NOW)

    assert first is not None and second is not None
    assert waiting is None
    for lease in (first, second):
        store = repo.audio_source_retry_store(lease)
        assert store.get_stage(operation_id=store.operation_id, stage_key="transcribe") is None


def test_expired_slot_waits_for_old_rpc_deadline_and_stale_release_cannot_clear_successor(
    firestore_fake,
):
    client = firestore_fake.client_class()
    repo = TelegramRepository(client)
    _seed_audio_source(client, "42_default", "draft-1", 101)
    _seed_audio_source(client, "99_default", "draft-2", 202)
    _seed_audio_source(client, "7_default", "draft-3", 303)
    old = repo.claim_audio_source_work(
        "42_default", "draft-1", 101, 1, owner="old-worker", now=NOW,
        lease_seconds=10, rpc_deadline_seconds=20,
    )
    assert old is not None
    blocker = repo.claim_audio_source_work(
        "7_default", "draft-3", 303, 1, owner="blocker", now=NOW,
        lease_seconds=100, rpc_deadline_seconds=20,
    )
    assert blocker is not None
    after_expiry = NOW + timedelta(seconds=11)
    assert repo.claim_audio_source_work(
        "99_default", "draft-2", 202, 1, owner="new-worker", now=after_expiry,
        lease_seconds=10, rpc_deadline_seconds=20,
    ) is None

    after_deadline = NOW + timedelta(seconds=31)
    successor = repo.claim_audio_source_work(
        "99_default", "draft-2", 202, 1, owner="new-worker", now=after_deadline,
        lease_seconds=10, rpc_deadline_seconds=20,
    )
    assert successor is not None
    assert not repo.release_audio_source_work(old, now=after_deadline)
    assert not repo.mark_audio_input_started(old, now=after_deadline)
    assert repo.is_audio_source_work_current(successor, now=after_deadline)
    assert repo.release_audio_source_work(blocker, now=after_deadline)


def test_same_owner_cannot_reclaim_a_second_slot_while_old_rpc_is_protected(firestore_fake):
    client = firestore_fake.client_class()
    repo = TelegramRepository(client)
    _seed_audio_source(client, "42_default", "draft-1", 101)
    old = repo.claim_audio_source_work(
        "42_default", "draft-1", 101, 1, owner="same-worker", now=NOW,
        lease_seconds=10, rpc_deadline_seconds=20,
    )
    assert old is not None
    during_protection = NOW + timedelta(seconds=11)

    assert repo.claim_audio_source_work(
        "42_default", "draft-1", 101, 1, owner="same-worker", now=during_protection,
        lease_seconds=10, rpc_deadline_seconds=20,
    ) is None


def test_live_same_owner_replay_requires_the_bound_slot(firestore_fake):
    client = firestore_fake.client_class()
    repo = TelegramRepository(client)
    _seed_audio_source(client, "42_default", "draft-1", 101)
    lease = repo.claim_audio_source_work(
        "42_default", "draft-1", 101, 1, owner="worker-1", now=NOW,
    )
    assert lease is not None
    replay = repo.claim_audio_source_work(
        "42_default", "draft-1", 101, 1, owner="worker-1", now=NOW + timedelta(seconds=1),
    )
    assert replay == lease
    slot_ref = client.collection("telegram_audio_processing_slots").document(lease.slot_id)
    slot = slot_ref.get().to_dict()
    slot["owner"] = "someone-else"
    slot_ref.set(slot)
    assert repo.claim_audio_source_work(
        "42_default", "draft-1", 101, 1, owner="worker-1", now=NOW + timedelta(seconds=2),
    ) is None


def test_claim_requires_current_collecting_membership_and_audio_carrier(firestore_fake):
    client = firestore_fake.client_class()
    repo = TelegramRepository(client)
    _seed_audio_source(client, "42_default", "draft-1", 101)
    draft_ref = (client.collection("telegram_sessions").document("42_default")
                 .collection("drafts").document("draft-1"))
    draft_ref.update({"ordered_message_ids": [999]})
    assert repo.claim_audio_source_work(
        "42_default", "draft-1", 101, 1, owner="worker-1", now=NOW,
    ) is None
    draft_ref.update({"ordered_message_ids": [101]})
    draft_ref.collection("messages").document("101").update({"audio_file_id": None})
    assert repo.claim_audio_source_work(
        "42_default", "draft-1", 101, 1, owner="worker-1", now=NOW,
    ) is None


def test_source_transcript_publication_is_atomic_and_idempotent(firestore_fake):
    from services.connectors.telegram.audio_preview import prepare_transcript_manifest

    client = firestore_fake.client_class()
    repo = TelegramRepository(client)
    context_id, draft_id, source_id = "42_default", "draft-1", 101
    _seed_audio_source(client, context_id, draft_id, source_id)
    lease = _reserved_transcript_attempt(repo, context_id, draft_id, source_id)
    text = "Verified source transcript: שלום"
    manifest = prepare_transcript_manifest(
        text, context_id=context_id, draft_id=draft_id, source_id=source_id,
        input_epoch=1, accepted_audio_message_id=source_id,
    )

    result = repo.commit_audio_source_transcript(
        lease, attempt_id="attempt-1", text=text, manifest=manifest, now=NOW,
    )
    assert result is TelegramAudioTranscriptCommitResult.NEW
    source = _source(client, context_id, draft_id, source_id)
    assert source["transcription_state"] == "completed"
    assert source["transcription_text"] == text
    assert source.get("transcription_ref") is None
    assert source["transcription_digest"] == hashlib.sha256(text.encode("utf-8")).hexdigest()
    assert repo.read_audio_source_transcript(context_id, draft_id, source_id, 1) == text

    store = repo.audio_source_retry_store(lease)
    assert store.complete_attempt(
        operation_id=store.operation_id, stage_key="transcribe", owner=lease.owner,
        fence=lease.fence, attempt_id="attempt-1", result=None, now=NOW,
    )
    assert repo.commit_audio_source_transcript(
        lease, attempt_id="attempt-1", text=text, manifest=manifest, now=NOW,
    ) is TelegramAudioTranscriptCommitResult.EXISTING
    delivery_id = source["transcription_delivery_outbox_id"]
    metadata = client.collection("telegram_audio_preview_deliveries").document(
        delivery_id,
    ).get().to_dict()
    task = client.collection("task_outbox").document(delivery_id).get().to_dict()
    assert metadata == {
        "outbox_id": delivery_id, "context_id": context_id, "draft_id": draft_id,
        "source_id": source_id, "input_epoch": 1,
        "transcript_sha256": manifest.transcript_sha256,
        "accepted_audio_message_id": source_id,
    }
    assert task["target_kind"] == "telegram_dispatch"
    assert task["generation"] == 1 and task["context_id"] == context_id
    assert task.get("operation_id") is None and task.get("notification_id") is None


def test_large_source_transcript_uses_verified_parts_and_keeps_list_row_shape(firestore_fake):
    from services.connectors.telegram.audio_preview import prepare_transcript_manifest

    client = firestore_fake.client_class()
    repo = TelegramRepository(client)
    context_id, draft_id, source_id = "42_default", "draft-1", 202
    _seed_audio_source(client, context_id, draft_id, source_id)
    lease = _reserved_transcript_attempt(repo, context_id, draft_id, source_id)
    text = "Ж" * (256 * 1024 + 1)
    manifest = prepare_transcript_manifest(
        text, context_id=context_id, draft_id=draft_id, source_id=source_id,
        input_epoch=1, accepted_audio_message_id=source_id,
    )

    assert repo.commit_audio_source_transcript(
        lease, attempt_id="attempt-1", text=text, manifest=manifest, now=NOW,
    ) is TelegramAudioTranscriptCommitResult.NEW
    row = _source(client, context_id, draft_id, source_id)
    assert row["transcription_text"] is None
    assert row["transcription_ref"]
    listed = repo.list_messages(context_id, draft_id)[0]
    assert "transcription_text" in listed and listed["transcription_text"] is None
    assert repo.read_audio_source_transcript(context_id, draft_id, source_id, 1) == text
    # Legacy checkpoint callers retain exact-text idempotency for source parts.
    repo.checkpoint_transcription(context_id, draft_id, source_id, text)


def test_transcript_reader_accepts_legacy_inline_without_epoch_and_checks_new_digest(
    firestore_fake,
):
    client = firestore_fake.client_class()
    repo = TelegramRepository(client)
    context_id, draft_id, source_id = "42_default", "draft-1", 404
    _seed_audio_source(client, context_id, draft_id, source_id)
    source_ref = (client.collection("telegram_sessions").document(context_id)
                 .collection("drafts").document(draft_id)
                 .collection("messages").document(str(source_id)))
    source_ref.update({
        "input_epoch": firestore.DELETE_FIELD,
        "transcription_state": "completed",
        "transcription_text": "Old completed inline text",
    })
    assert repo.read_audio_source_transcript(
        context_id, draft_id, source_id, None,
    ) == "Old completed inline text"
    assert repo.read_audio_source_transcript(context_id, draft_id, source_id, 1) is None
    source_ref.update({
        "input_epoch": firestore.DELETE_FIELD,
        "transcription_digest": firestore.DELETE_FIELD,
        "transcription_byte_length": firestore.DELETE_FIELD,
        "transcription_text": " ",
    })
    assert repo.read_audio_source_transcript(
        context_id, draft_id, source_id, None,
    ) == " "

    source_ref.update({
        "input_epoch": 1,
        "transcription_text": "Versioned transcript",
        "transcription_digest": firestore.DELETE_FIELD,
        "transcription_byte_length": firestore.DELETE_FIELD,
    })
    assert repo.read_audio_source_transcript(context_id, draft_id, source_id, 1) is None
    source_ref.update({
        "transcription_digest": hashlib.sha256(b"Versioned transcript").hexdigest(),
        "transcription_byte_length": len(b"Versioned transcript"),
        "transcription_ref": "foreign-or-mixed-reference",
    })
    assert repo.read_audio_source_transcript(context_id, draft_id, source_id, 1) is None
    source_ref.update({
        "transcription_digest": "0" * 64,
        "transcription_ref": firestore.DELETE_FIELD,
    })
    assert repo.read_audio_source_transcript(context_id, draft_id, source_id, 1) is None


def test_legacy_checkpoint_cannot_bypass_versioned_source_publication(firestore_fake):
    client = firestore_fake.client_class()
    repo = TelegramRepository(client)
    context_id, draft_id, source_id = "42_default", "draft-1", 405
    _seed_audio_source(client, context_id, draft_id, source_id)

    with pytest.raises(ValueError, match="source-fenced publication"):
        repo.checkpoint_transcription(context_id, draft_id, source_id, "unfenced text")

    source = _source(client, context_id, draft_id, source_id)
    assert source["transcription_state"] == "pending"
    assert source.get("transcription_text") is None
    assert source.get("transcription_response_manifest") is None
    assert source.get("transcription_delivery_outbox_id") is None


def test_commit_acknowledgment_loss_replays_as_existing_without_new_publication(firestore_fake):
    from google.api_core.exceptions import ServiceUnavailable
    from services.connectors.telegram.audio_preview import prepare_transcript_manifest

    client = firestore_fake.client_class()
    repo = TelegramRepository(client)
    context_id, draft_id, source_id = "42_default", "draft-1", 303
    _seed_audio_source(client, context_id, draft_id, source_id)
    lease = _reserved_transcript_attempt(repo, context_id, draft_id, source_id)
    text = "Ж" * (256 * 1024 + 1)
    manifest = prepare_transcript_manifest(
        text, context_id=context_id, draft_id=draft_id, source_id=source_id,
        input_epoch=1, accepted_audio_message_id=source_id,
    )
    source_path = (f"telegram_sessions/{context_id}/drafts/{draft_id}/messages/{source_id}")
    firestore_fake.fail_next(
        "commit", path=source_path, phase="after",
        exception=ServiceUnavailable("synthetic lost commit acknowledgment"),
    )

    with pytest.raises(ServiceUnavailable):
        repo.commit_audio_source_transcript(
            lease, attempt_id="attempt-1", text=text, manifest=manifest, now=NOW,
        )
    assert repo.read_audio_source_transcript(context_id, draft_id, source_id, 1) == text
    committed_documents = firestore_fake.documents
    assert repo.commit_audio_source_transcript(
        lease, attempt_id="attempt-1", text=text, manifest=manifest,
        now=NOW + timedelta(seconds=100),
    ) is TelegramAudioTranscriptCommitResult.EXISTING
    assert firestore_fake.documents == committed_documents


def test_retry_governor_uses_source_bound_three_failure_budget_and_safe_results(firestore_fake):
    client = firestore_fake.client_class()
    repo = TelegramRepository(client)
    _seed_audio_source(client, "42_default", "draft-1", 101)
    lease = repo.claim_audio_source_work(
        "42_default", "draft-1", 101, 1, owner="worker-1", now=NOW,
    )
    assert lease is not None
    store = repo.audio_source_retry_store(lease)
    governor = RetryGovernor(
        clock=type("Clock", (), {"now": staticmethod(lambda: NOW)})(),
        retry_store=store, max_failures=3,
    )
    for _ in range(3):
        with pytest.raises(ValueError, match="synthetic provider failure"):
            governor.run_stage(
                store.operation_id, "transcribe",
                lambda: (_ for _ in ()).throw(ValueError("synthetic provider failure")),
                owner=lease.owner, fence=lease.fence, now=NOW,
            )
    with pytest.raises(RetryBudgetExceeded):
        governor.run_stage(
            store.operation_id, "transcribe", lambda: "must not run",
            owner=lease.owner, fence=lease.fence, now=NOW,
        )
    stage = store.get_stage(operation_id=store.operation_id, stage_key="transcribe")
    assert stage.failures == 3
    assert stage.attempts_started == 3
    assert stage.result is None
    source = _source(client, "42_default", "draft-1", 101)
    assert "synthetic provider failure" not in repr(source)
    assert source["audio_processing"]["safe_failure"]["code"] == "audio_stage_error"
    assert source["transcription_state"] == "failed"
    assert source["transcription_error"] == "Audio processing failed"


def test_committed_or_broken_text_checkpoint_prevents_source_reclaim(firestore_fake):
    client = firestore_fake.client_class()
    repo = TelegramRepository(client)
    _seed_audio_source(client, "42_default", "draft-1", 101)
    lease = repo.claim_audio_source_work(
        "42_default", "draft-1", 101, 1, owner="worker-1", now=NOW,
    )
    assert lease is not None
    assert repo.release_audio_source_work(lease, now=NOW + timedelta(seconds=1))
    source_ref = (client.collection("telegram_sessions").document("42_default")
                  .collection("drafts").document("draft-1").collection("messages")
                  .document("101"))
    text = "already committed"
    source_ref.update({
        "transcription_text": text,
        "transcription_digest": hashlib.sha256(text.encode()).hexdigest(),
        "transcription_byte_length": len(text.encode()),
    })
    assert repo.audio_source_text_checkpoint_state(
        "42_default", "draft-1", 101, 1,
    ) is TelegramAudioTextCheckpointState.VERIFIED
    assert repo.claim_audio_source_work(
        "42_default", "draft-1", 101, 1, owner="worker-2",
        now=NOW + timedelta(seconds=2),
    ) is None

    source_ref.update({"transcription_text": None, "transcription_ref": "not-a-valid-source-ref"})
    assert repo.audio_source_text_checkpoint_state(
        "42_default", "draft-1", 101, 1,
    ) is TelegramAudioTextCheckpointState.INVALID
    assert repo.claim_audio_source_work(
        "42_default", "draft-1", 101, 1, owner="worker-3",
        now=NOW + timedelta(seconds=3),
    ) is None


def test_checkpoint_state_verifies_existing_t005_multipart_source_parts(firestore_fake):
    client = firestore_fake.client_class()
    repo = TelegramRepository(client)
    _seed_audio_source(client, "42_default", "draft-1", 101)
    text = "\u05e9\u05dc\u05d5\u05dd" * 90_000
    encoded = text.encode("utf-8")
    staged = stage_source_input_parts(
        client, context_id="42_default", draft_id="draft-1", source_id=101,
        input_epoch=1, payload=encoded,
    )

    @firestore.transactional
    def publish(transaction):
        publish_source_input_manifest(client, transaction, staged)

    publish(client.transaction())
    source_ref = (client.collection("telegram_sessions").document("42_default")
                  .collection("drafts").document("draft-1").collection("messages")
                  .document("101"))
    source_ref.update({
        "transcription_ref": staged.input_ref,
        "transcription_digest": hashlib.sha256(encoded).hexdigest(),
        "transcription_byte_length": len(encoded),
    })

    assert repo.audio_source_text_checkpoint_state(
        "42_default", "draft-1", 101, 1,
    ) is TelegramAudioTextCheckpointState.VERIFIED
    assert repo.claim_audio_source_work(
        "42_default", "draft-1", 101, 1, owner="worker-1", now=NOW,
    ) is None


def test_retry_stage_stores_only_metadata_when_callback_returns_transcript(firestore_fake):
    client = firestore_fake.client_class()
    repo = TelegramRepository(client)
    _seed_audio_source(client, "42_default", "draft-1", 101)
    lease = repo.claim_audio_source_work(
        "42_default", "draft-1", 101, 1, owner="worker-1", now=NOW,
    )
    assert lease is not None
    store = repo.audio_source_retry_store(lease)
    governor = RetryGovernor(
        clock=type("Clock", (), {"now": staticmethod(lambda: NOW)})(),
        retry_store=store, max_failures=3,
    )

    source_ref = (client.collection("telegram_sessions").document("42_default")
                  .collection("drafts").document("draft-1").collection("messages")
                  .document("101"))

    def persist_checkpoint():
        text = "private transcript"
        encoded = text.encode("utf-8")
        source_ref.update({
            "transcription_text": text,
            "transcription_digest": hashlib.sha256(encoded).hexdigest(),
            "transcription_byte_length": len(encoded),
        })
        return text

    assert governor.run_stage(
        store.operation_id, "transcribe", persist_checkpoint,
        owner=lease.owner, fence=lease.fence, now=NOW,
    ) == "private transcript"
    stage = store.get_stage(operation_id=store.operation_id, stage_key="transcribe")
    assert stage.result is None
    source = _source(client, "42_default", "draft-1", 101)
    assert "private transcript" in source["transcription_text"]
    assert "private transcript" not in repr(stage.to_dict() if hasattr(stage, "to_dict") else stage)


def test_successful_transcribe_settlement_requires_verified_checkpoint(firestore_fake):
    client = firestore_fake.client_class()
    repo = TelegramRepository(client)
    _seed_audio_source(client, "42_default", "draft-1", 101)
    lease = repo.claim_audio_source_work(
        "42_default", "draft-1", 101, 1, owner="worker-1", now=NOW,
    )
    assert lease is not None
    store = repo.audio_source_retry_store(lease)
    attempt_id = uuid4().hex
    reserved = store.reserve_attempt(
        operation_id=store.operation_id, stage_key="transcribe", owner=lease.owner,
        fence=lease.fence, attempt_id=attempt_id, now=NOW,
    )
    assert reserved is not None
    assert not store.complete_attempt(
        operation_id=store.operation_id, stage_key="transcribe", owner=lease.owner,
        fence=lease.fence, attempt_id=attempt_id, result="volatile transcript", now=NOW,
    )

    text = "durable transcript"
    encoded = text.encode("utf-8")
    source_ref = (client.collection("telegram_sessions").document("42_default")
                  .collection("drafts").document("draft-1").collection("messages")
                  .document("101"))
    source_ref.update({
        "transcription_text": text,
        "transcription_digest": hashlib.sha256(encoded).hexdigest(),
        "transcription_byte_length": len(encoded),
    })
    assert store.validate_lease(operation_id=store.operation_id, owner=lease.owner,
                                 fence=lease.fence, now=NOW)
    assert store.complete_attempt(
        operation_id=store.operation_id, stage_key="transcribe", owner=lease.owner,
        fence=lease.fence, attempt_id=attempt_id, result=text, now=NOW,
    )
    final_source = _source(client, "42_default", "draft-1", 101)
    assert final_source["audio_input_state"] == "transcribed"
    assert final_source["transcription_state"] == "completed"
    assert store.get_stage(operation_id=store.operation_id, stage_key="transcribe").result is None


def test_retry_budget_is_independent_for_a_successor_authorized_epoch(firestore_fake):
    client = firestore_fake.client_class()
    repo = TelegramRepository(client)
    _seed_audio_source(client, "42_default", "draft-1", 101)
    epoch_one = repo.claim_audio_source_work(
        "42_default", "draft-1", 101, 1, owner="worker-1", now=NOW,
    )
    assert epoch_one is not None
    store_one = repo.audio_source_retry_store(epoch_one)
    governor = RetryGovernor(
        clock=type("Clock", (), {"now": staticmethod(lambda: NOW)})(), retry_store=store_one,
    )
    for _ in range(3):
        with pytest.raises(ValueError):
            governor.run_stage(
                store_one.operation_id, "transcribe",
                lambda: (_ for _ in ()).throw(ValueError("safe failure")),
                owner=epoch_one.owner, fence=epoch_one.fence, now=NOW,
            )
    assert repo.release_audio_source_work(epoch_one, now=NOW + timedelta(seconds=1))
    source_ref = (client.collection("telegram_sessions").document("42_default")
                  .collection("drafts").document("draft-1").collection("messages")
                  .document("101"))
    source_ref.update({"input_epoch": 2, "audio_input_state": "pending",
                       "audio_processing": {"fence": epoch_one.fence, "stage": "pending"}})
    epoch_two = repo.claim_audio_source_work(
        "42_default", "draft-1", 101, 2, owner="worker-2", now=NOW + timedelta(seconds=2),
    )
    assert epoch_two is not None
    store_two = repo.audio_source_retry_store(epoch_two)
    assert store_two.get_stage(operation_id=store_two.operation_id,
                               stage_key="transcribe") is None
    assert store_one.get_stage(operation_id=store_one.operation_id,
                               stage_key="transcribe").failures == 3


def test_top_level_epoch_mismatch_fences_all_lease_mutations(firestore_fake):
    client = firestore_fake.client_class()
    repo = TelegramRepository(client)
    _seed_audio_source(client, "42_default", "draft-1", 101)
    lease = repo.claim_audio_source_work(
        "42_default", "draft-1", 101, 1, owner="worker-1", now=NOW,
    )
    assert lease is not None
    store = repo.audio_source_retry_store(lease)
    source_ref = (client.collection("telegram_sessions").document("42_default")
                  .collection("drafts").document("draft-1").collection("messages")
                  .document("101"))
    source_ref.update({"input_epoch": 2})

    assert not repo.is_audio_source_work_current(lease, now=NOW)
    assert not repo.mark_audio_input_started(lease, now=NOW)
    assert repo.renew_audio_source_work(lease, now=NOW) is None
    assert not repo.release_audio_source_work(lease, now=NOW)
    assert not store.validate_lease(operation_id=store.operation_id, owner=lease.owner,
                                    fence=lease.fence, now=NOW)
    source_ref.update({"input_epoch": 1, "message_id": 999})
    assert not repo.is_audio_source_work_current(lease, now=NOW)
    assert not repo.mark_audio_input_started(lease, now=NOW)
    assert repo.renew_audio_source_work(lease, now=NOW) is None
    assert not repo.release_audio_source_work(lease, now=NOW)


def test_active_attempt_blocks_release_until_durable_attempt_settlement(firestore_fake):
    client = firestore_fake.client_class()
    repo = TelegramRepository(client)
    _seed_audio_source(client, "42_default", "draft-1", 101)
    lease = repo.claim_audio_source_work(
        "42_default", "draft-1", 101, 1, owner="worker-1", now=NOW,
        lease_seconds=100, rpc_deadline_seconds=10,
    )
    assert lease is not None
    store = repo.audio_source_retry_store(lease)
    attempt_id = uuid4().hex
    assert store.reserve_attempt(
        operation_id=store.operation_id, stage_key="transcribe", owner=lease.owner,
        fence=lease.fence, attempt_id=attempt_id, now=NOW,
    ) is not None
    assert not repo.release_audio_source_work(lease, now=NOW + timedelta(seconds=1))
    assert store.release_attempt(
        operation_id=store.operation_id, stage_key="transcribe", owner=lease.owner,
        fence=lease.fence, attempt_id=attempt_id, now=NOW + timedelta(seconds=1),
    )
    assert repo.release_audio_source_work(lease, now=NOW + timedelta(seconds=2))


def test_distinct_stage_cannot_overlap_active_rpc_or_release_its_slot(firestore_fake):
    client = firestore_fake.client_class()
    repo = TelegramRepository(client)
    _seed_audio_source(client, "42_default", "draft-1", 101)
    lease = repo.claim_audio_source_work(
        "42_default", "draft-1", 101, 1, owner="worker-1", now=NOW,
        lease_seconds=100, rpc_deadline_seconds=10,
    )
    assert lease is not None
    store = repo.audio_source_retry_store(lease)
    first_attempt, second_attempt = uuid4().hex, uuid4().hex
    assert store.reserve_attempt(
        operation_id=store.operation_id, stage_key="download", owner=lease.owner,
        fence=lease.fence, attempt_id=first_attempt, now=NOW,
    ) is not None
    assert store.reserve_attempt(
        operation_id=store.operation_id, stage_key="transcribe", owner=lease.owner,
        fence=lease.fence, attempt_id=second_attempt, now=NOW,
    ) is None
    assert not store.release_attempt(
        operation_id=store.operation_id, stage_key="transcribe", owner=lease.owner,
        fence=lease.fence, attempt_id=second_attempt, now=NOW + timedelta(seconds=1),
    )
    assert not repo.release_audio_source_work(lease, now=NOW + timedelta(seconds=1))
    assert store.release_attempt(
        operation_id=store.operation_id, stage_key="download", owner=lease.owner,
        fence=lease.fence, attempt_id=first_attempt, now=NOW + timedelta(seconds=1),
    )
    assert repo.release_audio_source_work(lease, now=NOW + timedelta(seconds=2))


def test_new_stage_reservation_is_blocked_by_a_published_checkpoint(firestore_fake):
    client = firestore_fake.client_class()
    repo = TelegramRepository(client)
    _seed_audio_source(client, "42_default", "draft-1", 101)
    lease = repo.claim_audio_source_work(
        "42_default", "draft-1", 101, 1, owner="worker-1", now=NOW,
    )
    assert lease is not None
    store = repo.audio_source_retry_store(lease)
    text = "committed before reservation"
    encoded = text.encode("utf-8")
    source_ref = (client.collection("telegram_sessions").document("42_default")
                  .collection("drafts").document("draft-1").collection("messages")
                  .document("101"))
    source_ref.update({
        "transcription_text": text,
        "transcription_digest": hashlib.sha256(encoded).hexdigest(),
        "transcription_byte_length": len(encoded),
    })
    assert store.reserve_attempt(
        operation_id=store.operation_id, stage_key="transcribe", owner=lease.owner,
        fence=lease.fence, attempt_id=uuid4().hex, now=NOW,
    ) is None
    assert store.get_stage(operation_id=store.operation_id, stage_key="transcribe") is None
    assert _source(client, "42_default", "draft-1", 101)["audio_input_state"] == "processing"


def test_renewal_never_shortens_expiry_and_rpc_deadline_and_is_idempotent(firestore_fake):
    client = firestore_fake.client_class()
    repo = TelegramRepository(client)
    _seed_audio_source(client, "42_default", "draft-1", 101)
    lease = repo.claim_audio_source_work(
        "42_default", "draft-1", 101, 1, owner="worker-1", now=NOW,
        lease_seconds=100, rpc_deadline_seconds=10,
    )
    assert lease is not None
    extended = repo.renew_audio_source_work(
        lease, now=NOW + timedelta(seconds=1), lease_seconds=10,
        rpc_deadline_seconds=300,
    )
    assert extended is not None
    assert extended.expires_at == lease.expires_at
    assert extended.rpc_deadline_at > lease.rpc_deadline_at
    assert extended.lease_check_outbox_id != lease.lease_check_outbox_id
    repeated = repo.renew_audio_source_work(
        extended, now=NOW + timedelta(seconds=2), lease_seconds=1,
        rpc_deadline_seconds=1,
    )
    assert repeated is not None
    assert repeated.expires_at == extended.expires_at
    assert repeated.rpc_deadline_at == extended.rpc_deadline_at
    assert repeated.lease_check_outbox_id == extended.lease_check_outbox_id
    assert repo.release_audio_source_work(repeated, now=NOW + timedelta(seconds=3))


def test_terminal_source_state_cannot_be_renewed(firestore_fake):
    client = firestore_fake.client_class()
    repo = TelegramRepository(client)
    _seed_audio_source(client, "42_default", "draft-1", 101)
    lease = repo.claim_audio_source_work(
        "42_default", "draft-1", 101, 1, owner="worker-1", now=NOW,
    )
    assert lease is not None
    store = repo.audio_source_retry_store(lease)
    attempt_id = uuid4().hex
    assert store.reserve_attempt(
        operation_id=store.operation_id, stage_key="transcribe", owner=lease.owner,
        fence=lease.fence, attempt_id=attempt_id, now=NOW,
    )
    text = "finished"
    encoded = text.encode("utf-8")
    (client.collection("telegram_sessions").document("42_default").collection("drafts")
     .document("draft-1").collection("messages").document("101")).update({
        "transcription_text": text,
        "transcription_digest": hashlib.sha256(encoded).hexdigest(),
        "transcription_byte_length": len(encoded),
    })
    assert store.complete_attempt(
        operation_id=store.operation_id, stage_key="transcribe", owner=lease.owner,
        fence=lease.fence, attempt_id=attempt_id, result=text, now=NOW,
    )
    assert repo.renew_audio_source_work(lease, now=NOW + timedelta(seconds=1)) is None

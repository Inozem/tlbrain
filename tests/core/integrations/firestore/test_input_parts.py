from __future__ import annotations

import hashlib

import pytest

from core.integrations.firestore.input_parts import (
    MAX_PART_BYTES,
    cleanup_completed_input_parts,
    publish_source_input_manifest,
    read_input_parts,
    read_source_input_parts,
    StagedSourceInput,
    stage_source_input_parts,
    verify_staged_source_input_parts,
    write_input_parts,
)


def _ref(operation_id: str) -> str:
    return f"dialog_operations/{operation_id}/input_parts/manifest"


def _source_refs(client, input_ref):
    path = input_ref.split("/")
    context_id, draft_id, source_id, document_id = path[1], path[3], path[5], path[7]
    collection = (client.collection("telegram_sessions").document(context_id).collection("drafts")
                  .document(draft_id).collection("messages")
                  .document(source_id).collection("transcript_parts"))
    epoch, digest = document_id.removeprefix("input-").removesuffix("-manifest").split("-", 1)
    prefix = f"input-{epoch}-{digest}-part-"
    return collection.document(document_id), collection, prefix


def _source_part_ref(client, input_ref, index):
    _, collection, prefix = _source_refs(client, input_ref)
    return collection.document(f"{prefix}{index:06d}")


def test_input_round_trip_across_multiple_megabytes_and_respects_part_bound(firestore_fake):
    client = firestore_fake.client_class()
    payload = (b"exact-bytes-" * 180_000)
    manifest = write_input_parts(client, _ref("large-input"), payload)

    assert manifest["byte_length"] == len(payload)
    assert manifest["part_count"] > 3
    assert read_input_parts(client, _ref("large-input")) == payload
    operation_ref = client.collection("dialog_operations").document("large-input")
    part_docs = [operation_ref.collection("input_parts").document(f"part-{i:06d}").get().to_dict()
                 for i in range(manifest["part_count"])]
    assert part_docs and all(len(row["payload"]) <= MAX_PART_BYTES for row in part_docs)


def test_document_writer_receives_each_part_and_ready_manifest(firestore_fake):
    client = firestore_fake.client_class()
    writes = []

    def write_document(reference, data):
        writes.append((reference.id, data.copy()))
        reference.set(data)

    payload = b"x" * (MAX_PART_BYTES + 1)
    write_input_parts(client, _ref("callback-input"), payload, write_document=write_document)

    assert [document_id for document_id, _ in writes] == [
        "part-000000", "part-000001", "manifest",
    ]
    assert writes[-1][1]["ready"] is True


@pytest.mark.parametrize("corruption", ["missing", "reordered", "payload"])
def test_input_reader_rejects_incomplete_or_corrupt_manifest(firestore_fake, corruption):
    client = firestore_fake.client_class()
    write_input_parts(client, _ref("broken-input"), b"a" * (MAX_PART_BYTES + 3))
    parts = client.collection("dialog_operations").document("broken-input").collection("input_parts")
    if corruption == "missing":
        parts.document("part-000000").delete()
    elif corruption == "reordered":
        parts.document("part-000000").update({"index": 8})
    else:
        parts.document("part-000000").update({"payload": b"changed"})

    with pytest.raises(ValueError):
        read_input_parts(client, _ref("broken-input"))


def test_input_reader_rejects_manifest_without_ready_publication(firestore_fake):
    client = firestore_fake.client_class()
    write_input_parts(client, _ref("not-ready"), b"abc")
    client.collection("dialog_operations").document("not-ready").collection("input_parts").document("manifest").update({"ready": False})

    with pytest.raises(ValueError, match="not ready"):
        read_input_parts(client, _ref("not-ready"))


def _authorize_cleanup(client, operation_id: str, *, certificate_id: str = "certificate-1"):
    binding = {"context_id": "context-1", "draft_id": "draft-1", "manifest_digest": "digest-1"}
    authorization = {
        "certificate_id": certificate_id,
        "save_intent_id": "intent-1",
        "operation_id": operation_id,
        "origin_binding": binding,
    }
    certificate = {
        "certificate_id": certificate_id,
        "save_intent_id": "intent-1",
        "operation_id": operation_id,
        "doc_id": "doc-1",
        "origin_binding": binding,
    }
    client.collection("dialog_operations").document(operation_id).set({
        "state": "completed", "save_intent_id": "intent-1", "doc_id": "doc-1",
        "cleanup_authorization": authorization, "input_cleanup_state": "pending",
    })
    client.collection("dialog_save_intents").document("intent-1").set({
        "save_intent_id": "intent-1", "dispatch_operation_id": operation_id,
        "doc_id": "doc-1", "cleanup_authorization": authorization,
        "completion_certificate": certificate,
    })


def test_cleanup_is_certificate_gated_bounded_and_restartable(firestore_fake):
    client = firestore_fake.client_class()
    operation_id = "cleanup-resume"
    write_input_parts(client, _ref(operation_id), b"x" * (MAX_PART_BYTES * 4 + 1))
    _authorize_cleanup(client, operation_id)
    operation_ref = client.collection("dialog_operations").document(operation_id)
    parts = operation_ref.collection("input_parts")

    assert cleanup_completed_input_parts(client, operation_limit=1, part_limit=2) == 2
    assert operation_ref.get().to_dict()["input_cleanup_state"] == "pending"
    assert len(list(parts.stream())) == 4

    assert cleanup_completed_input_parts(client, operation_limit=1, part_limit=2) == 2
    assert operation_ref.get().to_dict()["input_cleanup_state"] == "pending"
    assert len(list(parts.stream())) == 2
    assert cleanup_completed_input_parts(client, operation_limit=1, part_limit=2) == 1
    assert operation_ref.get().to_dict()["input_cleanup_state"] == "complete"
    assert len(list(parts.stream())) == 1  # The compact manifest remains as a tombstone.


@pytest.mark.parametrize("invalid_reason", ["unconfirmed", "foreign_certificate"])
def test_cleanup_retains_parts_for_unconfirmed_or_mismatched_certificate(firestore_fake, invalid_reason):
    client = firestore_fake.client_class()
    operation_id = "cleanup-unauthorized"
    write_input_parts(client, _ref(operation_id), b"retain me")
    _authorize_cleanup(client, operation_id)
    operation_ref = client.collection("dialog_operations").document(operation_id)
    if invalid_reason == "unconfirmed":
        operation_ref.update({"state": "running"})
    else:
        client.collection("dialog_save_intents").document("intent-1").update({
            "completion_certificate.certificate_id": "foreign-certificate",
        })
    assert cleanup_completed_input_parts(client, operation_limit=1, part_limit=2) == 0
    assert operation_ref.collection("input_parts").document("part-000000").get().exists
    assert operation_ref.get().to_dict()["input_cleanup_state"] == "pending"


def _authorize_retry_cleanup(client, *, digest):
    gate_id, retry_id = "retry-create-gate", "retry-operation"
    input_ref = _ref(gate_id)
    binding = {"context_id": "context-1", "draft_id": "draft-1", "manifest_digest": digest}
    retry_authorization = {
        "operation_id": retry_id,
        "create_gate_operation_id": gate_id,
        "previous_operation_id": gate_id,
        "context_id": binding["context_id"],
        "draft_id": binding["draft_id"],
        "manifest_digest": digest,
        "caller_binding": "principal:alice",
        "immutable_input_digest": digest,
    }
    client.collection("dialog_operations").document(gate_id).set({
        "origin_binding": binding,
        "immutable_input_ref": input_ref,
        "immutable_input_digest": digest,
        "origin_operation_ref": binding["context_id"],
    })
    intent_id = "retry-intent"
    client.collection("dialog_save_intents").document(intent_id).set({
        "save_intent_id": intent_id,
        "dispatch_operation_id": gate_id,
        "doc_id": "doc-retry",
        "cleanup_authorization": {},
    })
    cleanup_authorization = {
        "certificate_id": "retry-certificate",
        "save_intent_id": intent_id,
        "operation_id": retry_id,
        "origin_binding": binding,
    }
    certificate = {
        **cleanup_authorization,
        "doc_id": "doc-retry",
    }
    retry_operation = {
        "state": "completed",
        "save_intent_id": intent_id,
        "doc_id": "doc-retry",
        "cleanup_authorization": cleanup_authorization,
        "input_cleanup_state": "pending",
        "origin_binding": binding,
        "retry_authorization": retry_authorization,
        "retry_of_operation_id": gate_id,
        "retry_draft_id": binding["draft_id"],
        "caller_binding": "principal:alice",
        "immutable_input_ref": input_ref,
        "immutable_input_digest": digest,
    }
    client.collection("dialog_operations").document(retry_id).set(retry_operation)
    client.collection("dialog_save_intents").document(intent_id).update({
        "cleanup_authorization": cleanup_authorization,
        "completion_certificate": certificate,
    })
    return gate_id, retry_id, input_ref, digest


def test_retry_cleanup_removes_only_original_accepted_input_in_bounded_pages(firestore_fake):
    client = firestore_fake.client_class()
    payload = b"o" * (MAX_PART_BYTES * 2 + 1)
    digest = hashlib.sha256(payload).hexdigest()
    gate_id, retry_id, input_ref, digest = _authorize_retry_cleanup(client, digest=digest)
    manifest = write_input_parts(client, input_ref, payload)
    assert manifest["sha256"] == digest
    write_input_parts(client, _ref(retry_id), b"retry-local-bytes")
    parts = client.collection("dialog_operations").document(gate_id).collection("input_parts")
    retry_parts = client.collection("dialog_operations").document(retry_id).collection("input_parts")
    operation_ref = client.collection("dialog_operations").document(retry_id)

    assert cleanup_completed_input_parts(client, operation_limit=1, part_limit=1) == 1
    assert operation_ref.get().to_dict()["input_cleanup_state"] == "pending"
    assert len(list(parts.stream())) == 3
    assert len(list(retry_parts.stream())) == 2
    assert cleanup_completed_input_parts(client, operation_limit=1, part_limit=1) == 1
    assert operation_ref.get().to_dict()["input_cleanup_state"] == "pending"
    assert len(list(parts.stream())) == 2
    assert cleanup_completed_input_parts(client, operation_limit=1, part_limit=1) == 1
    assert operation_ref.get().to_dict()["input_cleanup_state"] == "complete"
    assert len(list(parts.stream())) == 1
    assert len(list(retry_parts.stream())) == 2
    assert cleanup_completed_input_parts(client, operation_limit=1, part_limit=1) == 0


@pytest.mark.parametrize("invalid_reason", [
    "input", "digest", "create_gate", "authorization", "foreign_certificate",
    "malformed_input_ref", "not_ready_manifest", "mismatched_manifest_digest",
])
def test_retry_cleanup_rejects_crossed_or_foreign_bindings(firestore_fake, invalid_reason):
    client = firestore_fake.client_class()
    original_payload = b"original input"
    digest = hashlib.sha256(original_payload).hexdigest()
    gate_id, retry_id, input_ref, _ = _authorize_retry_cleanup(client, digest=digest)
    write_input_parts(client, _ref(gate_id), original_payload)
    write_input_parts(client, _ref(retry_id), b"retry-local input")
    operation_ref = client.collection("dialog_operations").document(retry_id)
    if invalid_reason == "input":
        foreign_ref = _ref("foreign-input")
        write_input_parts(client, foreign_ref, b"foreign input")
        operation_ref.update({"immutable_input_ref": foreign_ref})
    elif invalid_reason == "digest":
        crossed_digest = "b" * 64
        operation_ref.update({
            "immutable_input_digest": crossed_digest,
            "retry_authorization.immutable_input_digest": crossed_digest,
        })
    elif invalid_reason == "create_gate":
        client.collection("dialog_save_intents").document("retry-intent").update({
            "dispatch_operation_id": "wrong-gate",
        })
    elif invalid_reason == "authorization":
        operation_ref.update({"retry_authorization.create_gate_operation_id": "wrong-gate"})
    elif invalid_reason == "foreign_certificate":
        client.collection("dialog_save_intents").document("retry-intent").update({
            "completion_certificate.operation_id": "foreign-operation",
        })
    elif invalid_reason == "malformed_input_ref":
        operation_ref.update({"immutable_input_ref": "dialog_operations//input_parts/manifest"})
    elif invalid_reason == "not_ready_manifest":
        client.collection("dialog_operations").document(gate_id).collection("input_parts").document("manifest").update({
            "ready": False,
        })
    elif invalid_reason == "mismatched_manifest_digest":
        client.collection("dialog_operations").document(gate_id).collection("input_parts").document("manifest").update({
            "sha256": "b" * 64,
        })

    assert cleanup_completed_input_parts(client, operation_limit=1, part_limit=10) == 0
    assert client.collection("dialog_operations").document(gate_id).collection("input_parts").document("part-000000").get().exists
    assert client.collection("dialog_operations").document(retry_id).collection("input_parts").document("part-000000").get().exists
    if invalid_reason == "input":
        assert client.collection("dialog_operations").document("foreign-input").collection("input_parts").document("part-000000").get().exists


def test_source_input_stages_bounded_parts_and_publishes_only_after_transactional_verification(firestore_fake):
    from google.cloud import firestore

    client = firestore_fake.client_class()
    payload = ("Привет, transcript 🗣️\n".encode("utf-8") * 40_000)
    staged = stage_source_input_parts(
        client, context_id="context-1", draft_id="draft-1", source_id=123,
        input_epoch=4, payload=payload,
    )
    assert len(staged.input_ref.split("/")) == 8
    manifest_ref, _, _ = _source_refs(client, staged.input_ref)
    assert not manifest_ref.get().exists
    assert verify_staged_source_input_parts(client, staged) == payload
    _, parts_collection, _ = _source_refs(client, staged.input_ref)
    parts = list(parts_collection.stream())
    assert len(parts) == staged.manifest["part_count"]
    assert all(len((row.to_dict() or {})["payload"]) <= 512 * 1024 for row in parts)

    @firestore.transactional
    def publish(transaction):
        publish_source_input_manifest(client, transaction, staged)
        transaction.set(client.collection("telegram_audio_work").document("source-123"), {
            "transcript_ref": staged.input_ref,
        })

    publish(client.transaction())
    assert manifest_ref.get().to_dict() == staged.manifest
    received = read_source_input_parts(
        client, staged.input_ref, context_id="context-1", draft_id="draft-1",
        source_id=123, input_epoch=4,
    )
    assert received == payload
    assert received.decode("utf-8") == payload.decode("utf-8")


def test_source_input_content_addressing_isolates_interleaved_payloads(firestore_fake):
    from google.cloud import firestore

    client = firestore_fake.client_class()
    scope = {"context_id": "context-1", "draft_id": "draft-1", "source_id": 777, "input_epoch": 2}
    first = stage_source_input_parts(client, **scope, payload=b"first" * (MAX_PART_BYTES // 5 + 2))
    second = stage_source_input_parts(client, **scope, payload=b"second" * (MAX_PART_BYTES // 6 + 2))
    assert first.input_ref != second.input_ref
    assert verify_staged_source_input_parts(client, first).startswith(b"first")
    assert verify_staged_source_input_parts(client, second).startswith(b"second")

    @firestore.transactional
    def publish(transaction):
        publish_source_input_manifest(client, transaction, first)

    publish(client.transaction())
    # A late retry for a different payload stages at another immutable path and
    # cannot change the already published manifest's bytes.
    staged_late = stage_source_input_parts(client, **scope, payload=b"late retry")
    assert staged_late.input_ref not in {first.input_ref, second.input_ref}
    assert read_source_input_parts(client, first.input_ref, **scope) == verify_staged_source_input_parts(client, first)


@pytest.mark.parametrize("failure", ["foreign_scope", "foreign_part", "missing_part", "corrupt_before_publish"])
def test_source_input_rejects_foreign_or_incomplete_parts_before_ready_publication(firestore_fake, failure):
    from google.cloud import firestore

    client = firestore_fake.client_class()
    staged = stage_source_input_parts(
        client, context_id="context-1", draft_id="draft-1", source_id=1,
        input_epoch=1, payload=b"x" * (MAX_PART_BYTES + 1),
    )
    if failure == "foreign_scope":
        with pytest.raises(ValueError, match="different context"):
            read_source_input_parts(
                client, staged.input_ref, context_id="context-2", draft_id="draft-1",
                source_id=1, input_epoch=1,
            )
    else:
        _, parts, _ = _source_refs(client, staged.input_ref)
        part_ref = _source_part_ref(client, staged.input_ref, 0)
        if failure == "missing_part":
            part_ref.delete()
        elif failure == "foreign_part":
            part_ref.update({"input_ref": "telegram_sessions/foreign"})
        else:
            part_ref.update({"payload": b"changed"})

    @firestore.transactional
    def publish(transaction):
        publish_source_input_manifest(client, transaction, staged)

    if failure == "foreign_scope":
        return
    with pytest.raises(ValueError):
        publish(client.transaction())
    manifest_ref, _, _ = _source_refs(client, staged.input_ref)
    assert not manifest_ref.get().exists


def test_legacy_operation_input_shape_remains_unchanged(firestore_fake):
    client = firestore_fake.client_class()
    ref = _ref("legacy-shape")
    payload = b"existing operation input"
    digest = hashlib.sha256(payload).hexdigest()
    manifest = {
        "input_ref": ref, "ready": True, "part_count": 1,
        "byte_length": len(payload), "sha256": digest,
    }
    collection = client.collection("dialog_operations").document("legacy-shape").collection("input_parts")
    collection.document("part-000000").set({"input_ref": ref, "index": 0, "payload": payload})
    collection.document("manifest").set(manifest)
    assert manifest == {
        "input_ref": ref, "ready": True, "part_count": 1,
        "byte_length": len(payload), "sha256": digest,
    }
    assert collection.document("part-000000").get().exists
    assert collection.document("manifest").get().to_dict() == manifest
    assert read_input_parts(client, ref) == payload
    writes = []
    assert write_input_parts(client, ref, payload, write_document=lambda *args: writes.append(args)) == manifest
    assert writes == []


def test_source_staged_metadata_is_immutable_and_publish_rejects_rebinding(firestore_fake):
    from google.cloud import firestore

    client = firestore_fake.client_class()
    staged = stage_source_input_parts(
        client, context_id="context-1", draft_id="draft-1", source_id=19,
        input_epoch=3, payload=b"staged text",
    )
    with pytest.raises(TypeError):
        staged.manifest["sha256"] = "0" * 64
    rebound = StagedSourceInput(staged.input_ref, {**staged.manifest, "sha256": "0" * 64})

    @firestore.transactional
    def publish(transaction):
        publish_source_input_manifest(client, transaction, rebound)

    with pytest.raises(ValueError):
        publish(client.transaction())
    assert not _source_refs(client, staged.input_ref)[0].get().exists


def test_source_ref_digest_is_verified_even_if_manifest_and_payload_are_replaced(firestore_fake):
    from google.cloud import firestore

    client = firestore_fake.client_class()
    staged = stage_source_input_parts(
        client, context_id="context-1", draft_id="draft-1", source_id=20,
        input_epoch=1, payload=b"original transcript",
    )

    @firestore.transactional
    def publish(transaction):
        publish_source_input_manifest(client, transaction, staged)

    publish(client.transaction())
    replacement = b"replacement bytes"
    _source_refs(client, staged.input_ref)[0].update({
        "sha256": hashlib.sha256(replacement).hexdigest(), "byte_length": len(replacement),
    })
    _source_part_ref(client, staged.input_ref, 0).update({"payload": replacement})
    with pytest.raises(ValueError, match="digest does not match"):
        read_source_input_parts(
            client, staged.input_ref, context_id="context-1", draft_id="draft-1",
            source_id=20, input_epoch=1,
        )


def test_unfinished_source_stage_is_flat_and_discoverable_for_cleanup(firestore_fake):
    client = firestore_fake.client_class()
    staged = stage_source_input_parts(
        client, context_id="context-1", draft_id="draft-1", source_id=21,
        input_epoch=5, payload=b"x" * (MAX_PART_BYTES + 4),
    )
    _, collection, _ = _source_refs(client, staged.input_ref)
    rows = list(collection.stream())
    assert len(rows) == staged.manifest["part_count"]
    assert all(row.id.startswith("input-5-") for row in rows)
    assert not _source_refs(client, staged.input_ref)[0].get().exists
    for row in rows:
        row.reference.delete()
    assert list(collection.stream()) == []


def test_partial_source_stage_resumes_but_ready_replay_never_repairs(firestore_fake):
    from google.cloud import firestore

    client = firestore_fake.client_class()
    payload = b"partial source transcript" * 30_000
    arguments = {
        "context_id": "context-1", "draft_id": "draft-1", "source_id": 22,
        "input_epoch": 1, "payload": payload,
    }
    staged = stage_source_input_parts(client, **arguments)
    missing = _source_part_ref(client, staged.input_ref, staged.manifest["part_count"] - 1)
    missing.delete()
    resumed = stage_source_input_parts(client, **arguments)
    assert resumed.input_ref == staged.input_ref
    assert verify_staged_source_input_parts(client, resumed) == payload
    assert not _source_refs(client, resumed.input_ref)[0].get().exists

    @firestore.transactional
    def publish(transaction):
        publish_source_input_manifest(client, transaction, resumed)

    publish(client.transaction())
    writes_before_replay = [row for row in firestore_fake.trace() if row["operation"] in {"set", "update", "delete", "commit"}]
    replayed = stage_source_input_parts(client, **arguments)
    writes_after_replay = [row for row in firestore_fake.trace() if row["operation"] in {"set", "update", "delete", "commit"}]
    assert replayed.input_ref == resumed.input_ref
    assert writes_after_replay == writes_before_replay
    missing.delete()
    with pytest.raises(ValueError, match="missing a part"):
        stage_source_input_parts(client, **arguments)
    assert not missing.get().exists


def test_aborted_source_owner_transaction_does_not_publish_ready_manifest(firestore_fake):
    from google.cloud import firestore

    client = firestore_fake.client_class()
    staged = stage_source_input_parts(
        client, context_id="context-1", draft_id="draft-1", source_id=23,
        input_epoch=1, payload=b"ready only with owner checkpoint",
    )
    manifest_ref, _, _ = _source_refs(client, staged.input_ref)
    assert not manifest_ref.get().exists

    @firestore.transactional
    def abort_owner(transaction):
        publish_source_input_manifest(client, transaction, staged)
        raise RuntimeError("synthetic stale source fence")

    with pytest.raises(RuntimeError, match="stale source fence"):
        abort_owner(client.transaction())
    assert not manifest_ref.get().exists


def test_publish_rejects_non_boolean_ready_on_existing_manifest_without_write(firestore_fake):
    from google.cloud import firestore

    client = firestore_fake.client_class()
    staged = stage_source_input_parts(
        client, context_id="context-1", draft_id="draft-1", source_id=24,
        input_epoch=1, payload=b"published source input",
    )

    @firestore.transactional
    def publish(transaction):
        publish_source_input_manifest(client, transaction, staged)

    publish(client.transaction())
    manifest_ref, _, _ = _source_refs(client, staged.input_ref)
    manifest_ref.update({"ready": 1})
    writes_before = [row for row in firestore_fake.trace() if row["operation"] in {"set", "update", "delete", "commit"}]
    with pytest.raises(ValueError, match="not ready"):
        publish(client.transaction())
    writes_after = [row for row in firestore_fake.trace() if row["operation"] in {"set", "update", "delete", "commit"}]
    assert writes_after == writes_before
    assert manifest_ref.get().to_dict()["ready"] == 1

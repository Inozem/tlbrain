"""Byte-partitioned immutable input storage for dialog save operations."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from core.integrations.firestore.client import get_client
from core.integrations.firestore.save_intents import _completion_operation_binding_matches


OPERATIONS_COLLECTION = "dialog_operations"
INPUT_PARTS_COLLECTION = "input_parts"
MAX_PART_BYTES = 512 * 1024
MAX_INPUT_CLEANUP_OPERATIONS = 50
MAX_INPUT_CLEANUP_PARTS = 400


@dataclass(frozen=True, slots=True)
class StagedSourceInput:
    """Content-addressed source parts awaiting publication by an owner transaction."""

    input_ref: str
    manifest: Mapping[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(self, "manifest", MappingProxyType(dict(self.manifest)))


def _db(client: Any | None) -> Any:
    return client if client is not None else get_client()


def _split_payload(payload: bytes) -> list[bytes]:
    """Partition byte inputs without decoding, respecting the Firestore bound."""
    return [payload[i:i + MAX_PART_BYTES] for i in range(0, len(payload), MAX_PART_BYTES)] or [b""]


def _ready_manifest(
    input_ref: str, part_count: int, byte_length: int, digest: str, **binding: Any,
) -> dict[str, Any]:
    return {
        "input_ref": input_ref,
        **binding,
        "ready": True,
        "part_count": part_count,
        "byte_length": byte_length,
        "sha256": digest,
    }


def _validate_ready_manifest(
    input_ref: str,
    manifest: Mapping[str, Any],
    *,
    expected_binding: Mapping[str, Any] | None = None,
    ref_digest: str | None = None,
) -> tuple[int, int, str]:
    if manifest.get("input_ref") != input_ref or manifest.get("ready") is not True:
        raise ValueError("immutable input manifest is not ready or has a different ref")
    if expected_binding is not None:
        for key, expected in expected_binding.items():
            actual = manifest.get(key)
            if type(actual) is not type(expected) or actual != expected:
                raise ValueError(f"immutable input manifest has a different {key}")
    count, length, digest = (
        manifest.get("part_count"), manifest.get("byte_length"), manifest.get("sha256"),
    )
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError("immutable input manifest has an invalid part count")
    if isinstance(length, bool) or not isinstance(length, int) or length < 0:
        raise ValueError("immutable input manifest has an invalid byte length")
    if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
        raise ValueError("immutable input manifest has an invalid digest")
    if ref_digest is not None and digest != ref_digest:
        raise ValueError("immutable input manifest digest does not match its reference")
    return count, length, digest


def _reconstruct_verified_parts(
    input_ref: str,
    manifest: Mapping[str, Any],
    fetch_part: Callable[[int], Mapping[str, Any] | None],
    *,
    ref_digest: str | None = None,
    expected_binding: Mapping[str, Any] | None = None,
) -> bytes:
    count, length, digest = _validate_ready_manifest(
        input_ref, manifest, expected_binding=expected_binding, ref_digest=ref_digest,
    )
    chunks: list[bytes] = []
    for index in range(count):
        part = fetch_part(index)
        if part is None:
            raise ValueError("immutable input is missing a part")
        chunk = part.get("payload")
        if part.get("input_ref") != input_ref or part.get("index") != index or not isinstance(chunk, bytes):
            raise ValueError("immutable input parts are corrupt, foreign or reordered")
        if len(chunk) > MAX_PART_BYTES:
            raise ValueError("immutable input part exceeds the safe Firestore payload bound")
        chunks.append(chunk)
    payload = b"".join(chunks)
    if len(payload) != length or hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError("immutable input manifest does not verify")
    return payload


def _operation_input_refs(client: Any, input_ref: str) -> tuple[Any, Any]:
    parts = input_ref.split("/")
    if (len(parts) != 4 or parts[0] != OPERATIONS_COLLECTION
            or parts[2] != INPUT_PARTS_COLLECTION or parts[3] != "manifest"):
        raise ValueError("input_ref must identify an operation input manifest")
    operation = client.collection(OPERATIONS_COLLECTION).document(parts[1])
    collection = operation.collection(INPUT_PARTS_COLLECTION)
    return collection.document("manifest"), collection


def input_manifest_ref(client: Any, input_ref: str) -> Any:
    return _operation_input_refs(client, input_ref)[0]


def write_input_parts(
    client: Any | None, input_ref: str, payload: bytes, *,
    write_document: Callable[[Any, dict[str, Any]], Any] | None = None,
) -> dict[str, Any]:
    """Write immutable bytes as numbered parts, publishing a ready manifest last."""
    if not isinstance(payload, bytes):
        raise TypeError("payload must be bytes")
    db = _db(client)
    manifest_ref, parts_collection = _operation_input_refs(db, input_ref)
    parts = _split_payload(payload)
    digest = hashlib.sha256(payload).hexdigest()
    expected = _ready_manifest(input_ref, len(parts), len(payload), digest)
    write = write_document if write_document is not None else (
        lambda reference, data: reference.set(data)
    )
    current = manifest_ref.get()
    if current.exists:
        data = current.to_dict() or {}
        if any(data.get(key) != value for key, value in expected.items()):
            raise ValueError("input reference already belongs to different immutable bytes")
        read_input_parts(db, input_ref)
        return data
    for index, part in enumerate(parts):
        if len(part) > MAX_PART_BYTES:
            raise ValueError("input part exceeds the safe Firestore payload bound")
        write(
            parts_collection.document(f"part-{index:06d}"),
            {"input_ref": input_ref, "index": index, "payload": part},
        )
    # The ready marker is the publication point: readers never consume partial writes.
    write(manifest_ref, expected)
    return expected


def read_input_parts(client: Any | None, input_ref: str, *, transaction: Any = None) -> bytes:
    """Verify a complete manifest and reconstruct the exact original byte string."""
    db = _db(client)
    manifest_ref, parts_collection = _operation_input_refs(db, input_ref)
    manifest_snapshot = (
        manifest_ref.get() if transaction is None
        else manifest_ref.get(transaction=transaction)
    )
    if not manifest_snapshot.exists:
        raise ValueError("immutable input manifest is absent")
    manifest = manifest_snapshot.to_dict() or {}
    def fetch_part(index: int) -> Mapping[str, Any] | None:
        part_ref = parts_collection.document(f"part-{index:06d}")
        snapshot = (
            part_ref.get() if transaction is None
            else part_ref.get(transaction=transaction)
        )
        if not snapshot.exists:
            return None
        return snapshot.to_dict() or {}
    return _reconstruct_verified_parts(input_ref, manifest, fetch_part)


def _source_input_scope(context_id: str, draft_id: str, source_id: int, input_epoch: int) -> dict[str, Any]:
    if any(not isinstance(value, str) or not value or "/" in value
           for value in (context_id, draft_id)):
        raise ValueError("source input context and draft IDs must be non-empty path-safe strings")
    if isinstance(source_id, bool) or not isinstance(source_id, int) or source_id < 1:
        raise ValueError("source input source ID must be a positive integer")
    if isinstance(input_epoch, bool) or not isinstance(input_epoch, int) or input_epoch < 1:
        raise ValueError("source input epoch must be a positive integer")
    return {
        "context_id": context_id,
        "draft_id": draft_id,
        "source_id": source_id,
        "input_epoch": input_epoch,
    }


def _source_input_ref(scope: dict[str, Any], digest: str) -> str:
    return (
        f"telegram_sessions/{scope['context_id']}/drafts/{scope['draft_id']}"
        f"/messages/{scope['source_id']}/transcript_parts/"
        f"input-{scope['input_epoch']}-{digest}-manifest"
    )


def _source_input_ref_parts(input_ref: str) -> tuple[str, str, int, int, str]:
    parts = input_ref.split("/")
    if (len(parts) != 8 or parts[0] != "telegram_sessions" or parts[2] != "drafts"
            or parts[4] != "messages" or parts[6] != "transcript_parts"
            or not all(parts[index] and "/" not in parts[index] for index in (1, 3))
            or re.fullmatch(r"[0-9]+", parts[5]) is None):
        raise ValueError("source input ref must identify a source transcript-parts manifest")
    match = re.fullmatch(r"input-([1-9][0-9]*)-([0-9a-f]{64})-manifest", parts[7])
    if match is None:
        raise ValueError("source input ref must identify a source transcript-parts manifest")
    source_id, input_epoch = int(parts[5]), int(match.group(1))
    if source_id < 1 or str(source_id) != parts[5] or str(input_epoch) != match.group(1):
        raise ValueError("source input ref is not canonical")
    return parts[1], parts[3], source_id, input_epoch, match.group(2)


def _source_input_storage(client: Any, input_ref: str) -> tuple[Any, Any, str, str, dict[str, Any]]:
    context_id, draft_id, source_id, input_epoch, ref_digest = _source_input_ref_parts(input_ref)
    scope = _source_input_scope(context_id, draft_id, source_id, input_epoch)
    if _source_input_ref(scope, ref_digest) != input_ref:
        raise ValueError("source input ref is not canonical")
    collection = (client.collection("telegram_sessions").document(context_id).collection("drafts")
                  .document(draft_id).collection("messages").document(str(source_id))
                  .collection("transcript_parts"))
    prefix = f"input-{input_epoch}-{ref_digest}-part-"
    return collection.document(f"input-{input_epoch}-{ref_digest}-manifest"), collection, prefix, ref_digest, scope


def _validate_source_scope_and_schema(
    manifest: Mapping[str, Any], expected_scope: Mapping[str, Any], ref_scope: Mapping[str, Any],
) -> None:
    _check_source_scope(expected_scope, ref_scope)
    expected_keys = {"input_ref", "ready", "part_count", "byte_length", "sha256", *ref_scope}
    if set(manifest) != expected_keys:
        raise ValueError("source input manifest has an unexpected schema")


def _check_source_scope(expected_scope: Mapping[str, Any], ref_scope: Mapping[str, Any]) -> None:
    if any(type(ref_scope[key]) is not type(value) or ref_scope[key] != value
           for key, value in expected_scope.items()):
        raise ValueError("source input ref belongs to a different context, draft, source or epoch")


def stage_source_input_parts(
    client: Any | None,
    *,
    context_id: str,
    draft_id: str,
    source_id: int,
    input_epoch: int,
    payload: bytes,
) -> StagedSourceInput:
    """Write immutable content-addressed parts without publishing a ready manifest.

    The source owner publishes the returned manifest in its own transaction after
    checking its fence and checkpoint. Parts for different bytes never share a path.
    """
    if not isinstance(payload, bytes):
        raise TypeError("payload must be bytes")
    scope = _source_input_scope(context_id, draft_id, source_id, input_epoch)
    parts = _split_payload(payload)
    digest = hashlib.sha256(payload).hexdigest()
    input_ref = _source_input_ref(scope, digest)
    db = _db(client)
    manifest_ref, parts_collection, part_prefix, ref_digest, ref_scope = _source_input_storage(db, input_ref)
    manifest = _ready_manifest(input_ref, len(parts), len(payload), digest, **scope)

    current = manifest_ref.get()
    if current.exists:
        existing_manifest = current.to_dict() or {}
        _validate_source_scope_and_schema(existing_manifest, scope, ref_scope)
        _validate_ready_manifest(
            input_ref, existing_manifest, expected_binding=ref_scope, ref_digest=ref_digest,
        )
        if dict(existing_manifest) != manifest:
            raise ValueError("source input ref already has a different manifest")
        # Exact replay of a published input is read-only; a damaged ready set is
        # surfaced to the caller and never silently repaired.
        _reconstruct_verified_parts(
            input_ref, existing_manifest,
            lambda index: _read_source_part(parts_collection, part_prefix, index),
            ref_digest=digest, expected_binding=scope,
        )
        return StagedSourceInput(input_ref=input_ref, manifest=existing_manifest)

    for index, part in enumerate(parts):
        part_ref = parts_collection.document(f"{part_prefix}{index:06d}")
        existing = part_ref.get()
        expected = {"input_ref": input_ref, "index": index, "payload": part}
        if existing.exists:
            if (existing.to_dict() or {}) != expected:
                raise ValueError("content-addressed source input part conflicts with staged bytes")
        else:
            part_ref.set(expected)
    return StagedSourceInput(input_ref=input_ref, manifest=manifest)


def _read_source_part(
    collection: Any, prefix: str, index: int, *, transaction: Any = None,
) -> Mapping[str, Any] | None:
    ref = collection.document(f"{prefix}{index:06d}")
    snapshot = ref.get() if transaction is None else ref.get(transaction=transaction)
    return (snapshot.to_dict() or {}) if snapshot.exists else None


def verify_staged_source_input_parts(
    client: Any | None,
    staged: StagedSourceInput,
) -> bytes:
    """Read and verify every staged part before its manifest is published."""
    if not isinstance(staged, StagedSourceInput):
        raise TypeError("staged must be a StagedSourceInput")
    db = _db(client)
    ref = staged.input_ref
    manifest = staged.manifest
    scope = _source_input_scope(
        manifest.get("context_id"), manifest.get("draft_id"),
        manifest.get("source_id"), manifest.get("input_epoch"),
    )
    _, collection, prefix, ref_digest, ref_scope = _source_input_storage(db, ref)
    _validate_source_scope_and_schema(manifest, scope, ref_scope)
    return _reconstruct_verified_parts(
        ref, manifest, lambda index: _read_source_part(collection, prefix, index),
        ref_digest=ref_digest, expected_binding=ref_scope,
    )


def publish_source_input_manifest(client: Any, transaction: Any, staged: StagedSourceInput) -> None:
    """Publish a verified source manifest inside the caller's ownership transaction.

    The transaction verifies the full parts set before setting ready. It must also
    include the caller's source fence/checkpoint/outbox writes.
    """
    if not isinstance(staged, StagedSourceInput):
        raise TypeError("staged must be a StagedSourceInput")
    db = _db(client)
    ref = staged.input_ref
    scope = _source_input_scope(
        staged.manifest.get("context_id"), staged.manifest.get("draft_id"),
        staged.manifest.get("source_id"), staged.manifest.get("input_epoch"),
    )
    manifest_ref, collection, prefix, ref_digest, ref_scope = _source_input_storage(db, ref)
    _validate_source_scope_and_schema(staged.manifest, scope, ref_scope)
    existing = manifest_ref.get(transaction=transaction)
    if existing.exists:
        existing_data = existing.to_dict() or {}
        _validate_source_scope_and_schema(existing_data, scope, ref_scope)
        _validate_ready_manifest(
            ref, existing_data, expected_binding=ref_scope, ref_digest=ref_digest,
        )
        if dict(existing_data) != dict(staged.manifest):
            raise ValueError("source input manifest was published with different bindings")
    # Verify from transaction snapshots immediately before publishing. This makes
    # the ready marker atomic with the complete bytes and the caller's source fence.
    _reconstruct_verified_parts(
        ref, staged.manifest,
        lambda index: _read_source_part(collection, prefix, index, transaction=transaction),
        ref_digest=ref_digest, expected_binding=ref_scope,
    )
    if existing.exists:
        return
    transaction.set(manifest_ref, dict(staged.manifest))


def read_source_input_parts(
    client: Any | None,
    input_ref: str,
    *,
    context_id: str,
    draft_id: str,
    source_id: int,
    input_epoch: int,
    transaction: Any = None,
) -> bytes:
    """Verify a published source manifest and reconstruct bytes before decoding."""
    db = _db(client)
    scope = _source_input_scope(context_id, draft_id, source_id, input_epoch)
    manifest_ref, collection, prefix, ref_digest, ref_scope = _source_input_storage(db, input_ref)
    _check_source_scope(scope, ref_scope)
    snapshot = manifest_ref.get() if transaction is None else manifest_ref.get(transaction=transaction)
    if not snapshot.exists:
        raise ValueError("source input manifest is absent")
    manifest = snapshot.to_dict() or {}
    _validate_source_scope_and_schema(manifest, scope, ref_scope)
    # Reads the same immutable content-addressed parts; this remains safe to use
    # through either the normal or transactional reader. Reconstruct and verify
    # all bytes before the caller decodes UTF-8.
    return _reconstruct_verified_parts(
        input_ref, manifest,
        lambda index: _read_source_part(collection, prefix, index, transaction=transaction),
        ref_digest=ref_digest, expected_binding=ref_scope,
    )


def _has_matching_completion_certificate(
    client: Any, operation_id: str, operation: dict[str, Any],
) -> bool:
    """Require the save intent's immutable certificate before deleting input bytes."""
    save_intent_id = operation.get("save_intent_id")
    doc_id = operation.get("doc_id")
    authorization = operation.get("cleanup_authorization")
    if (operation.get("state") != "completed" or not save_intent_id or not doc_id
            or not isinstance(authorization, dict)):
        return False
    intent_snapshot = client.collection("dialog_save_intents").document(save_intent_id).get()
    if not intent_snapshot.exists:
        return False
    intent = intent_snapshot.to_dict() or {}
    certificate = intent.get("completion_certificate")
    intent_authorization = intent.get("cleanup_authorization")
    if not isinstance(certificate, dict) or not isinstance(intent_authorization, dict):
        return False
    if not (
        intent.get("save_intent_id") == save_intent_id
        and intent.get("doc_id") == doc_id
        and intent_authorization == authorization
        and certificate.get("certificate_id") == authorization.get("certificate_id")
        and certificate.get("operation_id") == operation_id
        and certificate.get("save_intent_id") == save_intent_id
        and certificate.get("doc_id") == doc_id
        and certificate.get("origin_binding") == authorization.get("origin_binding")
        and bool(certificate.get("certificate_id"))
    ):
        return False
    dispatch_operation_id = intent.get("dispatch_operation_id")
    if dispatch_operation_id == operation_id:
        return True
    origin_binding = certificate.get("origin_binding")
    return (
        isinstance(origin_binding, dict)
        and _completion_operation_binding_matches(
            operation, intent, operation_id=operation_id, origin_binding=origin_binding,
        )
    )


def _input_operation_id(input_ref: Any) -> str | None:
    if not isinstance(input_ref, str):
        return None
    match = re.fullmatch(r"dialog_operations/([^/]+)/input_parts/manifest", input_ref)
    return match.group(1) if match else None


def _cleanup_source_operation_id(
    client: Any, operation_id: str, operation: dict[str, Any],
) -> str | None:
    """Resolve only the operation's own accepted input or its authorized create-gate input."""
    input_ref = operation.get("immutable_input_ref")
    if input_ref is None:
        return operation_id
    source_operation_id = _input_operation_id(input_ref)
    digest = operation.get("immutable_input_digest")
    if (source_operation_id is None or not isinstance(digest, str)
            or re.fullmatch(r"[0-9a-f]{64}", digest) is None):
        return None
    if source_operation_id != operation_id:
        save_intent_id = operation.get("save_intent_id")
        if not save_intent_id:
            return None
        intent_snapshot = client.collection("dialog_save_intents").document(save_intent_id).get()
        if not intent_snapshot.exists:
            return None
        intent = intent_snapshot.to_dict() or {}
        if intent.get("dispatch_operation_id") != source_operation_id:
            return None
        source_snapshot = client.collection(OPERATIONS_COLLECTION).document(source_operation_id).get()
        if not source_snapshot.exists:
            return None
        source_operation = source_snapshot.to_dict() or {}
        origin_binding = operation.get("origin_binding")
        if (not isinstance(origin_binding, dict)
                or source_operation.get("immutable_input_ref") != input_ref
                or source_operation.get("immutable_input_digest") != digest
                or not _completion_operation_binding_matches(
                    source_operation, intent, operation_id=source_operation_id,
                    origin_binding=origin_binding,
                )):
            return None
    elif input_ref != f"{OPERATIONS_COLLECTION}/{operation_id}/{INPUT_PARTS_COLLECTION}/manifest":
        return None

    manifest = input_manifest_ref(client, input_ref).get()
    if not manifest.exists:
        return None
    data = manifest.to_dict() or {}
    if (data.get("input_ref") != input_ref or data.get("ready") is not True
            or data.get("sha256") != digest):
        return None
    return source_operation_id


def cleanup_completed_input_parts(
    client: Any | None = None,
    *,
    operation_limit: int = MAX_INPUT_CLEANUP_OPERATIONS,
    part_limit: int = MAX_INPUT_CLEANUP_PARTS,
) -> int:
    """Delete one bounded page of parts for each certificate-authorized save.

    Pending operations are selected only by the marker written atomically with
    their completion certificate. Deleting a page leaves the first remaining
    page at the start of the subcollection query, so a later Checker run resumes
    after process failure without a cursor or historical migration.
    """
    if (isinstance(operation_limit, bool) or not isinstance(operation_limit, int)
            or not 1 <= operation_limit <= MAX_INPUT_CLEANUP_OPERATIONS):
        raise ValueError(f"operation_limit must be from 1 to {MAX_INPUT_CLEANUP_OPERATIONS}")
    if (isinstance(part_limit, bool) or not isinstance(part_limit, int)
            or not 1 <= part_limit <= MAX_INPUT_CLEANUP_PARTS):
        raise ValueError(f"part_limit must be from 1 to {MAX_INPUT_CLEANUP_PARTS}")

    db = _db(client)
    operations = db.collection(OPERATIONS_COLLECTION)
    candidates = operations.where("input_cleanup_state", "==", "pending").limit(operation_limit).stream()
    deleted_count = 0
    for snapshot in candidates:
        operation = snapshot.to_dict() or {}
        if not _has_matching_completion_certificate(db, snapshot.id, operation):
            continue
        source_operation_id = _cleanup_source_operation_id(db, snapshot.id, operation)
        if source_operation_id is None:
            continue
        part_collection = operations.document(source_operation_id).collection(INPUT_PARTS_COLLECTION)
        # The manifest has no index field and is retained as the input tombstone.
        parts = part_collection.where("index", ">=", 0).limit(part_limit).stream()
        batch = db.batch()
        page_count = 0
        for part in parts:
            batch.delete(part.reference)
            page_count += 1
        if page_count:
            batch.commit()
            deleted_count += page_count

        remaining = part_collection.where("index", ">=", 0).limit(1).stream()
        if not next(iter(remaining), None):
            operations.document(snapshot.id).update({"input_cleanup_state": "complete"})
    return deleted_count

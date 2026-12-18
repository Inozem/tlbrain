"""Shared core save lifecycle and Telegram parent fencing."""

from __future__ import annotations

import os
from collections.abc import Mapping
from datetime import datetime
from typing import Any

from core.operations.models import OperationOrigin, OperationState
from services.connectors.telegram.runtime.save_fencing import (
    _GuardedGoogleProxy, _ParentBoundRetryGovernor, _RuntimeClock,
    _TelegramSaveRetryGovernor,
)
from services.connectors.telegram.save import TelegramSaveError, TelegramSavePending


def _get(value: Any, key: str, default: Any = None) -> Any:
    return value.get(key, default) if isinstance(value, Mapping) else getattr(value, key, default)


def _numbered_retry_terminal_stage(
    client: Any, core_governor: Any, parent_governor: Any, *, core_operation_id: str,
    parent_operation_id: str,
) -> tuple[str, Any] | None:
    """Find a durably exhausted core/finalization stage for this exact retry."""
    if not callable(getattr(core_governor, "get_stage", None)):
        core_governor = _TelegramSaveRetryGovernor(client)
    stage_keys = [
        (core_governor, core_operation_id, key)
        for key in ("validate", "classify", "create", "fill", "metadata", "index_dispatch")
    ]
    stage_keys.extend((
        (parent_governor, parent_operation_id, f"telegram.finalize.{core_operation_id}.docs"),
        (parent_governor, parent_operation_id, f"telegram.finalize.{core_operation_id}.drive"),
    ))
    for governor, operation_id, stage_key in stage_keys:
        try:
            if not callable(getattr(governor, "get_stage", None)):
                continue
            terminal_check = getattr(governor, "_is_terminal_stage", None)
            stage = governor.get_stage(operation_id, stage_key)
            if callable(terminal_check):
                terminal = terminal_check(stage)
            else:
                error = getattr(stage, "last_error", None)
                terminal = bool(
                    getattr(stage, "in_flight_attempt_id", None) is None
                    and error is not None
                    and (not getattr(error, "retryable", True)
                         or getattr(stage, "failures", 0)
                         >= getattr(governor, "max_failures", 3))
                )
            if terminal:
                return stage_key, stage
        except Exception:
            continue
    return None


def _reconcile_finalization_read(governor: Any, stage_key: str, callback: Any) -> Any:
    """Confirm a fresh idempotent read or charge its known provider failure."""
    from core.operations.models import OperationError
    from core.operations.retries import ConfirmedStageFailure, ConfirmedStageSuccess, UnknownOutcome
    from services.connectors.telegram.runtime.save_fencing import _provider_error_retryable

    try:
        return ConfirmedStageSuccess(callback())
    except UnknownOutcome:
        raise
    except Exception as error:
        category, service = governor._classified_error(error, stage_key)
        return ConfirmedStageFailure(OperationError(
            code=type(error).__name__.lower(), category=category,
            message=f"Stage execution failed ({type(error).__name__})",
            retryable=_provider_error_retryable(error), service=service,
            stage=stage_key,
        ))


def _run_finalization_read_boundary(
    runtime: Any, *, client: Any, parent_operation_id: str, operation_id: str,
    context_id: str, lease: Any, core_owner: str, core_fence: int,
    retry_governor: Any, boundary: str, callback: Any,
) -> Any:
    """Govern a fresh finalization read on the queue ledger and settle exhaustion safely."""
    from core.integrations.firestore.operations import fail_operation
    from core.operations.models import OperationError
    from core.operations.retries import UnknownOutcome

    bound = _ParentBoundRetryGovernor(
        retry_governor, clock=runtime.clock,
        assert_current=lambda: runtime._assert_parent_lease(
            context_id, parent_operation_id, lease,
        ),
    )
    stage_key = f"telegram.finalize.{operation_id}.{boundary}"
    try:
        return bound.run_stage(
            parent_operation_id, stage_key, callback, now=runtime.clock(),
            owner=_get(lease, "owner"), fence=_get(lease, "fence"),
            reconcile=lambda: _reconcile_finalization_read(bound, stage_key, callback),
            checkpoint_success=False,
        )
    except UnknownOutcome:
        raise
    except Exception as error:
        stage = bound.get_stage(parent_operation_id, stage_key)
        terminal = bool(stage and stage.last_error and (
            not stage.last_error.retryable or stage.failures >= bound.max_failures
        ))
        if not terminal:
            raise
        try:
            runtime._assert_parent_lease(context_id, parent_operation_id, lease)
        except Exception as stale:
            raise UnknownOutcome("Telegram parent queue lease changed before finalizer settlement") from stale
        safe_error = OperationError(
            code=stage.last_error.code, category=stage.last_error.category,
            message=stage.last_error.message, retryable=False,
            service=stage.last_error.service, stage=stage_key,
            sanitized_message=stage.last_error.sanitized_message,
            occurred_at=stage.last_error.occurred_at or runtime.clock(),
            failures=stage.failures,
        )
        if not fail_operation(
            client, operation_id, owner=core_owner, fence=core_fence,
            error=safe_error, now=runtime.clock(),
        ):
            raise RuntimeError("could not settle exhausted finalization read") from error
        try:
            error.telegram_stage_retryable = False
        except Exception:
            pass
        raise


def _accept_core_save(
    runtime: Any, *, context_id: str, draft_id: str, parent_operation_id: str,
    lease: Any, classified: Mapping[str, Any], operation_id: str,
    save_intent_id: str | None, origin_binding: Mapping[str, str] | None,
    origin_operation_ref: str | None,
) -> tuple[dict[str, str], Any, str, Any]:
    """Validate immutable Telegram provenance and accept or reload the shared save."""
    from core.dialogs.saving import accept_save
    from core.integrations.firestore.operations import get_operation

    client = runtime.repository.client
    if origin_binding is None:
        draft = runtime.repository.get_draft(context_id, draft_id) or {}
        origin_binding = {
            "context_id": context_id, "draft_id": draft_id,
            "manifest_digest": draft.get("manifest_digest", ""),
        }
    binding = dict(origin_binding)
    if set(binding) != {"context_id", "draft_id", "manifest_digest"} or any(
        not isinstance(value, str) or not value for value in binding.values()
    ):
        raise ValueError("save origin binding is invalid")
    now = runtime.clock()
    core_operation = get_operation(client, operation_id)
    if core_operation is None:
        accept_save(
            client, dict(classified), operation_id=operation_id,
            caller_binding=f"telegram:{context_id}:{parent_operation_id}",
            origin=OperationOrigin.TELEGRAM, now=now,
            origin_operation_ref=origin_operation_ref or
                f"telegram_sessions/{context_id}/drafts/{draft_id}",
            dialog_time="", save_intent_id=save_intent_id or operation_id,
            write_document=runtime._ledger(
                context_id, parent_operation_id, lease,
            )._write_input_document,
        )
        core_operation = get_operation(client, operation_id)
    if core_operation is None:
        raise RuntimeError("shared save acceptance is unavailable")
    if save_intent_id is not None and core_operation.save_intent_id != save_intent_id:
        raise ValueError("accepted save intent differs from the sealed draft")
    intent_id = core_operation.save_intent_id
    if binding.get("manifest_digest") == "pending":
        binding = {**binding, "manifest_digest": core_operation.immutable_input_digest}
    return binding, core_operation, intent_id, now


class _TelegramSharedSaveRuntime:
    """Coordinate shared save acceptance, receipt finalization, and queue fencing."""

    def reconcile_numbered_retry(
        self, context_id: str, operation: Any, lease: Any, *, intent_id: str,
        retry_governor: Any = None,
    ) -> None:
        """Run the existing marker reconciliation for a numbered retry before audio IO."""
        from core.integrations.firestore.operations import OPERATIONS_COLLECTION, get_operation
        from core.integrations.firestore.save_intents import get_save_intent

        operation_id = _get(operation, "operation_id")
        if not isinstance(operation_id, str) or not isinstance(intent_id, str) or not intent_id:
            raise ValueError("numbered retry binding is invalid")
        shared = get_operation(self.repository.client, operation_id)
        intent = get_save_intent(self.repository.client, intent_id)
        if (shared is None or intent is None or shared.save_intent_id != intent_id
                or intent.state.value not in {"dispatched", "unknown", "confirmed"}
                or not isinstance(shared.immutable_input_digest, str)
                or not shared.immutable_input_digest
                or not isinstance(shared.immutable_input_ref, str)
                or not shared.immutable_input_ref):
            raise ValueError("numbered retry save intent is not reconcilable")
        raw_snapshot = self.repository.client.collection(OPERATIONS_COLLECTION).document(
            operation_id,
        ).get()
        raw_operation = raw_snapshot.to_dict() or {} if raw_snapshot.exists else {}
        binding = raw_operation.get("origin_binding")
        if not isinstance(binding, Mapping) or binding.get("context_id") != context_id:
            raise ValueError("numbered retry origin binding changed")
        if (raw_operation.get("operation_id") != operation_id
                or raw_operation.get("save_intent_id") != intent_id
                or raw_operation.get("origin") != OperationOrigin.TELEGRAM.value
                or raw_operation.get("immutable_input_digest") != shared.immutable_input_digest
                or raw_operation.get("immutable_input_ref") != shared.immutable_input_ref):
            raise ValueError("numbered retry shared operation binding changed")
        draft_id = binding.get("draft_id")
        if not isinstance(draft_id, str) or not draft_id:
            raise ValueError("numbered retry draft binding is unavailable")
        draft = self.repository.get_draft(context_id, draft_id) or {}
        if (binding.get("manifest_digest") != draft.get("manifest_digest")
                or draft.get("active_save_operation_id") != operation_id
                or draft.get("immutable_save_intent_id") != intent_id):
            raise ValueError("numbered retry draft provenance changed")
        # _save_core reloads the original immutable input and advances the same
        # core operation, intent, marker, parent and confirmed stage checkpoints.
        # Its create stage only performs a marker lookup while the intent is
        # dispatched/unknown; confirmed intents continue fill/index without
        # revisiting Telegram audio or issuing another create. A completed core
        # operation is handled by the existing local certificate recovery path.
        if shared.state is not OperationState.COMPLETED:
            self._save_core(
                context_id=context_id, draft_id=draft_id,
                parent_operation_id=operation_id, lease=lease,
                classified={}, core_operation_id=operation_id,
                save_intent_id=intent_id, origin_binding=dict(binding),
                origin_operation_ref=raw_operation.get("origin_operation_ref"),
                numbered_retry_reconciliation=True, retry_governor=retry_governor,
            )

    def _save_core(self, *, context_id: str, draft_id: str, parent_operation_id: str,
                   lease: Any, classified: Mapping[str, Any], core_operation_id: str | None = None,
                   save_intent_id: str | None = None,
                   origin_binding: Mapping[str, str] | None = None,
                   origin_operation_ref: str | None = None,
                   numbered_retry_reconciliation: bool = False,
                   retry_governor: Any = None, **_kwargs: Any) -> Mapping[str, Any]:
        """Advance one provenance-bound shared save through real index confirmation."""
        from core.config import get_root_folder_id
        from core.dialogs.saving import advance_save
        from core.dialogs.completion import finalize_save
        from core.integrations.firestore.folders import get_all_folders, get_folders_by_speaker
        from core.integrations.firestore.operations import (
            claim_operation, fail_operation, get_operation, release_operation,
        )
        from core.integrations.firestore.save_intents import SAVE_INTENTS_COLLECTION, get_save_intent
        from core.operations.models import OperationError
        from core.utils.retry import SINGLE_ATTEMPT_RETRY_POLICY
        from core.operations.outbox import TaskTargetConfig, publish_due_outbox_records
        from core.integrations.firestore.outbox import OutboxTargetKind

        client = self.repository.client
        self._assert_parent_lease(context_id, parent_operation_id, lease)
        operation_id = core_operation_id or parent_operation_id
        binding, core_op, save_intent_id, now = _accept_core_save(
            self, context_id=context_id, draft_id=draft_id,
            parent_operation_id=parent_operation_id, lease=lease,
            classified=classified, operation_id=operation_id,
            save_intent_id=save_intent_id, origin_binding=origin_binding,
            origin_operation_ref=origin_operation_ref,
        )
        owner = f"tg-save-{_get(lease, 'owner')}-{_get(lease, 'fence')}"
        self._assert_parent_lease(context_id, parent_operation_id, lease)
        global_lease = claim_operation(client, operation_id, owner=owner, now=now, lease_seconds=600)
        if global_lease is None:
            current = get_operation(client, operation_id)
            if current is not None and current.state is OperationState.FAILED:
                raise TelegramSaveError(
                    "save", "shared_save_failed", retryable_stage=False,
                )
            raise TelegramSavePending(stage="save")
        core_stage_governor = _TelegramSaveRetryGovernor(
            client, clock=_RuntimeClock(self.clock),
        )
        try:
            self._bind_origin(client, operation_id, owner, global_lease.fence, binding)
            if core_op.state is not OperationState.COMPLETED:
                self._assert_parent_lease(context_id, parent_operation_id, lease)
                root = get_root_folder_id()
                folders = lambda: get_all_folders(client, single_attempt=True)
                core_retry_governor = _ParentBoundRetryGovernor(
                    core_stage_governor,
                    clock=self.clock,
                    assert_current=lambda: self._assert_parent_lease(
                        context_id, parent_operation_id, lease,
                    ),
                )

                def drive_factory():
                    from core.integrations.google_drive.client import build_drive_service_rw
                    service = build_drive_service_rw(retry_policy=SINGLE_ATTEMPT_RETRY_POLICY)
                    return _GuardedGoogleProxy(
                        service,
                        lambda: self._assert_parent_lease(context_id, parent_operation_id, lease),
                    )

                def docs_factory():
                    from core.integrations.google_docs.client import build_docs_service
                    service = build_docs_service(
                        ["https://www.googleapis.com/auth/documents"],
                        retry_policy=SINGLE_ATTEMPT_RETRY_POLICY,
                    )
                    return _GuardedGoogleProxy(
                        service,
                        lambda: self._assert_parent_lease(context_id, parent_operation_id, lease),
                    )

                advance_save(
                    client, operation_id, owner=owner, fence=global_lease.fence, now=self.clock(),
                    folders=folders, root_folder_id=root,
                    speaker_index_lookup=lambda speaker: [
                        row.id for row in get_folders_by_speaker(
                            speaker, client, single_attempt=True,
                        )
                    ], suggestion=lambda *_args: None,
                    drive=drive_factory, docs=docs_factory, governor=core_retry_governor,
                )
            target_url = os.environ.get("VECTOR_SYNC_URL", "").rstrip("/")
            task_queue = os.environ.get("DIALOG_OPERATIONS_QUEUE")
            service_account = os.environ.get("CLOUD_TASKS_OIDC_SERVICE_ACCOUNT_EMAIL")
            if not target_url or not task_queue or not service_account:
                raise RuntimeError("index dispatch is not configured")
            self._assert_parent_lease(context_id, parent_operation_id, lease)
            publish_due_outbox_records(client, {
                OutboxTargetKind.INDEX_DISPATCH: TaskTargetConfig(
                    task_queue, target_url, service_account_email=service_account,
                    audience=target_url,
                )}, now=self.clock(), limit=20)
            self._assert_parent_lease(context_id, parent_operation_id, lease)

            result = finalize_save(
                client, operation_id=operation_id, save_intent_id=save_intent_id,
                owner=owner, fence=global_lease.fence,
                origin_binding=binding,
                now=self.clock(), clock=self.clock,
                retry_policy=SINGLE_ATTEMPT_RETRY_POLICY,
                read_boundary=(
                    (lambda boundary, callback: _run_finalization_read_boundary(
                        self, client=client, parent_operation_id=parent_operation_id,
                        operation_id=operation_id, context_id=context_id, lease=lease,
                        core_owner=owner, core_fence=global_lease.fence,
                        retry_governor=retry_governor, boundary=boundary, callback=callback,
                    )) if retry_governor is not None else None
                ),
            )
            if result is None:
                raise TelegramSavePending(stage="indexing")
            record = get_operation(client, operation_id)
            intent = get_save_intent(client, save_intent_id)
            certificate = (client.collection(SAVE_INTENTS_COLLECTION).document(save_intent_id)
                          .get().to_dict() or {}).get("completion_certificate") or {}
            receipt_ref = certificate.get("receipt_ref")
            receipt_version = certificate.get("receipt_version")
            if not isinstance(receipt_ref, str) or not receipt_ref or receipt_version is None:
                raise RuntimeError("verified index receipt is unavailable")
            return {"operation_id": operation_id, "save_intent_id": save_intent_id,
                    "doc_id": result.document_id, "receipt_ref": receipt_ref,
                    "receipt_version": receipt_version,
                    "folder_id": record.selected_folder_id,
                    "folder_path": (
                        list(record.selected_folder_path)
                        if record.selected_folder_path is not None
                        and all(isinstance(item, str) for item in record.selected_folder_path)
                        else None
                    ),
                    "indexed": True,
                    "completion_certificate": certificate, "title": record.title}
        except Exception as error:
            # A numbered retry is one shared attempt over an unchanged original
            # create gate. Fail only this shared attempt when the intent remains
            # unresolved; never overwrite a positively confirmed marker or an
            # index-pending outcome.
            if numbered_retry_reconciliation and not isinstance(error, TelegramSavePending):
                try:
                    current_intent = get_save_intent(client, save_intent_id)
                    if (current_intent is not None
                            and current_intent.state.value in {"dispatched", "unknown"}):
                        fail_operation(
                            client, operation_id, owner=owner, fence=global_lease.fence,
                            error=OperationError(
                                code="numbered_retry_unresolved", category="execution",
                                message="Numbered retry could not confirm the original save result",
                                retryable=False, stage="save",
                            ), now=self.clock(),
                        )
                    elif (current_intent is not None
                          and current_intent.state.value == "confirmed"):
                        terminal = _numbered_retry_terminal_stage(
                            client, core_stage_governor, retry_governor,
                            core_operation_id=operation_id,
                            parent_operation_id=parent_operation_id,
                        )
                        if terminal is not None:
                            stage_key, stage = terminal
                            previous = stage.last_error
                            fail_operation(
                                client, operation_id, owner=owner, fence=global_lease.fence,
                                error=OperationError(
                                    code=(previous.code if previous is not None
                                          else "numbered_retry_stage_failed"),
                                    category=(previous.category if previous is not None
                                              else "execution"),
                                    message="Confirmed document save could not complete its shared stage",
                                    retryable=False,
                                    service=previous.service if previous is not None else None,
                                    stage=stage_key,
                                    sanitized_message=(previous.sanitized_message
                                                       if previous is not None else None),
                                    occurred_at=(previous.occurred_at
                                                 if previous is not None else self.clock()),
                                    failures=stage.failures,
                                    operation_id=operation_id,
                                ), now=self.clock(),
                            )
                except Exception:
                    pass
            raise
        finally:
            current = get_operation(client, operation_id)
            if current is not None and current.lease_owner == owner:
                release_operation(client, operation_id, owner=owner,
                                  fence=global_lease.fence, now=self.clock())

    def _assert_parent_lease(self, context_id: str, operation_id: str, lease: Any) -> None:
        from core.integrations.firestore.operation_queue import validate_context_queue_lease
        context_ref = self.repository.client.collection("telegram_sessions").document(context_id)
        operation_ref = context_ref.collection("operations").document(operation_id)
        context_snapshot, operation_snapshot = context_ref.get(), operation_ref.get()
        context = context_snapshot.to_dict() or {} if context_snapshot.exists else {}
        operation = operation_snapshot.to_dict() or {} if operation_snapshot.exists else {}
        if (not context_snapshot.exists or not operation_snapshot.exists
                or operation.get("state") != "running"
                or not validate_context_queue_lease(
                    context, operation_id, owner=_get(lease, "owner"),
                    fence=_get(lease, "fence"), now=self.clock(),
                    expiry=context.get("lock_expires_at"),
                )):
            raise PermissionError("Telegram parent queue lease is stale")

    def _bind_origin(self, client: Any, operation_id: str, owner: str, fence: int,
                     binding: Mapping[str, str]) -> None:
        """Persist immutable protocol provenance under the current global save lease."""
        from google.cloud import firestore

        ref = client.collection("dialog_operations").document(operation_id)
        now = self.clock()
        @firestore.transactional
        def bind(tx: Any) -> None:
            snapshot = ref.get(transaction=tx)
            data = snapshot.to_dict() or {} if snapshot.exists else {}
            expiry = data.get("lease_expires_at")
            if (not snapshot.exists or data.get("state") != "running"
                    or data.get("lease_owner") != owner or data.get("fence") != fence
                    or not isinstance(expiry, datetime) or expiry <= now):
                raise PermissionError("shared save lease is stale")
            old = data.get("origin_binding")
            if old is not None and old != dict(binding):
                raise ValueError("shared save origin binding changed")
            if old is None:
                tx.update(ref, {"origin_binding": dict(binding), "updated_at": now})
        bind(client.transaction())

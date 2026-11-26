"""Offline contracts for Telegram's opt-in, pre-Save audio preview path."""

from __future__ import annotations

import asyncio
import hashlib
import json
import threading
from dataclasses import asdict, dataclass, replace
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any

import httpx
import pytest


BOT_TOKEN = "123456:synthetic-preview-token"
WEBHOOK_SECRET = "synthetic-preview-webhook-secret"
CONTROL_URL = "https://telegram.pytest.invalid/internal/dispatch"
DELIVERY_URL = "https://telegram.pytest.invalid/internal/deliver"
TASK_IDENTITY = "telegram-task@synthetic-project.iam.gserviceaccount.com"


class _Clock:
    def __init__(self) -> None:
        self.value = datetime(2026, 11, 24, 12, 0, tzinfo=timezone.utc)

    def __call__(self) -> datetime:
        return self.value

    def advance_to(self, value: datetime | None) -> None:
        if value is not None and value > self.value:
            self.value = value

    def advance(self, seconds: float) -> None:
        self.value += timedelta(seconds=seconds)


class _PreviewSystem:
    """Compose real app, intake, ledger, and preview worker once per test.

    Provisional seam: the future ``TelegramAudioPreviewRuntime`` is composed
    at create_app's existing queue_worker injection point. The intake opt-in is
    applied inside the existing draft selection transaction in this isolated
    test composition; no production preview policy is substituted.
    """

    def __init__(self, *, firestore_fake, sdk_fakes, monkeypatch, clock=None) -> None:
        from core.integrations.firestore.outbox import get_outbox_record, task_payload
        from services.connectors.telegram.app.main import (
            _DurableOutboxPublisher, _notification_runtime, create_app,
        )
        from services.connectors.telegram.client import TelegramClient
        from services.connectors.telegram.intake import TelegramIntake
        from services.connectors.telegram.repository import TelegramRepository
        import services.connectors.telegram.repository._intake as intake_repository
        from tests.fixtures.telegram_audio_media import OGG_OPUS

        self.db = firestore_fake.client_class()
        self.sdk_fakes = sdk_fakes
        self.clock = clock or _Clock()
        self.tasks: list[dict[str, Any]] = []
        self.sent: list[tuple[str, dict[str, Any]]] = []
        self.audio_requests: list[tuple[str, str]] = []
        self.dispatch_observer = None
        self.apps = []
        self.worker_adapters = []
        self.active_delivery_outbox_id = None
        self.processed_delivery_outbox_ids: set[str] = set()
        self._get_outbox_record = get_outbox_record
        self._task_payload = task_payload

        monkeypatch.setattr("core.integrations.firestore.client.get_client", lambda: self.db)
        monkeypatch.setattr("services.connectors.telegram.app.main._allowed_user_ids", lambda: {7})
        for key, value in {
            "TELEGRAM_BOT_TOKEN": BOT_TOKEN,
            "TELEGRAM_ALLOWED_USER_IDS": "7",
            "TELEGRAM_CONTROL_QUEUE": "pytest-telegram-control",
            "TELEGRAM_CONTROL_URL": CONTROL_URL,
            "TELEGRAM_DELIVERY_URL": DELIVERY_URL,
            "CLOUD_TASKS_OIDC_AUDIENCE": "https://telegram.pytest.invalid",
            "OIDC_AUDIENCE": "https://telegram.pytest.invalid",
            "CLOUD_TASKS_OIDC_SERVICE_ACCOUNT_EMAIL": TASK_IDENTITY,
            "OIDC_SERVICE_ACCOUNT_EMAIL": TASK_IDENTITY,
        }.items():
            monkeypatch.setenv(key, value)

        select_forward_draft = intake_repository._select_forward_draft

        def select_opted_in_draft(*args, **kwargs):
            draft = select_forward_draft(*args, **kwargs)
            if draft.is_new:
                draft.data["audio_preview_version"] = 1
            return draft

        monkeypatch.setattr(intake_repository, "_select_forward_draft", select_opted_in_draft)

        from core.integrations.firestore.outbox import (
            OutboxTargetKind, prepare_outbox_record_in_transaction,
            write_prepared_outbox_record,
        )
        from services.connectors.telegram.repository._audio_preview import audio_source_operation_id
        from services.connectors.telegram.models import TelegramSourceMessage

        @dataclass(frozen=True, slots=True)
        class PreviewSourceMessage(TelegramSourceMessage):
            input_epoch: int | None = None
            audio_input_state: str | None = None
            latest_input_message_id: int | None = None
            audio_processing: dict[str, Any] | None = None

        prepared_source_tasks = {}
        prepare_receipt_group = intake_repository._prepare_receipt_group

        def prepare_preview_outbox_before_receipt_writes(client, transaction, **kwargs):
            draft = kwargs["draft"]
            prepared_source_tasks.pop(id(transaction), None)
            source_task = None
            if draft.data.get("audio_preview_version") == 1:
                source_id, epoch = kwargs.get("source_message_id"), 1
                operation_id = audio_source_operation_id(
                    kwargs["context_id"], draft.draft_id, source_id, epoch,
                )
                outbox_id = "tg-preview-source-" + operation_id.removeprefix("tgaudio-")
                source_task = prepare_outbox_record_in_transaction(
                    client, transaction, outbox_id,
                    target_kind=OutboxTargetKind.TELEGRAM_DISPATCH,
                    generation=epoch, schedule_at=kwargs["now"], now=kwargs["now"],
                    operation_id=operation_id, context_id=kwargs["context_id"],
                )
            receipt_work = prepare_receipt_group(client, transaction, **kwargs)
            if source_task is not None:
                prepared_source_tasks[id(transaction)] = source_task
            return receipt_work

        monkeypatch.setattr(
            intake_repository, "_prepare_receipt_group", prepare_preview_outbox_before_receipt_writes,
        )
        prepare_forward_persistence = intake_repository._prepare_forward_persistence

        def prepare_preview_source_work(*args, **kwargs):
            prepared = prepare_forward_persistence(*args, **kwargs)
            draft = args[2]
            source = prepared.source
            source_task = prepared_source_tasks.pop(id(args[1]), None)
            if (source_task is None or draft.data.get("audio_preview_version") != 1
                    or not source.audio_file_id):
                return prepared
            epoch = 1
            write_prepared_outbox_record(args[1], source_task)
            projected_source = PreviewSourceMessage(
                **asdict(source), input_epoch=epoch, audio_input_state="pending",
                latest_input_message_id=source.message_id,
                audio_processing={"fence": 0},
            )
            return replace(
                prepared, source=projected_source,
                additional_outbox_ids=(
                    *prepared.additional_outbox_ids, source_task[2].outbox_id,
                ),
            )

        monkeypatch.setattr(
            intake_repository, "_prepare_forward_persistence", prepare_preview_source_work,
        )

        def telegram_transport(request: httpx.Request) -> httpx.Response:
            path = request.url.path
            method = path.rsplit("/", 1)[-1]
            payload = json.loads(request.content) if request.content else {}
            if path.endswith("/getFile"):
                self.audio_requests.append(("getFile", str(payload.get("file_id"))))
                file_id = str(payload.get("file_id", "audio-file"))
                return httpx.Response(200, json={"ok": True, "result": {
                    "file_id": file_id, "file_path": f"voice/{file_id}.ogg",
                }})
            if request.method == "GET":
                file_id = path.rsplit("/", 1)[-1].removesuffix(".ogg")
                self.audio_requests.append(("download", file_id))
                return httpx.Response(200, content=OGG_OPUS,
                                      headers={"content-type": "audio/ogg"})
            self.sent.append((method, payload))
            return httpx.Response(200, json={"ok": True, "result": {
                "message_id": 8000 + len(self.sent),
            }})

        original_telegram_init = TelegramClient.__init__

        def telegram_init(client, token, *, http_client=None, timeout=30.0):
            return original_telegram_init(
                client, token,
                http_client=httpx.AsyncClient(transport=httpx.MockTransport(telegram_transport)),
                timeout=timeout,
            )

        monkeypatch.setattr(TelegramClient, "__init__", telegram_init)
        monkeypatch.setattr(
            "core.integrations.cloud_tasks.client.enqueue_task",
            lambda **kwargs: self.tasks.append(kwargs),
        )
        monkeypatch.setattr(
            "core.operations.outbox.enqueue_task",
            lambda **kwargs: self.tasks.append(kwargs),
        )

        self.repository = TelegramRepository(self.db)
        from services.connectors.telegram.app import main as telegram_main
        original_first_ack_state = telegram_main._first_ack_state

        def source_ack_state(record):
            work = self.resolve_preview_work(record)
            if work is None:
                return original_first_ack_state(record)
            draft = self.repository.get_draft(work["context_id"], work["draft_id"])
            if (not isinstance(draft, dict)
                    or not isinstance(draft.get("first_ack_notification_id"), str)
                    or not draft.get("first_ack_confirmed_at")):
                return "pending"
            ack = self.repository.get_notification(draft["first_ack_notification_id"])
            return ("delivered" if isinstance(ack, dict)
                    and ack.get("first_ack_confirmed") is True
                    and ack.get("first_ack_confirmed_revision")
                    == draft.get("first_ack_confirmed_revision") else "pending")

        monkeypatch.setattr(telegram_main, "_first_ack_state", source_ack_state)
        from services.connectors.telegram.app.main import _DurableOutboxPublisher
        self.publisher = _DurableOutboxPublisher(self.db)
        self.intake = TelegramIntake(
            repository=self.repository,
            publisher=self.publisher,
            allowed_user_ids={7}, clock=self.clock,
        )
        self._install_preview_retry_composition(monkeypatch)
        self.notification_publisher = _notification_runtime()
        self.notification_publisher.clock = self.clock
        self._bind_retry_delivery_authority()

    def _install_preview_retry_composition(self, monkeypatch) -> None:
        """Route Retry preview through the real callback reservation and durable tasks."""
        from core.integrations.firestore.outbox import create_outbox_record, OutboxTargetKind
        from services.connectors.telegram.repository._notifications.preview import (
            _preview_retry_action_doc_id,
        )

        original_callback = self.intake.handle_callback

        def accept_preview_retry(update):
            callback = update.get("callback_query") if isinstance(update, dict) else None
            message = callback.get("message") if isinstance(callback, dict) else None
            data = callback.get("data") if isinstance(callback, dict) else None
            if isinstance(data, str) and data.startswith("rp:") and isinstance(message, dict):
                chat = message.get("chat") or {}
                actor = callback.get("from") or {}
                token = data[3:]
                context_id = f"{chat.get('id')}_{message.get('message_thread_id', 0) or 0}"
                control = (self.db.collection("telegram_sessions").document(context_id)
                           .collection("receipt_controls").document(token).get().to_dict() or {})
                if control.get("action") == "preview_retry":
                    result = self.repository.accept_receipt_preview_retry_callback(
                        update["update_id"], chat_id=chat["id"], user_id=actor["id"],
                        thread_id=message.get("message_thread_id"),
                        message_id=message["message_id"], control_token=token, now=self.clock(),
                    )
                    self.retry_result = result
                    if result.accepted:
                        action_id = result.operation_id
                        action = (self.db.collection("telegram_audio_preview_actions")
                                  .document(_preview_retry_action_doc_id(action_id)).get().to_dict() or {})
                        for notification_id in action.get("notification_ids", []):
                            notification = self.repository.get_notification(notification_id) or {}
                            if (notification.get("preview_authorized_retry_action_id") != action_id
                                    or notification.get("message_id") is not None):
                                continue
                            outbox_id = "tgpreviewretry-" + hashlib.sha256(
                                f"{action_id}:{notification_id}".encode(),
                            ).hexdigest()
                            create_outbox_record(
                                self.db, outbox_id, target_kind=OutboxTargetKind.TELEGRAM_DISPATCH,
                                generation=1, schedule_at=self.clock(), now=self.clock(),
                                context_id=result.context_id, notification_id=notification_id,
                            )
                            self.publisher.publish(outbox_id)
                    return result
            return original_callback(update)

        monkeypatch.setattr(self.intake, "handle_callback", accept_preview_retry)

    def _bind_retry_delivery_authority(self) -> None:
        """Use persisted action authority on the real protected delivery route."""
        publisher = self.notification_publisher
        original_publish = publisher.publish
        original_publish_part = publisher.publish_audio_preview_part
        active = set()

        async def publish_with_reserved_retry(notification_id, **kwargs):
            if notification_id in active:
                return await original_publish(notification_id, **kwargs)
            notification = self.repository.get_notification(notification_id) or {}
            action_id = notification.get("preview_authorized_retry_action_id")
            outbox_id = self.active_delivery_outbox_id
            expected_outbox_id = (
                "tgpreviewretry-" + hashlib.sha256(
                    f"{action_id}:{notification_id}".encode(),
                ).hexdigest()
                if isinstance(action_id, str) else None
            )
            outbox = self._get_outbox_record(self.db, outbox_id) if isinstance(outbox_id, str) else None
            action_row = None
            if (isinstance(action_id, str) and outbox_id == expected_outbox_id
                    and outbox is not None and outbox.notification_id == notification_id
                    and outbox.context_id == notification.get("context_id")):
                from services.connectors.telegram.repository._notifications.preview import (
                    _preview_retry_action_doc_id,
                )
                action_row = (self.db.collection("telegram_audio_preview_actions")
                              .document(_preview_retry_action_doc_id(action_id)).get().to_dict())
            authorized = (
                isinstance(action_row, dict)
                and action_row.get("action_id") == action_id
                and action_row.get("context_id") == notification.get("context_id")
                and notification_id in action_row.get("notification_ids", [])
                and getattr(getattr(outbox, "target_kind", None), "value", None)
                == "telegram_dispatch"
                and notification.get("preview_authorized_retry_action_id") == action_id
            )
            if (authorized and notification.get("preview_part") is True
                    and notification.get("message_id") is None
            ):
                active.add(notification_id)
                try:
                    disposition = await original_publish_part(
                        notification_id, retry_action_id=action_id,
                    )
                finally:
                    active.remove(notification_id)
                context = (self.db.collection("telegram_sessions")
                           .document(notification["context_id"]).get().to_dict() or {})
                card_id = context.get("latest_receipt_notification_id")
                if isinstance(card_id, str):
                    await original_publish(card_id)
                return disposition
            return await original_publish(notification_id, **kwargs)

        publisher.publish = publish_with_reserved_retry

    def add_worker_app(self):
        from services.connectors.telegram.app.main import create_app
        from services.connectors.telegram.client import TelegramClient

        system = self

        class RealPreviewWorkerAdapter:
            def __init__(self) -> None:
                self.worker = None

            def has_local_audio_input(
                self, context_id, draft_id, source_id, input_epoch,
                carrier_message_id, file_unique_id, file_id,
            ) -> bool:
                return bool(self.worker is not None and self.worker.has_local_audio_input(
                    context_id, draft_id, source_id, input_epoch, carrier_message_id,
                    file_unique_id, file_id,
                ))

            async def handle_task(self, task):
                if system.dispatch_observer is not None:
                    system.dispatch_observer(task)
                work = system.resolve_preview_work(task)
                if work is None:
                    raise AssertionError("unrecognized protected dispatch scope")
                if self.worker is None:
                    from core.integrations.gemini.client import make_client
                    from services.connectors.telegram.audio_preview import TelegramAudioPreviewRuntime

                    self.worker = TelegramAudioPreviewRuntime(
                        repository=system.repository,
                        telegram_client=TelegramClient(BOT_TOKEN),
                        gemini_client_factory=make_client,
                        clock=system.clock,
                    )
                outcome = self.worker.handle_task(work)
                outcome = await outcome if hasattr(outcome, "__await__") else outcome
                if (isinstance(work, dict)
                        and isinstance(work.get("outbox_id"), str)
                        and work["outbox_id"].startswith("tgaudiocheck-")
                        and getattr(outcome, "retryable", False)):
                    from fastapi import HTTPException
                    raise HTTPException(status_code=503, detail="Recovery dispatch pending")
                if all(name in work for name in ("draft_id", "source_id")):
                    system.publish_existing_preview_parts(work)
                context_id = task.get("context_id")
                context = (system.db.collection("telegram_sessions").document(context_id)
                           .get().to_dict() or {}) if isinstance(context_id, str) else {}
                notification_id = context.get("latest_receipt_notification_id")
                if isinstance(notification_id, str):
                    # T018's predicate is wired through the injected publisher:
                    # refresh the real card after a source dispatch settles.
                    await system.notification_publisher.publish(notification_id)
                return outcome

        adapter = RealPreviewWorkerAdapter()
        self.worker_adapters.append(adapter)
        app = create_app(
            intake=self.intake,
            webhook_secret=WEBHOOK_SECRET,
            queue_worker=adapter,
            notification_publisher=self.notification_publisher,
            oidc_verifier=lambda _token: SimpleNamespace(authorized=True),
            audio_recovery_local_input=adapter,
            telegram_enabled=True,
        )
        self.apps.append(app)
        return app

    async def post(self, app, path: str, payload: dict[str, Any], *, webhook=False):
        headers = ({"X-Telegram-Bot-Api-Secret-Token": WEBHOOK_SECRET} if webhook
                   else {"Authorization": "Bearer synthetic-task-token"})
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://telegram.test",
        ) as client:
            return await client.post(path, headers=headers, json=payload)

    def webhook(self, app, update: dict[str, Any]) -> httpx.Response:
        response = asyncio.run(self.post(app, "/telegram/webhook", update, webhook=True))
        return response

    def resolve_preview_work(self, record_or_payload):
        """Resolve a canonical server outbox scope to its exact accepted source."""
        from core.integrations.firestore.outbox import OutboxTargetKind, get_outbox_record
        from services.connectors.telegram.repository._audio_preview import audio_source_operation_id

        payload = self._task_payload(record_or_payload) if hasattr(record_or_payload, "target_kind") else record_or_payload
        if (not isinstance(payload, dict)
                or payload.get("target_kind") != OutboxTargetKind.TELEGRAM_DISPATCH.value
                or payload.get("notification_id") is not None
                or not isinstance(payload.get("context_id"), str)
                or (not isinstance(payload.get("operation_id"), str)
                    and not (isinstance(payload.get("outbox_id"), str)
                             and payload["outbox_id"].startswith("tgaudiocheck-")))):
            return None
        record = get_outbox_record(self.db, payload.get("outbox_id"))
        if (record is None or record.target_kind is not OutboxTargetKind.TELEGRAM_DISPATCH
                or record.context_id != payload.get("context_id")
                or record.operation_id != payload.get("operation_id")
                or record.notification_id is not None):
            return None
        if record.operation_id is None and record.outbox_id.startswith("tgaudiocheck-"):
            check = self.repository.get_audio_lease_check(record.outbox_id)
            if (not isinstance(check, dict) or check.get("context_id") != record.context_id
                    or check.get("outbox_id") != record.outbox_id):
                return None
            draft = self.repository.get_draft(check["context_id"], check["draft_id"])
            source = next((row for row in self.repository.list_messages(
                check["context_id"], check["draft_id"],
            ) if row.get("message_id") == check["source_id"]), None)
            if (not isinstance(draft, dict) or draft.get("audio_preview_version") != 1
                    or not isinstance(source, dict)
                    or source.get("input_epoch") != check.get("input_epoch")):
                return None
            return payload
        if record.operation_id is None:
            return None
        context_ref = self.db.collection("telegram_sessions").document(record.context_id)
        for draft_snapshot in context_ref.collection("drafts").stream():
            draft_id = draft_snapshot.id
            draft = draft_snapshot.to_dict() or {}
            if draft.get("audio_preview_version") != 1:
                continue
            for source in self.repository.list_messages(record.context_id, draft_id):
                source_id, epoch = source.get("message_id"), source.get("input_epoch")
                if (type(source_id) is int and type(epoch) is int
                        and source.get("audio_file_id")
                        and audio_source_operation_id(record.context_id, draft_id, source_id, epoch)
                        == record.operation_id):
                    return {
                        **self._task_payload(record), "draft_id": draft_id,
                        "source_id": source_id, "input_epoch": epoch,
                    }
        return None

    def source_message_ids(self) -> set[int]:
        result = set()
        for context_snapshot in self.db.collection("telegram_sessions").stream():
            for draft_snapshot in self.db.collection("telegram_sessions").document(
                context_snapshot.id,
            ).collection("drafts").stream():
                draft = draft_snapshot.to_dict() or {}
                if draft.get("audio_preview_version") == 1:
                    result.update(row["message_id"] for row in self.repository.list_messages(
                        context_snapshot.id, draft_snapshot.id,
                    ) if row.get("audio_file_id") and self.source_task(row["message_id"]))
        return result

    def source_task(self, message_id: int):
        from core.integrations.firestore.outbox import OutboxTargetKind, get_outbox_record
        from services.connectors.telegram.repository._audio_preview import audio_source_operation_id

        for context_snapshot in self.db.collection("telegram_sessions").stream():
            context_id = context_snapshot.id
            for draft_snapshot in self.db.collection("telegram_sessions").document(
                context_id,
            ).collection("drafts").stream():
                draft_id = draft_snapshot.id
                draft = draft_snapshot.to_dict() or {}
                if draft.get("audio_preview_version") != 1:
                    continue
                source = next((row for row in self.repository.list_messages(context_id, draft_id)
                               if row.get("message_id") == message_id), None)
                if not isinstance(source, dict):
                    continue
                epoch = source.get("input_epoch")
                if type(epoch) is not int:
                    continue
                operation_id = audio_source_operation_id(context_id, draft_id, message_id, epoch)
                outbox_id = "tg-preview-source-" + operation_id.removeprefix("tgaudio-")
                record = get_outbox_record(self.db, outbox_id)
                if (record is not None and record.target_kind is OutboxTargetKind.TELEGRAM_DISPATCH
                        and record.context_id == context_id and record.operation_id == operation_id):
                    return self._task_payload(record)
        return None

    def publish_existing_preview_parts(self, work: dict[str, Any]) -> None:
        from services.connectors.telegram.app.main import _DurableOutboxPublisher

        source = next((row for row in self.repository.list_messages(
            work["context_id"], work["draft_id"],
        ) if row.get("message_id") == work["source_id"]), None)
        manifest = source.get("transcription_response_manifest") if isinstance(source, dict) else None
        parts = manifest.get("parts") if isinstance(manifest, dict) else None
        if not isinstance(parts, list):
            return
        for part in parts:
            notification_id = part.get("notification_id") if isinstance(part, dict) else None
            notification = self.repository.get_notification(notification_id) if notification_id else None
            if (not isinstance(notification, dict) or notification.get("state") == "delivered"
                    or notification.get("preview_authorized_retry_action_id") is not None):
                continue
            outbox_id = notification.get("delivery_outbox_id")
            if isinstance(outbox_id, str):
                _DurableOutboxPublisher(self.db).publish(outbox_id)

    def _record_payload(self, outbox_id: str) -> dict[str, Any]:
        record = self._get_outbox_record(self.db, outbox_id)
        assert record is not None, f"durable outbox row {outbox_id!r} must exist"
        return self._task_payload(record)

    def dispatch_source(self, message_id: int, app=None) -> httpx.Response:
        task = self.source_task(message_id)
        assert task is not None, (
            f"preview source work for accepted audio message {message_id} has not been emitted"
        )
        target_app = app or self.apps[0]
        return asyncio.run(self.post(target_app, "/internal/dispatch", self._record_payload(task["outbox_id"])))

    def deliver(self, outbox_id: str, app=None) -> httpx.Response:
        task = self._record_payload(outbox_id)
        assert task.get("notification_id"), "only durable notification work uses /internal/deliver"
        notification = self.repository.get_notification(task["notification_id"])
        if notification is not None:
            self.clock.advance_to(notification.get("receipt_deadline"))
        target_app = app or self.apps[0]
        prior_outbox_id = getattr(self, "active_delivery_outbox_id", None)
        self.active_delivery_outbox_id = outbox_id
        try:
            response = asyncio.run(self.post(target_app, "/internal/deliver", task))
        finally:
            self.active_delivery_outbox_id = prior_outbox_id
        if response.status_code == 200:
            self.processed_delivery_outbox_ids.add(outbox_id)
            if notification is not None and notification.get("preview_part") is True:
                self.dispatch_source(notification["source_id"], target_app)
        return response

    def drain_deliveries(self) -> None:
        """Deliver each queued notification through its canonical /internal/deliver task."""
        cursor = 0
        while cursor < len(self.tasks):
            queued = self.tasks[cursor]
            cursor += 1
            payload = queued.get("body", {})
            outbox_id = payload.get("outbox_id")
            if not isinstance(outbox_id, str) or outbox_id in self.processed_delivery_outbox_ids:
                continue
            record = self._get_outbox_record(self.db, outbox_id)
            if record is None or record.notification_id is None:
                continue
            self.clock.advance_to(record.schedule_at)
            notification = self.repository.get_notification(record.notification_id)
            if outbox_id.startswith("tgcard-close-") and notification is not None:
                self.clock.advance_to(notification.get("receipt_deadline"))
            response = self.deliver(outbox_id)
            assert response.status_code == 200, response.text

    def replay_preview_deliveries(self) -> None:
        """Replay committed preview part outboxes so the real route refreshes Save readiness."""
        for snapshot in self.db.collection("notification_outbox").stream():
            row = snapshot.to_dict() or {}
            outbox_id = row.get("delivery_outbox_id")
            notification_id = row.get("notification_id")
            if (row.get("preview_part") is not True
                    or not isinstance(outbox_id, str)
                    or not isinstance(notification_id, str)):
                continue
            response = self.deliver(outbox_id)
            assert response.status_code == 200, response.text

    def latest_card(self, context_id: str) -> dict[str, Any] | None:
        context = self.db.collection("telegram_sessions").document(context_id).get().to_dict() or {}
        notification_id = context.get("latest_receipt_notification_id")
        return self.repository.get_notification(notification_id) if notification_id else None

    def replies_to(self, message_id: int) -> list[dict[str, Any]]:
        return [payload for method, payload in self.sent
                if method == "sendMessage"
                and payload.get("reply_parameters", {}).get("message_id") == message_id]


def _forward(
    message_id: int,
    update_id: int,
    *,
    kind: str,
    text: str | None = None,
    file_id: str | None = None,
    date: int = 1_793_000_000,
    thread_id: int | None = 5,
) -> dict[str, Any]:
    message: dict[str, Any] = {
        "message_id": message_id, "date": date,
        "chat": {"id": 77, "type": "private"}, "from": {"id": 7},
        "message_thread_id": thread_id,
        "forward_origin": {"type": "user", "sender_user": {"id": 44,
                           "first_name": "Synthetic"}, "date": date - 60},
    }
    if thread_id is None:
        message.pop("message_thread_id")
    if kind == "text":
        message["text"] = text
    else:
        message["voice"] = {
            "file_id": file_id or f"audio-{message_id}",
            "file_unique_id": f"same-audio-{message_id}", "mime_type": "audio/ogg",
        }
    return {"update_id": update_id, "message": message}


def _accepted_draft(system: _PreviewSystem, expected_ids: list[int]) -> tuple[str, str]:
    context_id = "77_5"
    context = system.db.collection("telegram_sessions").document(context_id).get().to_dict()
    assert context is not None
    draft_id = context["active_draft_id"]
    draft = system.db.collection("telegram_sessions").document(context_id).collection(
        "drafts").document(draft_id).get().to_dict()
    assert draft is not None
    assert draft.get("audio_preview_version") == 1
    assert [row["message_id"] for row in system.repository.list_messages(context_id, draft_id)] == expected_ids
    return context_id, draft_id


def _queue_transcript(sdk_fakes, text: str) -> None:
    from google.genai import types

    sdk_fakes.gemini.queue("generate_content", response=types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(parts=[types.Part(text=text)]))],
    ))


def _assert_no_pre_save_analysis(system: _PreviewSystem, expected_audio_calls: int) -> None:
    events = system.sdk_fakes.trace
    gemini = [event for event in events if event.get("boundary") == "gemini"
              and event.get("operation") == "generate_content"]
    assert len(gemini) == expected_audio_calls
    for event in gemini:
        arguments = event["arguments"]
        assert arguments["model"] == "gemini-3.5-transcribe"
        assert arguments["contents"].inline_data is not None
        audio_config = arguments["config"].audio_transcription_config
        assert audio_config.mode == "VERBATIM"
        assert audio_config.language_codes == []
    assert not [event for event in events if event.get("boundary") in {"drive", "docs", "qdrant"}]
    assert not [row for row in system.tasks if row.get("body", {}).get("target_kind")
                in {"dialog_operation", "vector_sync", "index_dispatch"}]


@pytest.mark.offline
def test_webhook_and_receipt_are_real_before_preview_work_is_required(
    firestore_fake, sdk_fakes, monkeypatch,
):
    """An opted-in accepted source gets a durable task after real receipt delivery."""
    system = _PreviewSystem(
        firestore_fake=firestore_fake, sdk_fakes=sdk_fakes, monkeypatch=monkeypatch,
    )
    app = system.add_worker_app()
    response = system.webhook(app, _forward(91, 1001, kind="audio", file_id="audio-91"))
    assert response.status_code == 200
    context_id, draft_id = _accepted_draft(system, [91])
    source = system.repository.list_messages(context_id, draft_id)[0]
    assert source["message_id"] == 91
    assert source["audio_file_id"] == "audio-91"
    assert source["transcription_state"] == "pending"
    source_task = system.source_task(91)
    dispatch_attempts = []
    system.dispatch_observer = dispatch_attempts.append
    blocked = asyncio.run(system.post(app, "/internal/dispatch", source_task))
    assert blocked.status_code == 503
    assert system.audio_requests == [] and dispatch_attempts == []
    forged = {**source_task, "draft_id": draft_id, "source_id": 91, "input_epoch": 1}
    rejected = asyncio.run(system.post(app, "/internal/dispatch", forged))
    assert rejected.status_code == 400

    async def post_without_bearer():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://telegram.test",
        ) as client:
            return await client.post("/internal/dispatch", json=source_task)

    unauthorized = asyncio.run(post_without_bearer())
    assert unauthorized.status_code in {401, 403}
    assert system.audio_requests == [] and dispatch_attempts == []

    # The notification uses the actual URL and canonical outbox ID emitted by intake.
    receipt_rows = [row for row in system.tasks
                    if row.get("body", {}).get("notification_id")]
    assert receipt_rows
    notification_row = receipt_rows[0]
    assert notification_row["url"] == DELIVERY_URL
    ack = system.deliver(notification_row["body"]["outbox_id"], app)
    assert ack.status_code == 200, ack.text

    assert system.source_task(91) is not None, (
        "the opted-in real intake path must emit durable preview source work"
    )
    _queue_transcript(sdk_fakes, "ACKed transcript")
    accepted = system.dispatch_source(91, app)
    assert accepted.status_code == 200, accepted.text
    assert len(dispatch_attempts) == 1
    assert dispatch_attempts[0] == system._record_payload(source_task["outbox_id"])
    assert system.audio_requests
    _assert_no_pre_save_analysis(system, expected_audio_calls=1)


@pytest.mark.offline
def test_same_group_out_of_order_webhooks_wait_for_canonical_audio_reply_order(
    firestore_fake, sdk_fakes, monkeypatch,
):
    """D/C/A/B intake with B held behind D replies in A/B/C/D source order."""
    from google.genai import types
    from core.integrations.firestore.folders import upsert_folder

    system = _PreviewSystem(
        firestore_fake=firestore_fake, sdk_fakes=sdk_fakes, monkeypatch=monkeypatch,
    )
    app = system.add_worker_app()
    updates = (
        _forward(204, 1204, kind="audio", file_id="audio-D", date=1_793_100_000),
        _forward(203, 1203, kind="text", text="C text", date=1_793_100_000),
        _forward(201, 1201, kind="text", text="A text", date=1_793_100_000),
        _forward(202, 1202, kind="audio", file_id="audio-B", date=1_793_100_000),
    )
    for update in updates:
        assert system.webhook(app, update).status_code == 200
    context_id, draft_id = _accepted_draft(system, [201, 202, 203, 204])
    assert system.source_message_ids() == {202, 204}
    group_ids = {
        system.repository.get_notification(row["body"]["notification_id"])["receipt_group_id"]
        for row in system.tasks if row.get("body", {}).get("notification_id")
        and system.repository.get_notification(row["body"]["notification_id"])
        and system.repository.get_notification(row["body"]["notification_id"]).get("draft_id") == draft_id
    }
    assert len(group_ids) == 1
    system.drain_deliveries()
    assert system.source_message_ids() == {202, 204}

    _queue_transcript(sdk_fakes, "D transcript")
    system.dispatch_source(204, app)
    assert _assert_transcript(system.repository, context_id, draft_id, 204) == "D transcript"
    assert not system.replies_to(204), "D must wait while the earlier B source is unresolved"
    card = system.latest_card(context_id)
    assert card is not None and not card.get("receipt_control_token")

    _queue_transcript(sdk_fakes, "B transcript")
    system.dispatch_source(202, app)
    system.drain_deliveries()
    system.replay_preview_deliveries()
    assert _accepted_draft(system, [201, 202, 203, 204]) == (context_id, draft_id)
    assert [payload["text"] for payload in system.replies_to(202)] == ["B transcript"]
    assert [payload["text"] for payload in system.replies_to(204)] == ["D transcript"]
    reply_order = [payload["reply_parameters"]["message_id"] for method, payload in system.sent
                   if method == "sendMessage" and payload.get("reply_parameters")]
    assert reply_order == [202, 204]
    assert all(payload.get("chat_id") == 77 and payload.get("message_thread_id") == 5
               for message_id in (202, 204) for payload in system.replies_to(message_id))
    ready_card = system.latest_card(context_id)
    assert ready_card is not None and ready_card.get("receipt_control_token")
    assert _assert_transcript(system.repository, context_id, draft_id, 202) == "B transcript"
    assert _assert_transcript(system.repository, context_id, draft_id, 204) == "D transcript"

    # Replaying protected source work reads the committed transcript without
    # another audio download or recognition call.
    input_requests = len(system.audio_requests)
    replay = system.dispatch_source(202, app)
    assert replay.status_code == 200
    assert replay.json().get("status") in {"noop", "processed"}
    assert len(system.audio_requests) == input_requests
    _assert_no_pre_save_analysis(system, expected_audio_calls=2)

    # Save the mixed source group through the actual webhook callback. The
    # durable server receipt freezes Telegram message order and deduplicates
    # the same callback update.
    callback_data = ready_card["reply_markup"]["inline_keyboard"][0][0]["callback_data"]
    callback = {
        "update_id": 1299,
        "callback_query": {
            "id": "save-mixed-preview",
            "from": {"id": 7},
            "message": {
                "message_id": ready_card["message_id"],
                "date": 1_793_100_000,
                "chat": {"id": 77, "type": "private"},
                "message_thread_id": 5,
            },
            "data": callback_data,
        },
    }
    assert system.webhook(app, callback).status_code == 200
    receipt_ref = (system.db.collection("telegram_sessions").document(context_id)
                   .collection("updates").document("1299"))
    receipt = receipt_ref.get().to_dict()
    assert receipt is not None and receipt.get("accepted") is True
    assert receipt.get("snapshot_message_ids") == [201, 202, 203, 204]
    save_operation_id = receipt.get("operation_id")
    assert isinstance(save_operation_id, str) and save_operation_id
    saving_card = system.latest_card(context_id)
    assert saving_card is not None and saving_card.get("save_operation_id") == save_operation_id

    assert system.webhook(app, callback).status_code == 200
    assert receipt_ref.get().to_dict() == receipt
    assert system.latest_card(context_id).get("save_operation_id") == save_operation_id
    for key, value in {
        "ROOT_FOLDER_URL": "https://drive.google.com/drive/folders/pytest-synthetic-root",
        "GOOGLE_REFRESH_TOKEN": "pytest-synthetic-refresh",
        "GOOGLE_CLIENT_ID": "pytest-synthetic-client",
        "GOOGLE_CLIENT_SECRET": "pytest-synthetic-secret",
        "DIALOG_OPERATIONS_QUEUE": "pytest-dialog-operations-queue",
        "VECTOR_SYNC_URL": "https://vector-sync.pytest.invalid",
    }.items():
        monkeypatch.setenv(key, value)
    upsert_folder("pytest-synthetic-root", "Root", None, system.db)
    upsert_folder("folder-client", "Client", "pytest-synthetic-root", system.db)
    sdk_fakes.gemini.queue("generate_content", response=types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(parts=[types.Part(
            text=json.dumps({"title": "Mixed audio save", "folder_path": ["Client"]}),
        )]))],
    ))
    sdk_fakes.gemini.queue("generate_content", response=types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(parts=[]))],
    ))
    sdk_fakes.drive.queue("files.create", response={"id": "doc-mixed-preview"})
    empty_document = {"revisionId": "rev-empty", "body": {"content": [
        {"paragraph": {"elements": [{"textRun": {"content": "\n"}}]}},
    ]}}
    for _ in range(12):
        sdk_fakes.docs.queue("documents.get", response=empty_document)
    sdk_fakes.docs.queue("documents.batchUpdate", response={"revisionId": "rev-filled"})
    for modified in ("fill-time", "post-fill-time", *(f"readback-{i}" for i in range(10))):
        sdk_fakes.drive.queue("files.get", response={
            "id": "doc-mixed-preview", "mimeType": "application/vnd.google-apps.document",
            "parents": ["folder-client"], "modifiedTime": modified,
        })
    save_task = next(
        row["body"] for row in reversed(system.tasks)
        if row.get("body", {}).get("operation_id") == save_operation_id
        and not row.get("body", {}).get("notification_id")
    )
    audio_requests_before_save = list(system.audio_requests)
    audio_recognition_before_save = len([event for event in sdk_fakes.trace
                                        if event.get("boundary") == "gemini"
                                        and event.get("operation") == "generate_content"
                                        and event.get("arguments", {}).get("model")
                                        == "gemini-3.5-transcribe"])
    from services.connectors.telegram.app import main as telegram_main
    from types import SimpleNamespace
    managed_app = telegram_main.create_app(
        intake=system.intake, webhook_secret=WEBHOOK_SECRET,
        notification_publisher=system.notification_publisher,
        oidc_verifier=lambda _token: SimpleNamespace(authorized=True),
        telegram_enabled=True,
    )
    save_result = asyncio.run(system.post(managed_app, "/internal/dispatch", save_task))
    assert save_result.status_code == 200, save_result.text
    assert save_result.json()["status"] in {"processed", "noop"}
    operation = (system.db.collection("telegram_sessions").document(context_id)
                 .collection("operations").document(save_operation_id).get().to_dict())
    assert operation["state"] in {"running", "completed"}
    fill_events = [event for event in sdk_fakes.trace
                   if event["boundary"] == "docs" and event["operation"] == "documents.batchUpdate"]
    assert len(fill_events) == 1
    document_text = fill_events[0]["arguments"]["body"]["requests"][0]["insertText"]["text"]
    for expected in ("A text", "B transcript", "C text", "D transcript"):
        assert expected in document_text
    assert [document_text.index(value) for value in
            ("A text", "B transcript", "C text", "D transcript")] == sorted(
                document_text.index(value) for value in
                ("A text", "B transcript", "C text", "D transcript"))
    assert len([event for event in sdk_fakes.trace
                if event["boundary"] == "drive" and event["operation"] == "files.create"]) == 1
    index_task = next(
        row for row in system.tasks
        if row.get("url", "").startswith("https://vector-sync.pytest.invalid/sync/doc/")
    )
    from services.vector_sync.app.main import app as vector_app

    def read_saved_document(_doc_id, **_kwargs):
        return document_text

    monkeypatch.setattr("services.vector_sync.app.main.get_file_parent_folder_id",
                        lambda _doc_id: ("folder-client", False, "Mixed audio save"))
    monkeypatch.setattr("services.vector_sync.app.main.read_google_doc", read_saved_document)
    monkeypatch.setattr("core.integrations.google_docs.reader.read_google_doc", read_saved_document)
    monkeypatch.setattr("core.indexing.processor.read_google_doc", read_saved_document)
    assert not [payload for _method, payload in system.sent
                if "Saved and indexed." in payload.get("text", "")]

    async def sync_document():
        transport = httpx.ASGITransport(app=vector_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://vector.test") as client:
            return await client.post("/sync/doc/doc-mixed-preview", json=index_task["body"])

    indexed = asyncio.run(sync_document())
    assert indexed.status_code == 200 and indexed.json()["status"] == "ok", indexed.text
    core_operation = system.db.collection("dialog_operations").document(save_operation_id).get().to_dict()
    receipt = system.db.collection("index_completions").document("doc-mixed-preview").collection(
        "generations").document(core_operation["desired_content_hash"]).get().to_dict()
    assert receipt["status"] == "completed"
    from core.integrations.firestore.outbox import get_outbox_record, task_payload

    wake_task_request = next(
        row for row in system.tasks
        if row.get("body", {}).get("target_kind") == "telegram_dispatch"
        and row.get("body", {}).get("operation_id") == save_operation_id
        and row.get("body", {}).get("notification_id") is None
        and row.get("body", {}).get("outbox_id") != save_task["outbox_id"]
    )
    wake_record = get_outbox_record(system.db, wake_task_request["body"]["outbox_id"])
    assert wake_record is not None and wake_record.operation_id == save_operation_id
    worker = managed_app.state.telegram_queue_worker
    worker.clock = lambda: wake_record.schedule_at
    worker.processor.clock = lambda: wake_record.schedule_at
    worker.processor.save_handler.clock = lambda: wake_record.schedule_at
    continuation = asyncio.run(system.post(
        managed_app, "/internal/dispatch", task_payload(wake_record),
    ))
    assert continuation.status_code == 200, continuation.text
    operation = (system.db.collection("telegram_sessions").document(context_id)
                 .collection("operations").document(save_operation_id).get().to_dict())
    assert operation["state"] == "completed"
    final_card = system.latest_card(context_id)
    assert final_card is not None
    assert final_card["body"] == (
        "Dialog #1: Saved and indexed. Folder: Client. Title: Mixed audio save. "
        "Document: https://docs.google.com/document/d/doc-mixed-preview/edit"
    )
    assert len([event for event in sdk_fakes.trace
                if event["boundary"] == "drive" and event["operation"] == "files.create"]) == 1
    assert system.audio_requests == audio_requests_before_save
    assert (len([event for event in sdk_fakes.trace
                 if event.get("boundary") == "gemini"
                 and event.get("operation") == "generate_content"
                 and event.get("arguments", {}).get("model") == "gemini-3.5-transcribe"])
            == audio_recognition_before_save)


@pytest.mark.offline
def test_late_earlier_audio_invalidates_ready_card_without_replacing_confirmed_reply(
    firestore_fake, sdk_fakes, monkeypatch,
):
    """Late B joins C's draft, invalidates its Save control, then restores readiness."""
    system = _PreviewSystem(
        firestore_fake=firestore_fake, sdk_fakes=sdk_fakes, monkeypatch=monkeypatch,
    )
    app = system.add_worker_app()
    assert system.webhook(app, _forward(
        303, 1303, kind="audio", file_id="audio-C", date=1_793_200_000,
    )).status_code == 200
    context_id, draft_id = _accepted_draft(system, [303])
    system.drain_deliveries()
    assert system.repository.get_draft(context_id, draft_id).get("first_ack_confirmed_at")
    _queue_transcript(sdk_fakes, "C transcript")
    source_result = system.dispatch_source(303, app)
    assert source_result.status_code == 200, source_result.text
    assert source_result.json().get("status") == "processed", source_result.text
    system.drain_deliveries()
    system.replay_preview_deliveries()
    assert _assert_transcript(system.repository, context_id, draft_id, 303) == "C transcript"
    old_c_reply = list(system.replies_to(303))
    assert [payload["text"] for payload in old_c_reply] == ["C transcript"]
    old_card = system.latest_card(context_id)
    assert old_card is not None and old_card.get("receipt_control_token")
    old_token = old_card["receipt_control_token"]
    before_late_audio_calls = len([event for event in sdk_fakes.trace
                                   if event.get("boundary") == "gemini"
                                   and event.get("operation") == "generate_content"])

    assert system.webhook(app, _forward(
        302, 1302, kind="audio", file_id="audio-B", date=1_793_200_000,
    )).status_code == 200
    assert _accepted_draft(system, [302, 303]) == (context_id, draft_id)
    invalidated_card = system.latest_card(context_id)
    assert invalidated_card is not None
    assert invalidated_card.get("receipt_control_token") != old_token
    assert not invalidated_card.get("receipt_control_token")
    old_control = (system.db.collection("telegram_sessions").document(context_id)
                   .collection("receipt_controls").document(old_token).get().to_dict())
    assert old_control is None or old_control.get("state") != "active"
    assert system.replies_to(303) == old_c_reply
    assert len([event for event in sdk_fakes.trace if event.get("boundary") == "gemini"
                and event.get("operation") == "generate_content"]) == before_late_audio_calls

    waiting_card = system.latest_card(context_id)
    assert waiting_card is not None and not waiting_card.get("receipt_control_token")
    _queue_transcript(sdk_fakes, "B transcript")
    system.drain_deliveries()
    late_source_result = system.dispatch_source(302, app)
    assert late_source_result.status_code == 200, late_source_result.text
    assert late_source_result.json().get("status") == "processed", late_source_result.text
    system.drain_deliveries()
    system.replay_preview_deliveries()
    assert _accepted_draft(system, [302, 303]) == (context_id, draft_id)
    assert system.replies_to(303) == old_c_reply
    assert _assert_transcript(system.repository, context_id, draft_id, 302) == "B transcript"
    assert [payload["text"] for payload in system.replies_to(302)] == ["B transcript"]
    current_card = system.latest_card(context_id)
    assert current_card is not None and current_card.get("receipt_control_token")
    assert current_card["receipt_control_token"] != old_token
    assert _assert_transcript(system.repository, context_id, draft_id, 303) == "C transcript"
    assert _assert_transcript(system.repository, context_id, draft_id, 302) == "B transcript"

    _assert_no_pre_save_analysis(system, expected_audio_calls=2)


@pytest.mark.offline
def test_preview_capacity_is_shared_across_workers_and_retried_after_a_slot_frees(
    firestore_fake, sdk_fakes, monkeypatch,
):
    """Three durable source tasks cannot put more than two provider calls in flight."""
    from tests.fixtures import sdk_fakes as sdk_module

    system = _PreviewSystem(
        firestore_fake=firestore_fake, sdk_fakes=sdk_fakes, monkeypatch=monkeypatch,
    )
    first_app, second_app = system.add_worker_app(), system.add_worker_app()
    for message_id in (401, 402, 403):
        assert system.webhook(first_app, _forward(
            message_id, message_id + 1000, kind="audio", file_id=f"audio-{message_id}",
        )).status_code == 200
    context_id, draft_id = _accepted_draft(system, [401, 402, 403])
    system.drain_deliveries()
    assert system.source_message_ids() == {401, 402, 403}
    assert system.worker_adapters[0] is not system.worker_adapters[1]

    entered = threading.Event()
    release = threading.Event()
    attempts = 0
    active = 0
    max_active = 0
    lock = threading.Lock()
    original_generate = sdk_module._AsyncGeminiModels.generate_content

    async def blocked_model_call(self, **kwargs):
        nonlocal active, max_active
        with lock:
            active += 1
            max_active = max(max_active, active)
            if active == 2:
                entered.set()
        try:
            await asyncio.to_thread(release.wait, 10)
            return await original_generate(self, **kwargs)
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(sdk_module._AsyncGeminiModels, "generate_content", blocked_model_call)
    for label in ("first", "second", "third"):
        _queue_transcript(sdk_fakes, f"{label} transcript")

    third_attempted = threading.Event()
    third_payload = system._record_payload(system.source_task(403)["outbox_id"])

    def observe_worker_attempt(task):
        if task.get("outbox_id") == third_payload["outbox_id"]:
            third_attempted.set()

    system.dispatch_observer = observe_worker_attempt

    with ThreadPoolExecutor(max_workers=3) as pool:
        first = pool.submit(system.dispatch_source, 401, first_app)
        second = pool.submit(system.dispatch_source, 402, second_app)
        assert entered.wait(5), "two provider calls did not enter concurrently"
        with lock:
            assert active == 2
            assert max_active == 2
        third = pool.submit(system.dispatch_source, 403, first_app)
        assert third_attempted.wait(5), "the third canonical dispatch was not attempted"
        third.result(timeout=5)
        with lock:
            assert active == 2
            assert max_active == 2
        assert system.webhook(first_app, _forward(
            404, 1404, kind="text", text="ordinary text during preview",
            date=1_793_000_000,
        )).status_code == 200
        assert _accepted_draft(system, [401, 402, 403, 404]) == (context_id, draft_id)
        release.set()
        first.result(timeout=10)
        second.result(timeout=10)
    assert all(adapter.worker is not None for adapter in system.worker_adapters)
    assert system.worker_adapters[0].worker is not system.worker_adapters[1].worker
    # If the third attempt was safely parked, replay its same canonical outbox
    # work after a slot is free; it must then finish without another policy.
    if next(row for row in system.repository.list_messages(context_id, draft_id)
            if row["message_id"] == 403).get("transcription_state") != "completed":
        system.dispatch_source(403, first_app)
    rows = system.repository.list_messages(context_id, draft_id)
    audio_rows = [row for row in rows if row["message_id"] in {401, 402, 403}]
    assert all(row.get("transcription_state") == "completed" for row in audio_rows)
    assert max_active == 2
    _assert_no_pre_save_analysis(system, expected_audio_calls=3)


@pytest.mark.offline
def test_expired_inflight_owner_is_not_redownloaded_and_cannot_publish_stale_text(
    firestore_fake, sdk_fakes, monkeypatch,
):
    """An expired in-flight input awaits authorized resend; its late result is fenced."""
    from tests.fixtures import sdk_fakes as sdk_module

    clock = _Clock()
    system = _PreviewSystem(
        firestore_fake=firestore_fake, sdk_fakes=sdk_fakes, monkeypatch=monkeypatch,
        clock=clock,
    )
    first_app, second_app = system.add_worker_app(), system.add_worker_app()
    assert system.webhook(first_app, _forward(
        501, 1501, kind="audio", file_id="audio-501",
    )).status_code == 200
    context_id, draft_id = _accepted_draft(system, [501])
    system.drain_deliveries()
    assert system.source_task(501) is not None, (
        "the accepted audio must have a durable preview task before lease replay"
    )
    _queue_transcript(sdk_fakes, "stale owner transcript")

    started = threading.Event()
    release = threading.Event()
    calls = 0
    original_generate = sdk_module._AsyncGeminiModels.generate_content

    async def hold_original_result(self, **kwargs):
        nonlocal calls
        calls += 1
        started.set()
        await asyncio.to_thread(release.wait, 10)
        return await original_generate(self, **kwargs)

    monkeypatch.setattr(sdk_module._AsyncGeminiModels, "generate_content", hold_original_result)
    with ThreadPoolExecutor(max_workers=1) as pool:
        old = pool.submit(system.dispatch_source, 501, first_app)
        assert started.wait(5), "the original holder did not reach its model request"
        input_requests = len(system.audio_requests)
        clock.advance(3_600)
        # This is a duplicate durable task after the RPC/lease deadline. It
        # may settle as a safe no-op; it must not start another download or RPC.
        system.dispatch_source(501, second_app)
        assert len(system.audio_requests) == input_requests
        assert calls == 1
        release.set()
        old.result(timeout=10)

    persisted = next(row for row in system.repository.list_messages(context_id, draft_id)
                     if row["message_id"] == 501)
    assert persisted.get("transcription_text") is None
    assert persisted.get("transcription_state") != "completed"
    assert system.replies_to(501) == []
    assert calls == 1
    _assert_no_pre_save_analysis(system, expected_audio_calls=1)


@pytest.mark.offline
def test_preview_keeps_inline_text_and_reads_full_verified_multipart_source_text(
    firestore_fake, sdk_fakes, monkeypatch,
):
    """Large source text round-trips through its verified manifest and exact replies."""
    from core.integrations.firestore.input_parts import read_source_input_parts
    from services.connectors.telegram.audio_preview import split_transcript

    system = _PreviewSystem(
        firestore_fake=firestore_fake, sdk_fakes=sdk_fakes, monkeypatch=monkeypatch,
    )
    app = system.add_worker_app()
    for message_id in (601, 602):
        assert system.webhook(app, _forward(
            message_id, message_id + 1000, kind="audio", file_id=f"audio-{message_id}",
        )).status_code == 200
    context_id, draft_id = _accepted_draft(system, [601, 602])
    system.drain_deliveries()

    inline_text = "Short transcript with \u05e9\u05dc\u05d5\u05dd."
    multipart_text = "\u0414" * (256 * 1024 + 1)
    assert len(multipart_text.encode("utf-8")) > 512 * 1024
    _queue_transcript(sdk_fakes, inline_text)
    _queue_transcript(sdk_fakes, multipart_text)
    for message_id in (601, 602):
        system.dispatch_source(message_id, app)
    system.drain_deliveries()

    rows = {row["message_id"]: row for row in system.repository.list_messages(context_id, draft_id)}
    assert rows[601].get("transcription_text") == inline_text
    assert rows[602].get("transcription_text") is None
    text_ref = rows[602].get("transcription_ref")
    assert isinstance(text_ref, str) and text_ref
    verified = read_source_input_parts(
        system.db, text_ref, context_id=context_id, draft_id=draft_id,
        source_id=602, input_epoch=rows[602]["input_epoch"],
    )
    assert verified == multipart_text.encode("utf-8")

    expected_parts = split_transcript(multipart_text)
    repeated_parts = split_transcript(multipart_text)
    assert [(part.part_number, part.text, part.body) for part in expected_parts] == [
        (part.part_number, part.text, part.body) for part in repeated_parts
    ]
    assert [part.part_number for part in expected_parts] == list(range(1, len(expected_parts) + 1))
    assert "".join(part.text for part in expected_parts) == multipart_text
    assert all(len(part.body) <= 4_000 for part in expected_parts)
    assert all(part.text in part.body and str(part.part_number) in part.body
               for part in expected_parts)
    large_replies = system.replies_to(602)
    assert [payload["text"] for payload in large_replies] == [part.body for part in expected_parts]
    assert all(payload.get("chat_id") == 77 and payload.get("message_thread_id") == 5
               for payload in large_replies)
    inline_replies = system.replies_to(601)
    assert [payload["text"] for payload in inline_replies] == [inline_text]
    assert all(payload.get("chat_id") == 77 and payload.get("message_thread_id") == 5
               for payload in inline_replies)
    assert _assert_transcript(system.repository, context_id, draft_id, 601) == inline_text
    _assert_no_pre_save_analysis(system, expected_audio_calls=2)


def _assert_transcript(repository, context_id: str, draft_id: str, message_id: int) -> str:
    row = next(row for row in repository.list_messages(context_id, draft_id)
               if row["message_id"] == message_id)
    assert row.get("transcription_state") == "completed"
    return row["transcription_text"]


def _seed_preview_ack(system: _PreviewSystem, context_id: str, draft_id: str,
                      source_ids: list[int], *, group_state: str = "closed") -> str:
    """Seed the durable first-card proof and immutable receipt membership."""
    notification_id = f"ack-{draft_id}"
    draft_ref = (system.db.collection("telegram_sessions").document(context_id)
                 .collection("drafts").document(draft_id))
    draft_ref.update({
        "first_ack_confirmed_at": system.clock(),
        "first_ack_notification_id": notification_id,
        "first_ack_confirmed_revision": 1,
    })
    system.db.collection("notification_outbox").document(notification_id).set({
        "notification_id": notification_id, "context_id": context_id,
        "draft_id": draft_id, "kind": "draft_ack", "receipt_card": True,
        "first_ack_confirmed": True, "first_ack_confirmed_revision": 1,
        "state": "delivered", "message_id": 9001,
    })
    system.db.collection("telegram_sessions").document(context_id).collection(
        "receipt_groups"
    ).document(f"group-{draft_id}").set({
        "group_id": f"group-{draft_id}", "context_id": context_id,
        "draft_id": draft_id, "state": group_state,
        "source_message_ids": list(source_ids),
    })
    return notification_id


@pytest.mark.offline
def test_preview_runtime_reuses_named_check_after_enqueue_failure_without_input(
    firestore_fake, sdk_fakes, monkeypatch,
):
    """A failed named-check enqueue is replayable and never starts audio input."""
    from core.integrations.firestore.outbox import (
        OutboxTargetKind, create_outbox_record,
    )
    from services.connectors.telegram.audio_preview import TelegramAudioPreviewRuntime
    from services.connectors.telegram.client import TelegramClient
    from services.connectors.telegram.repository._audio_preview import audio_source_operation_id

    system = _PreviewSystem(
        firestore_fake=firestore_fake, sdk_fakes=sdk_fakes, monkeypatch=monkeypatch,
    )
    context_id, draft_id, source_id, epoch = "42_default", "draft-1", 701, 1
    context = system.db.collection("telegram_sessions").document(context_id)
    context.set({"chat_id": 77, "thread_id": 5})
    context.collection("drafts").document(draft_id).set({
        "draft_id": draft_id, "audio_preview_version": 1, "state": "collecting",
        "ordered_message_ids": [source_id], "dialog_number": 1,
    })
    context.collection("drafts").document(draft_id).collection("messages").document(
        str(source_id)
    ).set({
        "message_id": source_id, "input_epoch": epoch, "transcription_state": "pending",
        "audio_input_state": "pending", "audio_file_id": "audio-701",
        "audio_mime_type": "audio/ogg", "audio_file_extension": ".ogg",
        "latest_input_message_id": source_id, "audio_processing": {"fence": 0},
    })
    source_work_id = "tg-preview-source-701"
    operation_id = audio_source_operation_id(context_id, draft_id, source_id, epoch)
    record = create_outbox_record(
        system.db, source_work_id, target_kind=OutboxTargetKind.TELEGRAM_DISPATCH,
        generation=1, schedule_at=system.clock(), now=system.clock(),
        context_id=context_id, operation_id=operation_id,
    )
    task = system._task_payload(record)
    task.update({
        "target_kind": OutboxTargetKind.TELEGRAM_DISPATCH.value,
        "operation_id": operation_id, "draft_id": draft_id,
        "source_id": source_id, "input_epoch": epoch,
    })

    class FailedPublisher:
        def __init__(self):
            self.ids = []

        def publish(self, outbox_id):
            self.ids.append(outbox_id)
            raise RuntimeError("injected enqueue failure")

    publisher = FailedPublisher()
    worker = TelegramAudioPreviewRuntime(
        repository=system.repository, telegram_client=TelegramClient(BOT_TOKEN),
        gemini_client_factory=lambda **_kwargs: None, clock=system.clock,
        outbox_publisher=publisher, owner="worker-701",
    )
    waiting = asyncio.run(worker.handle_task(task))
    assert waiting.status == "awaiting_first_ack" and waiting.retryable
    assert waiting.source_work_id == record.outbox_id
    assert publisher.ids == [] and not system.audio_requests
    _seed_preview_ack(system, context_id, draft_id, [source_id])
    first = asyncio.run(worker.handle_task(task))
    second = asyncio.run(worker.handle_task(task))
    assert first.retryable and second.retryable
    assert first.source_work_id == second.source_work_id == record.outbox_id
    assert first.status == second.status == "retry_lease_check"
    active_lease = system.repository.current_audio_source_lease(
        context_id, draft_id, source_id, epoch, now=system.clock(),
    )
    assert active_lease is not None
    assert publisher.ids == [active_lease.lease_check_outbox_id] * 2
    source = system.repository.list_messages(context_id, draft_id)[0]
    assert source.get("input_started_at") is None
    assert not system.audio_requests

    class ConfirmingPublisher:
        def __init__(self):
            self.ids = []

        def publish(self, outbox_id):
            from core.integrations.firestore.outbox import record_outbox_delivery_result
            self.ids.append(outbox_id)
            record_outbox_delivery_result(
                system.db, outbox_id, delivered=True, now=system.clock(),
            )

    repair_publisher = ConfirmingPublisher()
    replacement_worker = TelegramAudioPreviewRuntime(
        repository=system.repository, telegram_client=TelegramClient(BOT_TOKEN),
        gemini_client_factory=lambda **_kwargs: None, clock=system.clock,
        outbox_publisher=repair_publisher, owner="replacement-worker-701",
    )
    repaired = asyncio.run(replacement_worker.handle_task(task))
    assert repaired.status == "lease_check_repaired" and repaired.retryable
    assert repaired.source_work_id == record.outbox_id
    assert repair_publisher.ids == [active_lease.lease_check_outbox_id]
    source = system.repository.list_messages(context_id, draft_id)[0]
    assert source.get("input_started_at") is None
    assert not system.audio_requests


@pytest.mark.offline
def test_preview_runtime_commits_before_download_cleanup_and_sends_source_reply(
    firestore_fake, sdk_fakes, monkeypatch,
):
    """The callable preview worker commits transcript before releasing audio."""
    from services.connectors.telegram.audio_preview import TelegramAudioPreviewRuntime
    from services.connectors.telegram.client import TelegramClient
    from core.integrations.firestore.outbox import OutboxTargetKind, create_outbox_record
    from services.connectors.telegram.repository._audio_preview import audio_source_operation_id
    from tests.fixtures import sdk_fakes as sdk_module
    system = _PreviewSystem(
        firestore_fake=firestore_fake, sdk_fakes=sdk_fakes, monkeypatch=monkeypatch,
    )
    context_id, draft_id, source_id, epoch = "42_default", "draft-2", 702, 1
    context = system.db.collection("telegram_sessions").document(context_id)
    context.set({"chat_id": 77, "thread_id": 5})
    context.collection("drafts").document(draft_id).set({
        "draft_id": draft_id, "audio_preview_version": 1, "state": "collecting",
        "ordered_message_ids": [source_id], "dialog_number": 2,
    })
    context.collection("drafts").document(draft_id).collection("messages").document(
        str(source_id)
    ).set({
        "message_id": source_id, "input_epoch": epoch, "transcription_state": "pending",
        "audio_input_state": "pending", "audio_file_id": "audio-702",
        "audio_mime_type": "audio/ogg", "audio_file_extension": ".ogg",
        "latest_input_message_id": source_id,
        "audio_processing": {"stage": "pending", "fence": 0},
    })
    _seed_preview_ack(system, context_id, draft_id, [source_id])
    source_work_id = "tg-preview-source-702"
    operation_id = audio_source_operation_id(context_id, draft_id, source_id, epoch)
    record = create_outbox_record(
        system.db, source_work_id, target_kind=OutboxTargetKind.TELEGRAM_DISPATCH,
        generation=1, schedule_at=system.clock(), now=system.clock(),
        context_id=context_id, operation_id=operation_id,
    )
    task = system._task_payload(record)
    task.update({
        "target_kind": OutboxTargetKind.TELEGRAM_DISPATCH.value,
        "operation_id": operation_id, "draft_id": draft_id,
        "source_id": source_id, "input_epoch": epoch,
    })
    _queue_transcript(sdk_fakes, "committed preview text")
    original_generate = sdk_module._AsyncGeminiModels.generate_content
    provider_calls = 0

    async def fail_once_then_transcribe(self, **kwargs):
        nonlocal provider_calls
        provider_calls += 1
        if provider_calls == 1:
            raise httpx.ConnectError("synthetic transient", request=httpx.Request("POST", "https://gemini.test"))
        return await original_generate(self, **kwargs)

    monkeypatch.setattr(sdk_module._AsyncGeminiModels, "generate_content", fail_once_then_transcribe)
    telegram = TelegramClient(BOT_TOKEN)
    cleanup_states = []
    original_cleanup = telegram.cleanup_download
    cleanup_attempts = 0

    async def check_cleanup(download):
        nonlocal cleanup_attempts
        cleanup_attempts += 1
        cleanup_states.append(system.repository.read_audio_source_transcript(
            context_id, draft_id, source_id, epoch,
        ))
        await original_cleanup(download)
        raise RuntimeError("injected cleanup failure")

    telegram.cleanup_download = check_cleanup
    worker = TelegramAudioPreviewRuntime(
        repository=system.repository, telegram_client=telegram,
        gemini_client_factory=__import__("core.integrations.gemini.client", fromlist=["make_client"]).make_client,
        clock=system.clock,
    )
    result = asyncio.run(worker.handle_task(task))
    assert result.status == "completed" and not result.retryable
    assert _assert_transcript(system.repository, context_id, draft_id, source_id) == "committed preview text"
    assert cleanup_attempts == 3
    assert cleanup_states == ["committed preview text"] * 3
    assert provider_calls == 2
    assert [method for method, _file_id in system.audio_requests] == ["getFile", "download"]
    replies = system.replies_to(source_id)
    assert [row["text"] for row in replies] == ["committed preview text"]
    assert all(row["reply_parameters"]["message_id"] == source_id for row in replies)
    audio_requests = list(system.audio_requests)
    replay = asyncio.run(worker.handle_task(task))
    assert replay.status == "completed" and not replay.retryable
    assert system.audio_requests == audio_requests
    assert cleanup_attempts == 3
    assert system.replies_to(source_id) == replies


@pytest.mark.offline
def test_preview_runtime_waits_for_mixed_source_order_and_uses_full_draft_positions(
    firestore_fake, sdk_fakes, monkeypatch,
):
    """A later voice waits for earlier group audio; text keeps position slots."""
    from core.integrations.firestore.outbox import OutboxTargetKind, create_outbox_record
    from services.connectors.telegram.audio_preview import TelegramAudioPreviewRuntime
    from services.connectors.telegram.client import TelegramClient
    from services.connectors.telegram.repository._audio_preview import audio_source_operation_id
    from services.connectors.telegram.source_order import TELEGRAM_RECEIVED_MESSAGE_ID_V1
    from core.integrations.gemini.client import make_client

    system = _PreviewSystem(
        firestore_fake=firestore_fake, sdk_fakes=sdk_fakes, monkeypatch=monkeypatch,
    )
    context_id, draft_id = "42_default", "draft-mixed"
    context = system.db.collection("telegram_sessions").document(context_id)
    context.set({"chat_id": 77, "thread_id": 5})
    ids = [201, 202, 203, 204]
    context.collection("drafts").document(draft_id).set({
        "draft_id": draft_id, "audio_preview_version": 1, "state": "collecting",
        "ordered_message_ids": ids, "order_version": TELEGRAM_RECEIVED_MESSAGE_ID_V1,
        "dialog_number": 3,
    })
    messages = context.collection("drafts").document(draft_id).collection("messages")
    for message_id in ids:
        is_audio = message_id in {202, 204}
        row = {
            "message_id": message_id, "input_epoch": 1,
            "original_order_key": message_id,
            "transcription_state": "pending" if is_audio else "not_required",
        }
        if is_audio:
            row.update({
                "audio_input_state": "pending", "audio_file_id": f"audio-{message_id}",
                "audio_mime_type": "audio/ogg", "audio_file_extension": ".ogg",
                "latest_input_message_id": message_id,
                "audio_processing": {"stage": "pending", "fence": 0},
            })
        else:
            row["text"] = f"text-{message_id}"
        messages.document(str(message_id)).set(row)
    _seed_preview_ack(system, context_id, draft_id, ids)

    def task_for(message_id):
        operation_id = audio_source_operation_id(context_id, draft_id, message_id, 1)
        record = create_outbox_record(
            system.db, f"source-{message_id}",
            target_kind=OutboxTargetKind.TELEGRAM_DISPATCH, generation=1,
            schedule_at=system.clock(), now=system.clock(),
            context_id=context_id, operation_id=operation_id,
        )
        task = system._task_payload(record)
        task.update({
            "target_kind": OutboxTargetKind.TELEGRAM_DISPATCH.value,
            "operation_id": operation_id, "draft_id": draft_id,
            "source_id": message_id, "input_epoch": 1,
        })
        return task

    task_b, task_d = task_for(202), task_for(204)
    _queue_transcript(sdk_fakes, "D transcript")
    _queue_transcript(sdk_fakes, "B transcript")
    worker = TelegramAudioPreviewRuntime(
        repository=system.repository, telegram_client=TelegramClient(BOT_TOKEN),
        gemini_client_factory=make_client, clock=system.clock,
    )
    late = asyncio.run(worker.handle_task(task_d))
    assert late.status == "waiting_for_preview_order" and late.retryable
    assert system.replies_to(204) == []
    completed = asyncio.run(worker.handle_task(task_b))
    assert completed.status == "completed" and not completed.retryable
    assert [payload["reply_parameters"]["message_id"] for method, payload in system.sent
            if method == "sendMessage" and payload.get("reply_parameters")] == [202, 204]
    notifications = system.db.collection("notification_outbox").stream()
    rows = [snapshot.to_dict() or {} for snapshot in notifications]
    previews = [row for row in rows if row.get("kind") == "audio_preview"]
    assert {row["source_id"]: row["preview_position"] for row in previews} == {202: 2, 204: 4}


@pytest.mark.offline
def test_preview_runtime_continues_parts_after_confirmed_third_send(
    firestore_fake, sdk_fakes, monkeypatch,
):
    """A confirmed third attempt does not hide later parts of the transcript."""
    from core.integrations.firestore.outbox import OutboxTargetKind, create_outbox_record
    from services.connectors.telegram.audio_preview import TelegramAudioPreviewRuntime, split_transcript
    from services.connectors.telegram.client import TelegramClient
    from services.connectors.telegram.repository._audio_preview import audio_source_operation_id
    from core.integrations.gemini.client import make_client

    system = _PreviewSystem(
        firestore_fake=firestore_fake, sdk_fakes=sdk_fakes, monkeypatch=monkeypatch,
    )
    context_id, draft_id, source_id = "42_default", "draft-third-send", 711
    context = system.db.collection("telegram_sessions").document(context_id)
    context.set({"chat_id": 77, "thread_id": 5})
    context.collection("drafts").document(draft_id).set({
        "draft_id": draft_id, "audio_preview_version": 1, "state": "collecting",
        "ordered_message_ids": [source_id], "dialog_number": 4,
    })
    context.collection("drafts").document(draft_id).collection("messages").document(
        str(source_id)
    ).set({
        "message_id": source_id, "input_epoch": 1, "transcription_state": "pending",
        "audio_input_state": "pending", "audio_file_id": "audio-third-send",
        "audio_mime_type": "audio/ogg", "audio_file_extension": ".ogg",
        "latest_input_message_id": source_id,
        "audio_processing": {"stage": "pending", "fence": 0},
    })
    _seed_preview_ack(system, context_id, draft_id, [source_id])
    operation_id = audio_source_operation_id(context_id, draft_id, source_id, 1)
    record = create_outbox_record(
        system.db, "source-third-send", target_kind=OutboxTargetKind.TELEGRAM_DISPATCH,
        generation=1, schedule_at=system.clock(), now=system.clock(),
        context_id=context_id, operation_id=operation_id,
    )
    task = system._task_payload(record)
    task.update({
        "target_kind": OutboxTargetKind.TELEGRAM_DISPATCH.value,
        "operation_id": operation_id, "draft_id": draft_id,
        "source_id": source_id, "input_epoch": 1,
    })
    text = "third attempt transcript " * 350
    parts = split_transcript(text)
    assert len(parts) > 1
    _queue_transcript(sdk_fakes, text)

    create_part = system.repository.create_audio_preview_part_notification
    seeded_notification_ids = set()

    def seed_third_attempt(**kwargs):
        row = create_part(**kwargs)
        if kwargs["part_number"] == 1 and row["notification_id"] not in seeded_notification_ids:
            system.db.collection("notification_outbox").document(
                row["notification_id"]
            ).update({"send_attempts_started": 2})
            seeded_notification_ids.add(row["notification_id"])
            return system.repository.get_notification(row["notification_id"])
        return row

    monkeypatch.setattr(system.repository, "create_audio_preview_part_notification", seed_third_attempt)
    worker = TelegramAudioPreviewRuntime(
        repository=system.repository, telegram_client=TelegramClient(BOT_TOKEN),
        gemini_client_factory=make_client, clock=system.clock,
    )
    result = asyncio.run(worker.handle_task(task))
    assert result.status == "completed" and not result.retryable
    replies = system.replies_to(source_id)
    assert [row["text"] for row in replies] == [part.body for part in parts]
    notification = next(
        (row.to_dict() or {} for row in system.db.collection("notification_outbox").stream()
         if (row.to_dict() or {}).get("source_id") == source_id
         and (row.to_dict() or {}).get("part_number") == 1),
        None,
    )
    assert notification["state"] == "delivered"
    assert notification["send_attempts_started"] == 3

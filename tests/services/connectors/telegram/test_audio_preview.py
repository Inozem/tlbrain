"""Offline contracts for Telegram's opt-in, pre-Save audio preview path."""

from __future__ import annotations

import asyncio
import hashlib
import json
import threading
from dataclasses import dataclass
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

        self.repository = TelegramRepository(self.db, audio_preview_enabled=True)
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
        self.notification_publisher = _notification_runtime()
        self.notification_publisher.clock = self.clock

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

    def add_default_runtime_app(self):
        """Compose the normal managed app, including its default intake factory."""
        from services.connectors.telegram.app.main import create_app
        app = create_app(
            webhook_secret=WEBHOOK_SECRET,
            notification_publisher=self.notification_publisher,
            oidc_verifier=lambda _token: SimpleNamespace(authorized=True),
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
                             and payload["outbox_id"].startswith((
                                 "tgaudiocheck-", "tgaudiodelivery-",
                             ))))):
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
        if record.operation_id is None and record.outbox_id.startswith("tgaudiodelivery-"):
            from services.connectors.telegram.repository._audio_preview import PREVIEW_DELIVERIES
            companion = (self.db.collection(PREVIEW_DELIVERIES)
                         .document(record.outbox_id).get().to_dict() or {})
            if (companion.get("outbox_id") != record.outbox_id
                    or companion.get("context_id") != record.context_id):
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


async def _post_managed_app(app, path: str, payload: dict[str, Any]):
    """Call a specific protected managed app instance, including after restart."""
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://telegram.test",
    ) as client:
        return await client.post(path, headers={"Authorization": "Bearer fake-task"},
                                 json=payload)


def _managed_audio_preview_session(firestore_fake, sdk_fakes, monkeypatch, *,
                                   message_id: int, update_id: int, file_id: str):
    """Create a real Telegram audio source and return its emitted preview task."""
    from tests.services.connectors.telegram.test_save_runtime import (
        _default_telegram_runtime_harness, _selector_loop,
    )
    from services.connectors.telegram.repository import TelegramRepository
    from services.connectors.telegram.repository._audio_preview import audio_source_operation_id

    runtime = _default_telegram_runtime_harness(
        firestore_fake, sdk_fakes, monkeypatch, audio_preview_enabled=True,
    )
    update = {"update_id": update_id, "message": {
        "message_id": message_id, "date": 1793320000,
        "chat": {"id": 77, "type": "private"}, "from": {"id": 7},
        "forward_origin": {"type": "user", "sender_user": {
            "id": 44, "first_name": "Ada"}, "date": 1793310000},
        "voice": {"file_id": file_id, "mime_type": "audio/ogg", "file_size": 32},
    }}
    assert asyncio.run(runtime.webhook(update), loop_factory=_selector_loop).status_code == 200
    acknowledgement = next(item["body"] for item in runtime.task_requests
                           if item["body"].get("notification_id"))
    assert asyncio.run(runtime.deliver(acknowledgement),
                       loop_factory=_selector_loop).status_code == 200
    close_task = next(item["body"] for item in runtime.task_requests
                      if item["body"].get("outbox_id", "").startswith("tgcard-close-"))
    assert asyncio.run(runtime.deliver(close_task),
                       loop_factory=_selector_loop).status_code == 200

    context_id = "77_default"
    repository = TelegramRepository(runtime.db, audio_preview_enabled=True)
    draft_id = repository.get_context(context_id)["active_draft_id"]
    source = next(row for row in repository.list_messages(context_id, draft_id)
                  if row["message_id"] == message_id)
    operation_id = audio_source_operation_id(
        context_id, draft_id, message_id, source["input_epoch"],
    )
    task = next(item["body"] for item in runtime.task_requests
                if item["body"].get("target_kind") == "telegram_dispatch"
                and item["body"].get("operation_id") == operation_id)
    return runtime, repository, context_id, draft_id, source, task


def _restart_managed_telegram_app(runtime):
    from services.connectors.telegram.app.main import create_app

    return create_app(
        webhook_secret="synthetic-webhook-secret",
        notification_publisher=runtime.app.state.telegram_notification_publisher,
        oidc_verifier=lambda _token: type("Identity", (), {"authorized": True})(),
        telegram_enabled=True,
    )


def _sent_inline_button(runtime, notification, text):
    return next(
        button for _method, payload in reversed(runtime.sent)
        if payload.get("message_id") == notification.get("message_id")
        for row in (payload.get("reply_markup") or {}).get("inline_keyboard", [])
        for button in row if button.get("text") == text
    )


def _assert_audio_payload_not_persisted(firestore_fake, task_requests):
    from base64 import b64encode
    from tests.fixtures.telegram_audio_media import OGG_OPUS

    marker = b64encode(OGG_OPUS).decode("ascii")
    stack = [firestore_fake.documents, task_requests]
    while stack:
        value = stack.pop()
        if isinstance(value, dict):
            stack.extend(value.keys())
            stack.extend(value.values())
        elif isinstance(value, (list, tuple, set)):
            stack.extend(value)
        elif isinstance(value, bytes):
            assert OGG_OPUS not in value
        elif isinstance(value, str):
            assert marker not in value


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
    """A new accepted source gets a durable task after real receipt delivery."""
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
def test_default_app_runs_durable_preview_source_after_ack_without_webhook_replay(
    firestore_fake, sdk_fakes, monkeypatch,
):
    """Default ingress persists preview work and managed dispatch honors its ack barrier."""
    system = _PreviewSystem(
        firestore_fake=firestore_fake, sdk_fakes=sdk_fakes, monkeypatch=monkeypatch,
    )
    app = system.add_default_runtime_app()
    intake = system.webhook(app, _forward(92, 1002, kind="audio", file_id="audio-92"))
    assert intake.status_code == 200
    context_id, draft_id = _accepted_draft(system, [92])
    draft = system.repository.get_draft(context_id, draft_id)
    source = next(row for row in system.repository.list_messages(context_id, draft_id)
                  if row["message_id"] == 92)
    assert draft["audio_preview_version"] == 1
    assert source["input_epoch"] == 1 and source["audio_input_state"] == "pending"
    source_task = system.source_task(92)
    assert source_task is not None

    # The task can arrive before its acknowledgement, but must not start input.
    early = asyncio.run(system.post(app, "/internal/dispatch", source_task))
    assert early.status_code == 503
    assert system.audio_requests == []

    ack_task = next(item["body"] for item in system.tasks
                    if item["body"].get("notification_id")
                    and system.repository.get_notification(item["body"]["notification_id"])
                    .get("draft_id") == draft_id)
    ack = system.deliver(ack_task["outbox_id"], app)
    assert ack.status_code == 200, ack.text
    _queue_transcript(sdk_fakes, "Default runtime transcript")
    completed = asyncio.run(system.post(app, "/internal/dispatch", source_task))
    assert completed.status_code == 200, completed.text
    assert completed.json()["status"] == "completed"
    assert _assert_transcript(system.repository, context_id, draft_id, 92) == (
        "Default runtime transcript"
    )
    assert [item[0] for item in system.audio_requests] == ["getFile", "download"]

    # A restart/replay reads the committed text and does not redownload audio.
    replay = asyncio.run(system.post(app, "/internal/dispatch", source_task))
    assert replay.status_code == 200, replay.text
    assert len(system.audio_requests) == 2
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
def test_committed_audio_delivery_outbox_replays_without_audio_or_duplicate_reply(
    firestore_fake, sdk_fakes, monkeypatch,
):
    """The transcript's canonical outbox replays only its bound preview delivery."""
    from core.integrations.firestore.outbox import get_outbox_record, task_payload
    from services.connectors.telegram.client import TelegramClient

    system = _PreviewSystem(
        firestore_fake=firestore_fake, sdk_fakes=sdk_fakes, monkeypatch=monkeypatch,
    )
    app = system.add_default_runtime_app()
    message_id = 3091
    assert system.webhook(app, _forward(
        message_id, 13091, kind="audio", file_id="audio-delivery-outbox",
    )).status_code == 200
    context_id, draft_id = _accepted_draft(system, [message_id])
    system.drain_deliveries()
    transcript = "single committed transcript reply"
    _queue_transcript(sdk_fakes, transcript)
    from services.connectors.telegram.audio_preview import TelegramAudioPreviewRuntime

    original_ready = TelegramAudioPreviewRuntime._publish_ready_previews
    fail_inline_once = True

    async def leave_inline_delivery_pending(worker, *args, **kwargs):
        nonlocal fail_inline_once
        if fail_inline_once:
            fail_inline_once = False
            raise RuntimeError("synthetic inline delivery interruption")
        return await original_ready(worker, *args, **kwargs)

    monkeypatch.setattr(
        TelegramAudioPreviewRuntime, "_publish_ready_previews", leave_inline_delivery_pending,
    )
    release_attempts = []

    from services.connectors.telegram.repository import TelegramRepository

    def fail_source_lease_release(_repository, _lease, *, now):
        release_attempts.append(now)
        raise RuntimeError("synthetic transient lease release failure")

    monkeypatch.setattr(
        TelegramRepository, "release_audio_source_work", fail_source_lease_release,
    )

    cleanup_calls = []
    original_cleanup = TelegramClient.cleanup_download

    async def record_cleanup(client, download):
        cleanup_calls.append(download)
        return await original_cleanup(client, download)

    monkeypatch.setattr(TelegramClient, "cleanup_download", record_cleanup)
    source_response = system.dispatch_source(message_id, app)
    assert source_response.status_code == 503, source_response.text
    assert "pending" in source_response.text.lower()
    source = next(row for row in system.repository.list_messages(context_id, draft_id)
                  if row.get("message_id") == message_id)
    delivery_id = source.get("transcription_delivery_outbox_id")
    assert isinstance(delivery_id, str) and delivery_id.startswith("tgaudiodelivery-")
    delivery_record = get_outbox_record(system.db, delivery_id)
    assert delivery_record is not None
    delivery_task = task_payload(delivery_record)
    assert delivery_task["context_id"] == context_id
    assert delivery_task["generation"] == source["input_epoch"]
    assert delivery_record.operation_id is None and delivery_record.notification_id is None
    emitted_tasks = [task["body"] for task in system.tasks
                     if task.get("body", {}).get("outbox_id") == delivery_id]
    assert emitted_tasks == [delivery_task]
    assert len(release_attempts) == 1
    assert len(cleanup_calls) == 1
    monkeypatch.setattr(TelegramAudioPreviewRuntime, "_publish_ready_previews", original_ready)

    first = asyncio.run(system.post(app, "/internal/dispatch", delivery_task))
    assert first.status_code == 200, first.text
    replies = list(system.replies_to(message_id))
    assert [row["text"] for row in replies] == [transcript]
    downloads = list(system.audio_requests)
    gemini_calls = [event for event in sdk_fakes.trace
                    if event.get("boundary") == "gemini"
                    and event.get("operation") == "generate_content"
                    and event.get("arguments", {}).get("model") == "gemini-3.5-transcribe"]
    assert len(cleanup_calls) == 1
    assert len(downloads) == 2
    assert len(gemini_calls) == 1

    replay = asyncio.run(system.post(app, "/internal/dispatch", delivery_task))
    assert replay.status_code == 200, replay.text
    assert system.audio_requests == downloads
    assert len(cleanup_calls) == 1
    assert len([
        event for event in sdk_fakes.trace
        if event.get("boundary") == "gemini"
        and event.get("operation") == "generate_content"
        and event.get("arguments", {}).get("model") == "gemini-3.5-transcribe"
    ]) == 1
    assert system.replies_to(message_id) == replies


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


@pytest.mark.offline
def test_live_audio_cleanup_finishes_after_indexed_save_then_is_not_replayed(
    firestore_fake, sdk_fakes, monkeypatch,
):
    """A live owner finishes bounded deletion after Save removes its transcript."""
    import threading
    import time
    from core.integrations.firestore.outbox import get_outbox_record, task_payload
    from services.connectors.telegram.client import TelegramClient
    from tests.services.connectors.telegram.test_save_runtime import (
        _selector_loop,
    )

    message_id = 7901
    runtime, repository, context_id, draft_id, source, preview_task = _managed_audio_preview_session(
        firestore_fake, sdk_fakes, monkeypatch, message_id=message_id,
        update_id=27901, file_id="audio-owned-7901",
    )

    transcript = "the exact synthetic transcript survives audio deletion and Save"
    _queue_transcript(sdk_fakes, transcript)
    entered, release = threading.Event(), threading.Event()
    deletion_calls = []
    performed_deletions = []
    original_cleanup = TelegramClient.cleanup_download

    async def controlled_cleanup(client, download):
        deletion_calls.append(download)
        if len(deletion_calls) == 1:
            raise RuntimeError("synthetic first deletion failure")
        if len(deletion_calls) == 2:
            entered.set()
            if not await asyncio.to_thread(release.wait, 30):
                raise TimeoutError("controlled audio deletion was not released")
            raise RuntimeError("synthetic second deletion failure")
        performed_deletions.append(download)
        await original_cleanup(client, download)

    monkeypatch.setattr(TelegramClient, "cleanup_download", controlled_cleanup)
    first_record = get_outbox_record(runtime.db, preview_task["outbox_id"])
    preview_task = task_payload(first_record)
    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(
        lambda: asyncio.run(runtime.dispatch(preview_task), loop_factory=_selector_loop),
    )
    try:
        assert entered.wait(10), "preview did not reach the second deletion attempt"
        context = repository.get_context(context_id)
        draft_id = context["active_draft_id"]
        source = next(row for row in repository.list_messages(context_id, draft_id)
                      if row["message_id"] == message_id)
        assert source["transcription_state"] == "completed"
        assert source["transcription_text"] == transcript
        assert source.get("transcription_ref") is None
        assert len(deletion_calls) == 2 and performed_deletions == []

        deadline = time.monotonic() + 10
        delivered_reply = False
        delivered_record = False
        while time.monotonic() < deadline:
            delivered_reply = any(
                method == "sendMessage"
                and payload.get("reply_parameters", {}).get("message_id") == message_id
                and payload.get("text") == transcript
                for method, payload in runtime.sent
            )
            delivered_record = any(
                (row.to_dict() or {}).get("source_id") == message_id
                and (row.to_dict() or {}).get("preview_part") is True
                and (row.to_dict() or {}).get("state") == "delivered"
                for row in runtime.db.collection("notification_outbox").stream()
            )
            if delivered_reply and delivered_record:
                break
            time.sleep(0.01)
        assert delivered_reply, "the committed transcript reply was not delivered"
        assert delivered_record, "the transcript delivery was not durably confirmed"
        _assert_audio_payload_not_persisted(firestore_fake, runtime.task_requests)

        # This observes the real card state while the first failed attempt is
        # still owned by a live worker; do not fabricate a Save receipt.
        deadline = time.monotonic() + 5
        receipt = None
        save_button = None
        while time.monotonic() < deadline:
            receipt_id = repository.get_context(context_id).get(
                "latest_receipt_notification_id",
            )
            receipt = repository.get_notification(receipt_id) if isinstance(receipt_id, str) else None
            if receipt and receipt.get("receipt_control_token"):
                try:
                    save_button = _sent_inline_button(runtime, receipt, "Save")
                except StopIteration:
                    save_button = None
                if save_button is not None:
                    break
            time.sleep(0.01)
        assert receipt is not None and receipt.get("receipt_control_token"), (
            "preview readiness did not expose the Save control during owned cleanup"
        )
        assert save_button is not None, "Telegram has not delivered the Save button"
        document_id = "doc-audio-cleanup-race"
        _click_receipt_save_and_index(
            runtime, sdk_fakes, monkeypatch, receipt=receipt,
            context_id=context_id, draft_id=draft_id, message_id=message_id,
            expected_text=transcript[:40], document_id=document_id,
        )
        assert repository.get_draft(context_id, draft_id)["state"] == "cleaned"
        assert repository.list_messages(context_id, draft_id) == []
        assert len(deletion_calls) == 2 and performed_deletions == []
    finally:
        release.set()
        executor.shutdown(wait=True)

    preview_result = future.result(timeout=20)
    assert preview_result.status_code == 200, preview_result.text
    assert len(deletion_calls) == 3 and performed_deletions == [deletion_calls[2]]
    assert len({id(resource) for resource in deletion_calls}) == 1
    audio_requests = list(runtime.audio_requests)
    runtime.app.state.telegram_audio_preview_runtime = None
    replay = asyncio.run(runtime.dispatch(preview_task), loop_factory=_selector_loop)
    assert replay.status_code == 200, replay.text
    assert len(deletion_calls) == 3 and runtime.audio_requests == audio_requests


@pytest.mark.offline
def test_lost_download_before_transcript_requests_addressed_resend_after_app_restart(
    firestore_fake, sdk_fakes, monkeypatch,
):
    """An input lost after download start is not fetched again after restart."""
    message_id = 7911
    runtime, repository, context_id, draft_id, source, preview_task = _managed_audio_preview_session(
        firestore_fake, sdk_fakes, monkeypatch, message_id=message_id,
        update_id=27911, file_id="audio-lost-before-text",
    )
    from tests.services.connectors.telegram.test_save_runtime import _selector_loop
    from services.connectors.telegram.audio_preview import TelegramAudioPreviewRuntime
    download_received, release_download = threading.Event(), threading.Event()
    active = {}
    cancellation_acknowledged = threading.Event()
    original_handle = TelegramAudioPreviewRuntime.handle_task

    async def hold_after_download(response):
        if response.request.method == "GET" and response.request.url.path.endswith(".ogg"):
            download_received.set()
            await asyncio.to_thread(release_download.wait, 30)

    async def track_active(worker, *args, **kwargs):
        active["loop"] = asyncio.get_running_loop()
        active["task"] = asyncio.current_task()
        try:
            return await original_handle(worker, *args, **kwargs)
        finally:
            task = asyncio.current_task()
            if task is not None and task.cancelling():
                cancellation_acknowledged.set()

    monkeypatch.setattr(TelegramAudioPreviewRuntime, "handle_task", track_active)
    runtime.audio_response_hook["callback"] = hold_after_download
    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(
        lambda: asyncio.run(runtime.dispatch(preview_task), loop_factory=_selector_loop),
    )
    try:
        assert download_received.wait(10), "audio bytes were not received before simulated loss"
        started = next(row for row in repository.list_messages(context_id, draft_id)
                       if row["message_id"] == message_id)
        assert started.get("input_started_at") is not None
        assert not any(method == "sendMessage" and "Resend audio" in payload.get("text", "")
                       for method, payload in runtime.sent)
        check_task = next(item["body"] for item in runtime.task_requests
                          if item["body"].get("outbox_id", "").startswith("tgaudiocheck-"))
        loop, task = active["loop"], active["task"]
        assert loop.is_running() and task is not None and not task.done()
        loop.call_soon_threadsafe(task.cancel)
        assert cancellation_acknowledged.wait(10), "active handler did not acknowledge cancellation"
    finally:
        release_download.set()
        executor.shutdown(wait=True)
    try:
        failed = future.result(timeout=10)
    except asyncio.CancelledError:
        failed = None
    assert failed is None or failed.status_code in {200, 503}
    lost = next(row for row in repository.list_messages(context_id, draft_id)
                if row["message_id"] == message_id)
    assert lost.get("transcription_state") != "completed"
    assert not [event for event in sdk_fakes.trace
                if event.get("boundary") == "gemini"
                and event.get("operation") == "generate_content"
                and event.get("arguments", {}).get("model") == "gemini-3.5-transcribe"]
    audio_request_count = len(runtime.audio_requests)
    _assert_audio_payload_not_persisted(firestore_fake, runtime.task_requests)

    restarted_app = _restart_managed_telegram_app(runtime)
    from core.integrations.firestore.outbox import get_outbox_record
    lease_check = get_outbox_record(runtime.db, check_task["outbox_id"])
    assert lease_check is not None
    processing = lost.get("audio_processing") or {}
    lease_deadline = max(processing["expires_at"], processing["rpc_deadline_at"])
    runtime.clock.value = max(runtime.clock.value, lease_check.schedule_at, lease_deadline)
    checked = asyncio.run(_post_managed_app(
        restarted_app, "/internal/dispatch", check_task,
    ), loop_factory=_selector_loop)
    assert checked.status_code == 200, checked.text
    awaiting = next(row for row in repository.list_messages(context_id, draft_id)
                    if row["message_id"] == message_id)
    assert awaiting.get("audio_input_state") == "awaiting_resend"
    request_id = awaiting["audio_recovery_request_id"]
    notification_outbox_id = repository.audio_recovery_request_outbox_ids(request_id)[0]
    from core.integrations.firestore.outbox import task_payload
    notification_record = get_outbox_record(runtime.db, notification_outbox_id)
    assert notification_record is not None
    delivery_task = task_payload(notification_record)
    delivered = asyncio.run(_post_managed_app(
        restarted_app, "/internal/deliver", delivery_task,
    ), loop_factory=_selector_loop)
    assert delivered.status_code == 200, delivered.text
    assert len(runtime.audio_requests) == audio_request_count
    prompts = [payload for method, payload in runtime.sent
               if method == "sendMessage" and "Resend audio" in payload.get("text", "")]
    assert len(prompts) == 1
    assert prompts[0]["reply_parameters"]["message_id"] == message_id
    assert any(button.get("text") == "Resend audio"
               for row in prompts[0]["reply_markup"]["inline_keyboard"] for button in row)


@pytest.mark.offline
def test_committed_transcript_survives_reply_failure_and_restarts_without_audio_replay(
    firestore_fake, sdk_fakes, monkeypatch,
):
    """A recreated app retries the saved reply without re-fetching or transcribing."""
    from tests.services.connectors.telegram.test_save_runtime import _selector_loop
    from services.connectors.telegram.client import TelegramClient

    message_id = 7921
    runtime, repository, context_id, draft_id, source, source_task = _managed_audio_preview_session(
        firestore_fake, sdk_fakes, monkeypatch, message_id=message_id,
        update_id=27921, file_id="audio-committed-before-delivery",
    )

    transcript = "durable text outlives the failed Telegram reply"
    _queue_transcript(sdk_fakes, transcript)
    deletion_calls = []
    original_cleanup = TelegramClient.cleanup_download

    async def record_cleanup(client, download):
        deletion_calls.append(download)
        await original_cleanup(client, download)

    monkeypatch.setattr(TelegramClient, "cleanup_download", record_cleanup)
    runtime.bot_responses.append(httpx.Response(429, json={
        "ok": False, "error_code": 429, "parameters": {"retry_after": 7},
    }))
    first = asyncio.run(runtime.dispatch(source_task), loop_factory=_selector_loop)
    assert first.status_code == 503, first.text
    committed = next(row for row in repository.list_messages(context_id, draft_id)
                     if row["message_id"] == message_id)
    assert committed.get("transcription_state") == "completed"
    assert committed.get("transcription_text") == transcript
    preview_manifest = committed["transcription_response_manifest"]
    failed_reply = repository.get_notification(
        preview_manifest["parts"][0]["notification_id"],
    )
    assert failed_reply["last_outcome"] == "rate_limited"
    assert failed_reply["send_attempts_started"] == 1
    assert len(deletion_calls) == 1
    initial_audio_requests = list(runtime.audio_requests)
    transcription_calls = [event for event in sdk_fakes.trace
                           if event.get("boundary") == "gemini"
                           and event.get("operation") == "generate_content"
                           and event.get("arguments", {}).get("model") == "gemini-3.5-transcribe"]
    assert len(transcription_calls) == 1

    _assert_audio_payload_not_persisted(firestore_fake, runtime.task_requests)

    restarted_app = _restart_managed_telegram_app(runtime)
    replay = asyncio.run(_post_managed_app(restarted_app, "/internal/dispatch", source_task),
                         loop_factory=_selector_loop)
    if replay.status_code == 503:
        runtime.clock.value += timedelta(seconds=7)
        replay = asyncio.run(_post_managed_app(
            restarted_app, "/internal/dispatch", source_task,
        ), loop_factory=_selector_loop)
    assert replay.status_code == 200, replay.text
    assert runtime.audio_requests == initial_audio_requests
    assert len([event for event in sdk_fakes.trace
                if event.get("boundary") == "gemini"
                and event.get("operation") == "generate_content"
                and event.get("arguments", {}).get("model") == "gemini-3.5-transcribe"]) == 1
    assert len(deletion_calls) == 1
    delivered_reply = repository.get_notification(failed_reply["notification_id"])
    assert delivered_reply["state"] == "delivered"
    assert delivered_reply["send_attempts_started"] == 2
    assert any(method == "sendMessage"
               and payload.get("reply_parameters", {}).get("message_id") == message_id
               and payload.get("text") == transcript
               for method, payload in runtime.sent)


@pytest.mark.offline
def test_cancelled_cleanup_handler_drops_remaining_attempts_across_redelivery_and_restart(
    firestore_fake, sdk_fakes, monkeypatch,
):
    """Only the live handler owns deletion; cancellation drops its unfinished work."""
    import time
    from tests.services.connectors.telegram.test_save_runtime import (
        _selector_loop,
    )
    from services.connectors.telegram.audio_preview import TelegramAudioPreviewRuntime
    from services.connectors.telegram.client import TelegramClient

    message_id = 7931
    runtime, repository, context_id, draft_id, source, source_task = _managed_audio_preview_session(
        firestore_fake, sdk_fakes, monkeypatch, message_id=message_id,
        update_id=27931, file_id="audio-cleanup-interrupted",
    )
    _queue_transcript(sdk_fakes, "committed before handler cancellation")
    entered, release = threading.Event(), threading.Event()
    cancellation_acknowledged = threading.Event()
    deletion_calls = []
    original_cleanup = TelegramClient.cleanup_download
    original_handle = TelegramAudioPreviewRuntime.handle_task
    active_task = {}

    async def controlled_cleanup(client, download):
        deletion_calls.append(download)
        if len(deletion_calls) == 1:
            raise RuntimeError("synthetic first cleanup failure")
        entered.set()
        await asyncio.to_thread(release.wait, 30)
        raise RuntimeError("synthetic interrupted cleanup retry")

    async def track_active_task(worker, *args, **kwargs):
        active_task["loop"] = asyncio.get_running_loop()
        active_task["task"] = asyncio.current_task()
        try:
            return await original_handle(worker, *args, **kwargs)
        finally:
            task = asyncio.current_task()
            if task is not None and task.cancelling():
                cancellation_acknowledged.set()

    monkeypatch.setattr(TelegramClient, "cleanup_download", controlled_cleanup)
    monkeypatch.setattr(TelegramAudioPreviewRuntime, "handle_task", track_active_task)
    from core.integrations.firestore.outbox import get_outbox_record, task_payload
    source_record = get_outbox_record(runtime.db, source_task["outbox_id"])
    source_task = task_payload(source_record)
    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(
        lambda: asyncio.run(runtime.dispatch(source_task), loop_factory=_selector_loop),
    )
    try:
        assert entered.wait(10), "the owned cleanup retry did not start"
        current = next(row for row in repository.list_messages(context_id, draft_id)
                       if row["message_id"] == message_id)
        assert current.get("transcription_state") == "completed"
        assert deletion_calls[0] is deletion_calls[1]
        lease_check_task = next(item["body"] for item in runtime.task_requests
                                if item["body"].get("outbox_id", "").startswith("tgaudiocheck-"))
        manifest = current.get("transcription_response_manifest")
        assert manifest and manifest["parts"]
        notification_id = manifest["parts"][0]["notification_id"]
        source_notification = None
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            source_notification = repository.get_notification(notification_id)
            if source_notification and source_notification.get("state") == "delivered":
                break
            time.sleep(0.01)
        assert source_notification and source_notification.get("state") == "delivered"
        delivery_tasks = [item["body"] for item in runtime.task_requests
                          if item["body"].get("notification_id")]
        loop, task = active_task["loop"], active_task["task"]
        assert loop.is_running() and task is not None and not task.done()
        loop.call_soon_threadsafe(task.cancel)
        assert cancellation_acknowledged.wait(10), "handler did not acknowledge cancellation"
        release.set()
        try:
            future.result(timeout=10)
        except asyncio.CancelledError:
            pass
    finally:
        release.set()
        executor.shutdown(wait=True)

    restarted_app = _restart_managed_telegram_app(runtime)
    for replay_task, path in ((source_task, "/internal/dispatch"),
                              (lease_check_task, "/internal/dispatch"),
                              *((task, "/internal/deliver") for task in delivery_tasks)):
        replay = asyncio.run(
            _post_managed_app(restarted_app, path, replay_task),
            loop_factory=_selector_loop,
        )
        assert replay.status_code == 200, replay.text
    assert len(deletion_calls) == 2
    assert deletion_calls[0] is deletion_calls[1]
    assert any(method == "sendMessage"
               and payload.get("reply_parameters", {}).get("message_id") == message_id
               for method, payload in runtime.sent)


def _click_receipt_save_and_index(runtime, sdk_fakes, monkeypatch, *, receipt,
                                  context_id, draft_id, message_id, expected_text,
                                  document_id):
    """Use the delivered card, real Save/index workers, and their receipts."""
    from google.genai import types
    from core.integrations.firestore.outbox import get_outbox_record, task_payload
    from tests.services.connectors.telegram.test_save_runtime import _selector_loop

    for key, value in {
        "GOOGLE_REFRESH_TOKEN": "pytest-synthetic-refresh",
        "GOOGLE_CLIENT_ID": "pytest-synthetic-client",
        "GOOGLE_CLIENT_SECRET": "pytest-synthetic-secret",
        "ROOT_FOLDER_URL": "https://drive.google.com/drive/folders/pytest-synthetic-root",
        "DIALOG_OPERATIONS_QUEUE": "pytest-dialog-operations-queue",
        "VECTOR_SYNC_URL": "https://vector-sync.pytest.invalid",
    }.items():
        monkeypatch.setenv(key, value)
    sdk_fakes.gemini.queue("generate_content", response=types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(parts=[types.Part(
            text=json.dumps({"title": "Cleanup retry transcript", "folder_path": ["Client"]}),
        )]))],
    ))
    sdk_fakes.gemini.queue("generate_content", response=types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(parts=[]))],
    ))
    sdk_fakes.drive.queue("files.create", response={"id": document_id})
    for _ in range(12):
        sdk_fakes.docs.queue("documents.get", response={"revisionId": "rev-empty", "body": {
            "content": [{"paragraph": {"elements": [
                {"textRun": {"content": "\n"}},
            ]}}],
        }})
    sdk_fakes.docs.queue("documents.batchUpdate", response={"revisionId": "rev-filled"})
    for index in range(20):
        sdk_fakes.drive.queue("files.get", response={
            "id": document_id, "mimeType": "application/vnd.google-apps.document",
            "parents": ["folder-client"], "modifiedTime": f"cleanup-read-{index}",
        })

    from tests.fixtures import sdk_fakes as sdk_module
    original_execute = sdk_module._Request.execute
    inserted = {"text": None}

    def docs_roundtrip(request, **kwargs):
        result = original_execute(request, **kwargs)
        if request.boundary == "docs" and request.operation == "documents.batchUpdate":
            inserted["text"] = request.args["body"]["requests"][0]["insertText"]["text"]
        if (request.boundary == "docs" and request.operation == "documents.get"
                and request.args.get("documentId") == document_id
                and inserted["text"] is not None):
            return {"revisionId": "rev-filled", "body": {"content": [
                {"paragraph": {"elements": [{"textRun": {"content": inserted["text"]}}]}},
            ]}}
        return result

    monkeypatch.setattr(sdk_module._Request, "execute", docs_roundtrip)
    from services.connectors.telegram.repository import TelegramRepository
    repository = TelegramRepository(runtime.db, audio_preview_enabled=True)
    persisted = repository.read_audio_source_transcript(
        context_id, draft_id, message_id,
        next(row for row in repository.list_messages(context_id, draft_id)
             if row["message_id"] == message_id)["input_epoch"],
    )
    assert persisted and expected_text in persisted
    assert any(method == "sendMessage"
               and payload.get("reply_parameters", {}).get("message_id") == message_id
               and expected_text in payload.get("text", "")
               for method, payload in runtime.sent)
    receipt_button = next(
        button for row in receipt["reply_markup"]["inline_keyboard"]
        for button in row if button.get("text") == "Save"
    )
    sent_button = _sent_inline_button(runtime, receipt, "Save")
    assert sent_button["callback_data"] == receipt_button["callback_data"]
    button = sent_button
    callback = {"update_id": 27990, "callback_query": {
        "id": "click-delivered-audio-save", "from": {"id": 7},
        "message": {"message_id": receipt["message_id"], "date": 1793320000,
                    "chat": {"id": 77, "type": "private"}},
        "data": button["callback_data"],
    }}
    accepted = asyncio.run(runtime.webhook(callback), loop_factory=_selector_loop)
    assert accepted.status_code == 200, accepted.text
    save_operation_id = repository.get_context(context_id)["reserved_operation_id"]
    save_operation = runtime.db.collection("telegram_sessions").document(context_id).collection(
        "operations").document(save_operation_id).get().to_dict()
    assert save_operation["typed_action"]["action"] == "receipt_save"
    assert save_operation["typed_action"]["notification_id"] == receipt["notification_id"]

    managed_app = runtime.app
    for _ in range(12):
        save_task = next(item["body"] for item in reversed(runtime.task_requests)
                         if item["body"].get("operation_id") == save_operation_id
                         and item["body"].get("target_kind") == "telegram_dispatch"
                         and not item["body"].get("notification_id"))
        saved = asyncio.run(_post_managed_app(managed_app, "/internal/dispatch", save_task),
                            loop_factory=_selector_loop)
        assert saved.status_code == 200, saved.text
        core_operation = runtime.db.collection("dialog_operations").document(
            save_operation_id,
        ).get().to_dict() or {}
        if core_operation.get("doc_id") == document_id:
            break
        runtime.clock.advance()
    else:
        pytest.fail("receipt Save did not create its single document")
    document_text = inserted["text"]
    assert document_text and expected_text in document_text
    index_task = next(item for item in runtime.task_requests
                      if item["url"].endswith(f"/sync/doc/{document_id}"))
    monkeypatch.setattr("services.vector_sync.app.main.get_file_parent_folder_id",
                        lambda _doc_id: ("folder-client", False, "Cleanup retry transcript"))
    monkeypatch.setattr("services.vector_sync.app.main.read_google_doc",
                        lambda _doc_id: document_text)
    monkeypatch.setattr("core.integrations.google_docs.reader.read_google_doc",
                        lambda _doc_id, **_kwargs: document_text)
    monkeypatch.setattr("core.indexing.processor.read_google_doc",
                        lambda _doc_id: document_text)
    from services.vector_sync.app.main import app as vector_app

    async def sync_document():
        transport = httpx.ASGITransport(app=vector_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://vector.test") as client:
            return await client.post(f"/sync/doc/{document_id}", json=index_task["body"])

    indexed = asyncio.run(sync_document(), loop_factory=_selector_loop)
    assert indexed.status_code == 200 and indexed.json()["status"] == "ok", indexed.text
    core_operation = runtime.db.collection("dialog_operations").document(
        save_operation_id,
    ).get().to_dict()
    generation = core_operation["desired_content_hash"]
    index_receipt = runtime.db.collection("index_completions").document(document_id).collection(
        "generations").document(generation).get().to_dict()
    assert index_receipt["status"] == "completed"
    wake_task = next(item["body"] for item in runtime.task_requests
                     if item["body"].get("target_kind") == "telegram_dispatch"
                     and item["body"].get("operation_id") == save_operation_id
                     and item["body"].get("outbox_id") != save_task["outbox_id"]
                     and not item["body"].get("notification_id"))
    wake = task_payload(get_outbox_record(runtime.db, wake_task["outbox_id"]))
    completed = None
    for _ in range(12):
        completed = asyncio.run(_post_managed_app(managed_app, "/internal/dispatch", wake),
                                loop_factory=_selector_loop)
        assert completed.status_code == 200, completed.text
        draft = repository.get_draft(context_id, draft_id)
        if draft["state"] == "cleaned":
            break
        status_task = next((item["body"] for item in reversed(runtime.task_requests)
                            if item["body"].get("target_kind") == "telegram_status_check"), None)
        if status_task is not None:
            runtime.app.state.telegram_status_check_worker.clock = runtime.clock
            runtime.clock.value += timedelta(seconds=60)
            status = asyncio.run(_post_managed_app(
                managed_app, "/internal/status-check", status_task,
            ), loop_factory=_selector_loop)
            assert status.status_code == 200, status.text
        from services.connectors.telegram.queue import _current_head_wakeup
        current_wake = _current_head_wakeup(runtime.db, context_id, pending_only=False)
        assert current_wake is not None
        wake = task_payload(current_wake)
    final_draft = repository.get_draft(context_id, draft_id)
    assert final_draft["state"] == "cleaned", {
        "state": final_draft["state"],
        "operation": {key: (runtime.db.collection("dialog_operations").document(
            save_operation_id,
        ).get().to_dict() or {}).get(key) for key in (
            "state", "doc_id", "desired_content_hash", "last_error", "index_status",
        )},
        "tasks": [(item["body"].get("target_kind"), item["body"].get("outbox_id"))
                  for item in runtime.task_requests[-8:]],
    }
    draft = repository.get_draft(context_id, draft_id)
    assert draft["state"] == "cleaned"
    messages = (runtime.db.collection("telegram_sessions").document(context_id)
                .collection("drafts").document(draft_id).collection("messages"))
    assert all(not messages.document(str(source_id)).get().exists
               for source_id in draft["ordered_message_ids"])
    return repository


@pytest.mark.offline
def test_exhausted_audio_cleanup_still_allows_real_save_index_and_exact_parts_cleanup(
    firestore_fake, sdk_fakes, monkeypatch,
):
    """A fully previewed transcript saves after owned cleanup exhausts its budget."""
    from core.integrations.firestore.input_parts import (
        publish_source_input_manifest, stage_source_input_parts,
    )
    from google.cloud import firestore
    from services.connectors.telegram.client import TelegramClient
    from tests.services.connectors.telegram.test_save_runtime import (
        _selector_loop,
    )

    message_id = 7941
    runtime, repository, context_id, draft_id, source, source_task = _managed_audio_preview_session(
        firestore_fake, sdk_fakes, monkeypatch, message_id=message_id,
        update_id=27941, file_id="audio-exhausted-cleanup",
    )

    transcript = "\u0416" * (256 * 1024 + 1)
    assert len(transcript.encode("utf-8")) > 512 * 1024
    _queue_transcript(sdk_fakes, transcript)
    deletion_calls = []

    async def fail_owned_cleanup(_client, download):
        deletion_calls.append(download)
        raise RuntimeError("synthetic persistent cleanup failure")

    monkeypatch.setattr(TelegramClient, "cleanup_download", fail_owned_cleanup)
    preview_result = asyncio.run(runtime.dispatch(source_task), loop_factory=_selector_loop)
    assert preview_result.status_code == 200, preview_result.text
    assert len(deletion_calls) == 3
    assert len({id(resource) for resource in deletion_calls}) == 1
    source = next(row for row in repository.list_messages(context_id, draft_id)
                  if row["message_id"] == message_id)
    assert source["transcription_state"] == "completed"
    assert source.get("transcription_ref")
    from tests.services.connectors.telegram.test_save_workflow import _snapshot_transcript_parts
    target_parts_snapshot = _snapshot_transcript_parts(
        runtime.db, context_id=context_id, draft_id=draft_id, source_id=message_id,
    )
    assert target_parts_snapshot["part_ids"]
    assert len([payload for method, payload in runtime.sent
                if method == "sendMessage"
                and payload.get("reply_parameters", {}).get("message_id") == message_id]) > 1

    sibling_draft_id, sibling_source_id = "draft-independent-positive-control", 8991
    sibling_ref = runtime.db.collection("telegram_sessions").document(context_id).collection(
        "drafts").document(sibling_draft_id)
    sibling_ref.set({"draft_id": sibling_draft_id, "state": "collecting",
                     "cleanup_state": "pending"})
    sibling_source = sibling_ref.collection("messages").document(str(sibling_source_id))
    sibling = stage_source_input_parts(
        runtime.db, context_id=context_id, draft_id=sibling_draft_id,
        source_id=sibling_source_id, input_epoch=1,
        payload=b"independent transcript" * 500,
    )

    @firestore.transactional
    def publish_sibling(transaction):
        publish_source_input_manifest(runtime.db, transaction, sibling)
        transaction.set(sibling_source, {
            "message_id": sibling_source_id, "input_epoch": 1,
            "transcription_state": "completed", "transcription_ref": sibling.input_ref,
            "transcription_digest": sibling.manifest["sha256"],
            "transcription_byte_length": sibling.manifest["byte_length"],
        })

    publish_sibling(runtime.db.transaction())
    sibling_parts = sibling_source.collection("transcript_parts")
    sibling_manifest_id = sibling.input_ref.rsplit("/", 1)[1]
    sibling_part_ids = [row.id for row in sibling_parts.stream()
                        if row.id != sibling_manifest_id]
    assert sibling_part_ids

    audio_requests_before_replay = list(runtime.audio_requests)
    live_replay = asyncio.run(runtime.dispatch(source_task), loop_factory=_selector_loop)
    assert live_replay.status_code == 200, live_replay.text
    assert len(deletion_calls) == 3
    assert runtime.audio_requests == audio_requests_before_replay
    pre_save_restarted_app = _restart_managed_telegram_app(runtime)
    restarted_replay = asyncio.run(_post_managed_app(
        pre_save_restarted_app, "/internal/dispatch", source_task,
    ), loop_factory=_selector_loop)
    assert restarted_replay.status_code == 200, restarted_replay.text
    assert len(deletion_calls) == 3
    assert runtime.audio_requests == audio_requests_before_replay

    context = repository.get_context(context_id)
    receipt_id = context["latest_receipt_notification_id"]
    receipt = repository.get_notification(receipt_id)
    assert receipt and receipt.get("receipt_control_token")
    # Seed a same-draft off-manifest source at the real adapter boundary, after
    # page selection but before the first certified source page is deleted.
    off_manifest_id = message_id + 1
    off_manifest_source = (runtime.db.collection("telegram_sessions").document(context_id)
                           .collection("drafts").document(draft_id)
                           .collection("messages").document(str(off_manifest_id)))
    off_manifest_state = {}
    from services.connectors.telegram.runtime.save_repository import FirestoreTelegramSaveRepository
    original_page_cleanup = FirestoreTelegramSaveRepository.cleanup_certified_source_page

    async def seed_before_certified_page(adapter, page_context, certificate, page):
        if not off_manifest_state:
            off_manifest = stage_source_input_parts(
                runtime.db, context_id=page_context, draft_id=draft_id,
                source_id=off_manifest_id, input_epoch=1,
                payload=b"same draft but outside the frozen Save composition" * 500,
            )

            @firestore.transactional
            def publish_off_manifest(transaction):
                publish_source_input_manifest(runtime.db, transaction, off_manifest)
                transaction.set(off_manifest_source, {
                    "message_id": off_manifest_id, "input_epoch": 1,
                    "transcription_state": "completed",
                    "transcription_ref": off_manifest.input_ref,
                    "transcription_digest": off_manifest.manifest["sha256"],
                    "transcription_byte_length": off_manifest.manifest["byte_length"],
                })

            publish_off_manifest(runtime.db.transaction())
            off_manifest_state["manifest_id"] = off_manifest.input_ref.rsplit("/", 1)[1]
            parts = off_manifest_source.collection("transcript_parts")
            off_manifest_state["part_ids"] = {
                row.id for row in parts.stream()
                if row.id != off_manifest_state["manifest_id"]
            }
        return await original_page_cleanup(adapter, page_context, certificate, page)

    monkeypatch.setattr(
        FirestoreTelegramSaveRepository, "cleanup_certified_source_page",
        seed_before_certified_page,
    )

    _click_receipt_save_and_index(
        runtime, sdk_fakes, monkeypatch, receipt=receipt,
        context_id=context_id, draft_id=draft_id, message_id=message_id,
        expected_text=transcript[:8], document_id="doc-exhausted-audio-cleanup",
    )

    assert deletion_calls and len(deletion_calls) == 3
    assert repository.get_draft(context_id, draft_id)["state"] == "cleaned"
    audio_requests = list(runtime.audio_requests)
    restarted_app = _restart_managed_telegram_app(runtime)
    replay = asyncio.run(_post_managed_app(restarted_app, "/internal/dispatch", source_task),
                         loop_factory=_selector_loop)
    assert replay.status_code == 200, replay.text
    assert len(deletion_calls) == 3 and runtime.audio_requests == audio_requests

    from tests.services.connectors.telegram.test_save_workflow import (
        _assert_certificate_scoped_transcript_cleanup,
    )
    _assert_certificate_scoped_transcript_cleanup(
        runtime.db, target_parts_snapshot, sibling_source_ref=sibling_source,
        sibling_manifest_id=sibling_manifest_id, sibling_part_ids=set(sibling_part_ids),
    )
    off_manifest_collection = off_manifest_source.collection("transcript_parts")
    off_manifest_manifest_id = off_manifest_state["manifest_id"]
    assert off_manifest_source.get().exists
    assert off_manifest_collection.document(off_manifest_manifest_id).get().exists
    assert {row.id for row in off_manifest_collection.stream()} == {
        off_manifest_manifest_id, *off_manifest_state["part_ids"],
    }

"""Offline contracts for Telegram's opt-in, pre-Save audio preview path."""

from __future__ import annotations

import asyncio
import json
import threading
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
        self.source_tasks_by_message: dict[int, dict[str, Any]] = {}
        self.dispatch_observer = None
        self.apps = []
        self.worker_adapters = []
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

        self.repository = TelegramRepository(self.db)
        self.intake = TelegramIntake(
            repository=self.repository,
            publisher=_DurableOutboxPublisher(self.db),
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

            async def handle_task(self, task):
                if system.dispatch_observer is not None:
                    system.dispatch_observer(task)
                if self.worker is None:
                    from core.integrations.gemini.client import make_client
                    from services.connectors.telegram.audio_preview import TelegramAudioPreviewRuntime

                    self.worker = TelegramAudioPreviewRuntime(
                        repository=system.repository,
                        telegram_client=TelegramClient(BOT_TOKEN),
                        gemini_client_factory=make_client,
                        clock=system.clock,
                    )
                outcome = self.worker.handle_task(task)
                return await outcome if hasattr(outcome, "__await__") else outcome

        adapter = RealPreviewWorkerAdapter()
        self.worker_adapters.append(adapter)
        app = create_app(
            intake=self.intake,
            webhook_secret=WEBHOOK_SECRET,
            queue_worker=adapter,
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
        before = len(self.tasks)
        response = asyncio.run(self.post(app, "/telegram/webhook", update, webhook=True))
        message = update.get("message", {})
        source_id = message.get("message_id")
        if isinstance(source_id, int):
            work = [row["body"] for row in self.tasks[before:]
                    if row.get("body", {}).get("target_kind") == "telegram_dispatch"
                    and not row.get("body", {}).get("notification_id")]
            if work:
                assert len(work) == 1, "one accepted audio source should emit one source-work task"
                self.source_tasks_by_message[source_id] = work[0]
        return response

    def _record_payload(self, outbox_id: str) -> dict[str, Any]:
        record = self._get_outbox_record(self.db, outbox_id)
        assert record is not None, f"durable outbox row {outbox_id!r} must exist"
        return self._task_payload(record)

    def dispatch_source(self, message_id: int, app=None) -> httpx.Response:
        task = self.source_tasks_by_message.get(message_id)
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
        response = asyncio.run(self.post(target_app, "/internal/deliver", task))
        if response.status_code == 200:
            self.processed_delivery_outbox_ids.add(outbox_id)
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

    # The notification uses the actual URL and canonical outbox ID emitted by intake.
    receipt_rows = [row for row in system.tasks
                    if row.get("body", {}).get("notification_id")]
    assert receipt_rows
    notification_row = receipt_rows[0]
    assert notification_row["url"] == DELIVERY_URL
    ack = system.deliver(notification_row["body"]["outbox_id"], app)
    assert ack.status_code == 200, ack.text

    assert 91 in system.source_tasks_by_message, (
        "the opted-in real intake path must emit durable preview source work"
    )
    _assert_no_pre_save_analysis(system, expected_audio_calls=0)


@pytest.mark.offline
def test_same_group_out_of_order_webhooks_wait_for_canonical_audio_reply_order(
    firestore_fake, sdk_fakes, monkeypatch,
):
    """D/C/A/B intake with B held behind D replies in A/B/C/D source order."""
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
    assert set(system.source_tasks_by_message) == {202, 204}
    group_ids = {
        system.repository.get_notification(row["body"]["notification_id"])["receipt_group_id"]
        for row in system.tasks if row.get("body", {}).get("notification_id")
        and system.repository.get_notification(row["body"]["notification_id"])
        and system.repository.get_notification(row["body"]["notification_id"]).get("draft_id") == draft_id
    }
    assert len(group_ids) == 1
    system.drain_deliveries()
    assert set(system.source_tasks_by_message) == {202, 204}

    _queue_transcript(sdk_fakes, "D transcript")
    system.dispatch_source(204, app)
    assert _assert_transcript(system.repository, context_id, draft_id, 204) == "D transcript"
    assert not system.replies_to(204), "D must wait while the earlier B source is unresolved"
    card = system.latest_card(context_id)
    assert card is not None and not card.get("receipt_control_token")

    _queue_transcript(sdk_fakes, "B transcript")
    system.dispatch_source(202, app)
    system.drain_deliveries()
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
    _assert_no_pre_save_analysis(system, expected_audio_calls=2)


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
    _queue_transcript(sdk_fakes, "C transcript")
    system.dispatch_source(303, app)
    system.drain_deliveries()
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

    system.drain_deliveries()
    waiting_card = system.latest_card(context_id)
    assert waiting_card is not None and not waiting_card.get("receipt_control_token")
    _queue_transcript(sdk_fakes, "B transcript")
    system.dispatch_source(302, app)
    system.drain_deliveries()
    assert _accepted_draft(system, [302, 303]) == (context_id, draft_id)
    assert system.replies_to(303) == old_c_reply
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
    assert set(system.source_tasks_by_message) == {401, 402, 403}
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
    third_payload = system._record_payload(system.source_tasks_by_message[403]["outbox_id"])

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
    assert 501 in system.source_tasks_by_message, (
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

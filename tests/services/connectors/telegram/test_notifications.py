import asyncio
import importlib
import json
import os
import socket
import threading
import time
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import httpx
import pytest

from services.connectors.telegram.notifications import (
    _VerifiedTelegramLifecycle, TelegramNotificationPublisher, build_lifecycle_body,
)
from services.connectors.telegram.errors import format_terminal_error
from services.connectors.telegram.client import TelegramAPIError, TelegramClient
from services.connectors.telegram.repository import TelegramRepository


NOW = datetime(2026, 10, 22, tzinfo=timezone.utc)


def _accepted(repo, update=1):
    return repo.accept_forward(
        update, chat_id=-10042, thread_id=5,
        message={"message_id": 10 + update, "text": "source"}, now=NOW,
    )


class _Clock:
    def __init__(self):
        self.now = NOW

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += timedelta(seconds=seconds)


class _Telegram:
    def __init__(self, *, failures=0, failure_category=None, retry_after=None):
        self.failures = failures
        self.failure_category = failure_category
        self.retry_after = retry_after
        self.sent = []
        self.edited = []

    async def send_message(self, chat_id, text, *, message_thread_id=None, reply_markup=None,
                           presentation=None):
        entry = (chat_id, text, message_thread_id)
        self.sent.append(entry if reply_markup is None else (*entry, reply_markup))
        if self.failures:
            self.failures -= 1
            if self.failure_category is not None:
                raise TelegramAPIError(self.failure_category, retry_after=self.retry_after)
            raise TimeoutError("synthetic unknown outcome")
        return {"message_id": 901}

    async def edit_message_text(self, chat_id, message_id, text, *, reply_markup=None,
                                presentation=None):
        entry = (chat_id, message_id, text)
        self.edited.append(entry if reply_markup is None else (*entry, reply_markup))
        return {"message_id": message_id}


def _run(awaitable):
    if os.name != "nt":
        return asyncio.run(awaitable)

    old_pair = socket.socketpair
    pairs = []

    def datagram_pair(*_args, **_kwargs):
        reader = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        writer = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        reader.bind(("127.0.0.1", 0))
        writer.bind(("127.0.0.1", 0))
        writer.connect(reader.getsockname())
        reader.connect(writer.getsockname())
        pairs.append((reader, writer))
        return reader, writer

    socket.socketpair = datagram_pair
    try:
        return asyncio.run(awaitable, loop_factory=asyncio.SelectorEventLoop)
    finally:
        socket.socketpair = old_pair
        for reader, writer in pairs:
            reader.close()
            writer.close()


def _preview_system(firestore_fake, sdk_fakes, monkeypatch, *, script=None):
    """Build T011's opt-in app and route Telegram requests through a local script."""
    import json

    import httpx
    from services.connectors.telegram.client import TelegramClient
    from tests.services.connectors.telegram.test_audio_preview import _PreviewSystem

    system = _PreviewSystem(
        firestore_fake=firestore_fake, sdk_fakes=sdk_fakes, monkeypatch=monkeypatch,
    )
    outcomes = list(script or [])

    def install(client):
        real_http = client._http

        async def handle(request):
            method = request.url.path.rsplit("/", 1)[-1]
            payload = json.loads(request.content) if request.content else {}
            if method == "sendMessage" and payload.get("reply_parameters"):
                system.sent.append((method, payload))
                outcome = outcomes.pop(0) if outcomes else "ok"
                if outcome == "missing_reply":
                    return httpx.Response(400, json={
                        "ok": False, "error_code": 400,
                        "description": "Bad Request: replied message not found",
                    })
                if outcome == "unknown":
                    raise httpx.ReadTimeout("scripted unknown send outcome", request=request)
                return httpx.Response(200, json={"ok": True, "result": {
                    "message_id": 8000 + len(system.sent),
                }})
            return await real_http._transport.handle_async_request(request)

        client._http = httpx.AsyncClient(transport=httpx.MockTransport(handle))

    # The notification publisher is created by _PreviewSystem.__init__ before
    # this test can install the transport factory, so bind it explicitly too.
    install(system.notification_publisher.client)
    base_init = TelegramClient.__init__

    def scripted_init(client, token, *, http_client=None, timeout=30.0):
        base_init(client, token, http_client=http_client, timeout=timeout)
        install(client)

    monkeypatch.setattr(TelegramClient, "__init__", scripted_init)
    system.add_worker_app()
    return system, outcomes


def _drive_preview_deliveries(system, app=None, *, on_pending=None):
    """Run real delivery outboxes, retrying only a persisted pending ledger row."""
    cursor = 0
    while cursor < len(system.tasks):
        queued = system.tasks[cursor]
        cursor += 1
        payload = queued.get("body", {})
        outbox_id = payload.get("outbox_id")
        if (not isinstance(outbox_id, str)
                or outbox_id in system.processed_delivery_outbox_ids):
            continue
        record = system._get_outbox_record(system.db, outbox_id)
        if record is None or record.notification_id is None:
            continue
        system.clock.advance_to(record.schedule_at)
        response = system.deliver(outbox_id, app)
        attempts = 0
        while response.status_code == 503:
            notification = system.repository.get_notification(record.notification_id)
            retry_at = notification.get("retry_not_before") if notification else None
            assert isinstance(retry_at, datetime), (
                "a pending preview delivery must persist its next retry deadline"
            )
            assert notification.get("state") in {"retry", "sending"}
            assert attempts < 3, "the persisted preview delivery retry budget must be bounded"
            attempts += 1
            if on_pending is not None:
                on_pending(notification)
            system.clock.advance_to(retry_at)
            response = system.deliver(outbox_id, app)
        assert response.status_code == 200, response.text


def _drive_preview_dispatches(system, app, task_start):
    """Execute only newly emitted server-owned dispatch outboxes through the app."""
    for queued in system.tasks[task_start:]:
        payload = queued.get("body", {})
        outbox_id = payload.get("outbox_id")
        if (payload.get("target_kind") != "telegram_dispatch"
                or payload.get("notification_id") is not None
                or not isinstance(outbox_id, str)):
            continue
        response = asyncio.run(system.post(
            app, "/internal/dispatch", system._record_payload(outbox_id),
        ))
        assert response.status_code == 200, response.text


def test_lifecycle_body_accepts_only_server_result_and_omits_unrequested_link():
    common = dict(dialog_number=12, operation_id="op-1", service="save", stage="verification",
                  reason="completion_unverified")
    without_proof = build_lifecycle_body(lifecycle=_VerifiedTelegramLifecycle(**common))
    assert "saved and indexed" not in without_proof
    assert "Processing or indexing is still in progress" not in without_proof
    assert "operation_id=op-1" in without_proof
    assert "Notes/2026" not in without_proof
    hidden_link = build_lifecycle_body(lifecycle=_VerifiedTelegramLifecycle(
        **{**common, "reason": "completed"}, folder_path="Notes/2026", completion_confirmed=True,
    ))
    assert "Notes/2026" in hidden_link and "Saved and indexed" in hidden_link
    no_path = build_lifecycle_body(lifecycle=_VerifiedTelegramLifecycle(
        **{**common, "reason": "completed"}, folder_path=None, completion_confirmed=True,
    ))
    assert "Saved and indexed" in no_path
    assert "Folder:" not in no_path
    assert "http" not in no_path
    linked = build_lifecycle_body(lifecycle=_VerifiedTelegramLifecycle(
        **{**common, "reason": "completed"}, completion_confirmed=True,
        document_id="safe_doc-123", document_link_required=True,
    ))
    assert "https://docs.google.com/document/d/safe_doc-123/edit" in linked
    with pytest.raises(ValueError, match="verified document ID"):
        build_lifecycle_body(lifecycle=_VerifiedTelegramLifecycle(
            **{**common, "reason": "completed"}, completion_confirmed=True,
            document_id="https://untrusted.invalid/doc", document_link_required=True,
        ))
    with pytest.raises(TypeError):
        build_lifecycle_body(lifecycle={**common, "current_generation_proof": {"current": True}})


def test_verified_classification_outcome_is_bounded_and_user_visible():
    common = dict(dialog_number=4, operation_id="op-4", service="save", stage="complete",
                  reason="completed", folder_path="Clients/Alpha", completion_confirmed=True)
    ambiguous = build_lifecycle_body(lifecycle=_VerifiedTelegramLifecycle(
        **common, classification_outcome="ambiguous",
    ))
    unassigned = build_lifecycle_body(lifecycle=_VerifiedTelegramLifecycle(
        **{**common, "folder_path": "_unassigned"}, classification_outcome="unassigned",
    ))
    old_certificate = build_lifecycle_body(lifecycle=_VerifiedTelegramLifecycle(**common))
    invalid = build_lifecycle_body(lifecycle=_VerifiedTelegramLifecycle(
        **common, classification_outcome="raw user content",
    ))

    assert "The closest match was selected." in ambiguous
    assert "The folder could not be determined confidently; saved to _unassigned." in unassigned
    assert "The closest match was selected." not in old_certificate
    assert "raw user content" not in invalid


def test_terminal_error_has_safe_fields_exhaustion_advice_and_confirmed_only_billing_wording():
    common = dict(
        dialog_number=7, operation_id="op-error", service="google_drive",
        stage="telegram.audio.42", code="provider_error", occurred_at=NOW,
        sanitized_message="Stage execution failed (RuntimeError)", failures=3,
    )
    generic = format_terminal_error(**common, category="rate_limited")
    assert generic.startswith("Dialog #7: Error in google_drive/telegram.audio.42")
    assert "code=provider_error, category=rate_limited" in generic
    assert "2026-10-22T00:00:00+00:00" in generic
    assert "operation_id=op-error" in generic
    assert "temporarily limiting requests" in generic
    assert "billing" not in generic.casefold() and "funds" not in generic.casefold()
    assert "Automatic retries have stopped" in generic
    assert "administrator" in generic and "logs" in generic
    assert "RuntimeError" not in generic

    billing = format_terminal_error(**{**common, "failures": 1}, category="billing")
    gemini_billing = format_terminal_error(
        **{**common, "service": "gemini", "failures": 1}, category="billing",
    )
    quota = format_terminal_error(**{**common, "failures": 1}, category="quota")
    assert "confirmed a billing issue" in billing
    assert "confirmed a quota limit" in quota
    assert "Check provider billing" in billing
    assert "Check provider billing" not in quota
    assert "Prepay credits" not in billing
    assert "Prepay credits" in gemini_billing
    assert "https://aistudio.google.com/billing" in gemini_billing


def test_terminal_error_drops_untrusted_error_text_and_malformed_identifiers():
    message = format_terminal_error(
        dialog_number=None, operation_id="op-1?token=secret", service="https://evil.test",
        stage="save", code="bad code", category="provider_error",
        sanitized_message="raw provider body https://secret.test/token?key=secret",
        occurred_at="not a timestamp", failures=1,
    )
    assert "Dialog #" not in message
    assert "https://" not in message and "secret" not in message
    assert "service=unknown" not in message
    assert "Error in unknown/save" in message
    assert "code=operation_failed" in message
    assert "operation_id=unavailable" in message
    assert "Occurred: unavailable" in message


@pytest.mark.parametrize(
    "outcome,folder_path,proof_ok,expected_confirmed,expected_outcome",
    [
        ("ambiguous", ("Clients", "Alpha"), True, True, "ambiguous"),
        ("unassigned", ("_unassigned",), True, True, "unassigned"),
        ("unassigned", ("Clients", "Alpha"), True, True, None),
        (None, ("Clients", "Alpha"), True, True, None),
        ("ambiguous", ("Clients", "Alpha"), False, False, None),
    ],
)
def test_terminal_helper_extracts_only_verified_path_consistent_outcome(
    monkeypatch, outcome, folder_path, proof_ok, expected_confirmed, expected_outcome,
):
    terminal = importlib.import_module(
        "services.connectors.telegram.app.terminal_notifications"
    )
    operation = SimpleNamespace(
        state=SimpleNamespace(value="completed"), selected_folder_path=folder_path,
    )
    draft = {"completion_certificate": {"classification_outcome": outcome}}
    monkeypatch.setattr(
        terminal, "_load_completion_certificate",
        lambda client, operation, operation_id, draft: {"verified": True},
    )
    monkeypatch.setattr(
        terminal, "_completion_receipt_matches_index",
        lambda client, certificate: proof_ok,
    )

    confirmed, selected_path, extracted_outcome = terminal._verified_completion_details(
        object(), operation, "operation-1", draft,
    )

    assert confirmed is expected_confirmed
    if expected_confirmed:
        assert selected_path == "/".join(folder_path)
    else:
        assert selected_path is None
    assert extracted_outcome == expected_outcome


def test_slow_sync_reservation_does_not_block_event_loop_heartbeat():
    started = threading.Event()

    class SlowRepository:
        def reserve_notification_attempt(self, *args, **kwargs):
            started.set()
            time.sleep(0.12)
            return {"reserved": False, "state": "busy"}

    publisher = TelegramNotificationPublisher(SlowRepository(), _Telegram())
    beats = []

    async def run():
        async def beat():
            await asyncio.sleep(0.02)
            beats.append("alive")

        delivery = asyncio.create_task(publisher.publish("notify"))
        heartbeat = asyncio.create_task(beat())
        assert await delivery == "busy"
        await heartbeat

    _run(run())
    assert started.is_set()
    assert beats == ["alive"]


@pytest.mark.parametrize(
    ("failure", "expected_category", "expected_type", "expected_state"),
    [
        (TimeoutError("token=secret timeout body=client text"),
         "unexpected_error", "TimeoutError", "retry"),
        (TelegramAPIError("transport"), "transport", "TelegramAPIError", "retry"),
        (TelegramAPIError("authorization"), "permission_denied", "TelegramAPIError", "failed"),
        (TelegramAPIError("not_found"), "not_found", "TelegramAPIError", "failed"),
        (TelegramAPIError("secret-bot-token:https://api.telegram.org/botsecret"),
         "unknown", "TelegramAPIError", "failed"),
    ],
)
def test_send_diagnostics_are_structured_and_exclude_untrusted_error_text(
    firestore_fake, caplog, failure, expected_category, expected_type, expected_state,
):
    client = firestore_fake.client_class()
    repo = TelegramRepository(client)
    accepted = _accepted(repo)
    notification_id = "safe-diagnostic-send"
    repo.create_notification(
        notification_id, context_id=accepted.context_id, kind="final",
        body="private comment source text", operation_id="safe-operation", now=NOW,
    )

    class FailingTelegram:
        async def send_message(self, chat_id, text, *, message_thread_id=None):
            raise failure

    caplog.set_level("WARNING", logger="services.connectors.telegram.notifications")
    publisher = TelegramNotificationPublisher(repo, FailingTelegram(), clock=_Clock())
    assert _run(publisher.publish(notification_id)) == expected_state

    records = [
        record for record in caplog.records
        if getattr(record, "event", None) == "telegram_notification_delivery"
    ]
    assert len(records) == 1
    record = records[0]
    assert record.getMessage() == "Telegram notification delivery diagnostic"
    assert record.phase == "send"
    assert record.category == expected_category
    assert record.action == "send" and record.known_message is False
    assert record.reserved_revision == 1
    assert record.notification_id == notification_id
    assert record.operation_id == "safe-operation"
    assert record.exception_type == expected_type
    from core.utils.logging import _CloudRunFormatter
    formatted = json.loads(_CloudRunFormatter().format(record))
    assert formatted["category"] == expected_category
    structured = {key: value for key, value in record.__dict__.items()
                  if key not in {"name", "msg", "args", "levelname", "levelno", "pathname",
                                 "filename", "module", "exc_info", "exc_text", "stack_info",
                                 "lineno", "funcName", "created", "msecs", "relativeCreated",
                                 "thread", "threadName", "processName", "process", "message",
                                 "taskName"}}
    serialized = json.dumps(structured, ensure_ascii=False, default=str)
    for forbidden in (
        "secret", "private comment source text", "-10042", "https://api.telegram.org",
    ):
        assert forbidden not in serialized


def test_missing_message_id_and_reservation_failure_have_bounded_diagnostics(
    firestore_fake, caplog,
):
    client = firestore_fake.client_class()
    repo = TelegramRepository(client)
    accepted = _accepted(repo)
    repo.create_notification(
        "missing-id-send", context_id=accepted.context_id, kind="final",
        body="private source body", operation_id="diagnostic-operation", now=NOW,
    )

    class MissingIdTelegram:
        async def send_message(self, *_args, **_kwargs):
            return {"message_id": "malformed token=secret"}

    caplog.set_level("WARNING", logger="services.connectors.telegram.notifications")
    publisher = TelegramNotificationPublisher(repo, MissingIdTelegram(), clock=_Clock())
    assert _run(publisher.publish("missing-id-send")) == "retry"
    missing = next(
        record for record in caplog.records
        if getattr(record, "category", None) == "missing_message_id"
    )
    assert missing.phase == "response_validation" and missing.known_message is False
    assert "malformed" not in missing.getMessage()
    assert "secret" not in json.dumps(missing.__dict__, default=str)

    class ReservationFailureRepository:
        def reserve_notification_attempt(self, *_args, **_kwargs):
            raise RuntimeError("bot token=secret request body=source text")

    with pytest.raises(RuntimeError):
        _run(TelegramNotificationPublisher(
            ReservationFailureRepository(), MissingIdTelegram(), clock=_Clock(),
        ).publish("reservation-error"))
    reservation = next(
        record for record in caplog.records
        if getattr(record, "phase", None) == "reservation"
    )
    assert reservation.category == "storage_error"
    assert reservation.exception_type == "RuntimeError"
    assert reservation.getMessage() == "Telegram notification delivery diagnostic"
    assert "secret" not in json.dumps(reservation.__dict__, default=str)


def test_settlement_storage_error_reports_known_message_without_leaking_provider_context(
    firestore_fake, caplog,
):
    client = firestore_fake.client_class()
    repo = TelegramRepository(client)
    accepted = _accepted(repo)
    repo.create_notification(
        "settlement-error", context_id=accepted.context_id, kind="final",
        body="private comment body", operation_id="settlement-operation", now=NOW,
    )
    telegram = _Telegram()

    def fail_settlement(*_args, **_kwargs):
        raise RuntimeError("token=secret provider=https://api.telegram.org/body")

    repo.settle_notification_attempt = fail_settlement
    caplog.set_level("WARNING", logger="services.connectors.telegram.notifications")
    publisher = TelegramNotificationPublisher(repo, telegram, clock=_Clock())
    with pytest.raises(RuntimeError):
        _run(publisher.publish("settlement-error"))

    assert len(telegram.sent) == 1
    record = next(
        record for record in caplog.records
        if getattr(record, "phase", None) == "settlement"
    )
    assert record.category == "storage_error" and record.exception_type == "RuntimeError"
    assert record.action == "send" and record.known_message is True
    assert record.operation_id == "settlement-operation"
    assert record.message_id == 901
    serialized = json.dumps(record.__dict__, ensure_ascii=False, default=str)
    for forbidden in ("secret", "private comment body", "https://api.telegram.org", "-10042"):
        assert forbidden not in serialized


def test_ack_is_immutable_and_progress_send_then_edit_adds_no_conversation_turn(firestore_fake):
    client = firestore_fake.client_class()
    repo = TelegramRepository(client)
    accepted = _accepted(repo)
    row = repo.get_notification(accepted.notification_id)
    assert row["kind"] == "draft_ack"
    assert row["chat_id"] == -10042 and row["thread_id"] == 5
    assert row["message_id"] is None and row["send_attempts_started"] == 0
    assert row["body"].startswith("Dialog #1: Thinking")

    clock, telegram = _Clock(), _Telegram()
    publisher = TelegramNotificationPublisher(repo, telegram, clock=clock)
    assert _run(publisher.publish(accepted.notification_id)) == "delivered"
    row = repo.get_notification(accepted.notification_id)
    assert row["message_id"] == 901 and row["send_attempts_started"] == 1
    assert telegram.sent == [(-10042, row["body"], 5, {"inline_keyboard": []})]
    revised_ack = repo.revise_notification(
        accepted.notification_id, body="updated receipt card", now=clock(),
        reply_markup={"inline_keyboard": []},
    )
    assert revised_ack["revision"] == 2

    progress_id = "progress-edit"
    repo.create_notification(progress_id, context_id=accepted.context_id, kind="progress",
                             body="working", dialog_number=1, now=clock())
    assert _run(publisher.publish(progress_id)) == "delivered"
    repo.revise_notification(progress_id, body="updated progress", now=clock())
    assert _run(publisher.publish(progress_id)) == "delivered"
    assert telegram.sent == [
        (-10042, row["body"], 5, {"inline_keyboard": []}),
        (-10042, "working", 5),
    ]
    assert telegram.edited == [(-10042, 901, "updated progress")]
    assert len(repo.list_messages(accepted.context_id, accepted.draft_id)) == 1


def test_publisher_uses_persisted_presentation_and_keeps_legacy_rows_plain(firestore_fake):
    client = firestore_fake.client_class()
    repo = TelegramRepository(client)
    accepted = _accepted(repo)
    requests = []

    def handler(request):
        requests.append((request.url.path.rsplit("/", 1)[-1], request.content))
        return httpx.Response(200, json={"ok": True, "result": {"message_id": 901}})

    async_http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    telegram = TelegramClient("123456:synthetic-token", http_client=async_http)
    clock = _Clock()
    publisher = TelegramNotificationPublisher(repo, telegram, clock=clock)
    tree = "* **Root & Co**\n  * **Nested_Folder**\n* **Another**"
    repo.create_notification(
        "rich-answer", context_id=accepted.context_id, kind="final", body=tree,
        presentation="rich_markdown", now=clock(),
    )
    repo.create_notification(
        "legacy-answer", context_id=accepted.context_id, kind="final", body="* literal *",
        now=clock(),
    )
    repo.create_notification(
        "rich-keyboard", context_id=accepted.context_id, kind="progress",
        body="**Ready**", presentation="rich_markdown", now=clock(),
    )
    keyboard = {"inline_keyboard": [[{"text": "Save", "callback_data": "save:token"}]]}
    client.collection("notification_outbox").document("rich-keyboard").update({
        "reply_markup": keyboard,
    })

    async def publish_both():
        try:
            assert await publisher.publish("rich-answer") == "delivered"
            assert await publisher.publish("legacy-answer") == "delivered"
            assert await publisher.publish("rich-keyboard") == "delivered"
        finally:
            await async_http.aclose()

    _run(publish_both())
    assert [method for method, _body in requests] == [
        "sendRichMessage", "sendMessage", "sendMessage",
    ]
    assert json.loads(requests[0][1]) == {
        "chat_id": -10042, "rich_message": {"markdown": tree}, "message_thread_id": 5,
    }
    assert json.loads(requests[1][1]) == {
        "chat_id": -10042, "text": "* literal *", "message_thread_id": 5,
    }
    assert json.loads(requests[2][1]) == {
        "chat_id": -10042, "text": "**Ready**", "message_thread_id": 5,
        "reply_markup": keyboard,
    }
    assert repo.get_notification("rich-answer")["presentation"] == "rich_markdown"
    assert "presentation" not in repo.get_notification("legacy-answer")
    assert repo.get_notification("rich-keyboard")["presentation"] is None


def test_plain_rich_plain_revisions_keep_wire_format_and_stale_edit_does_not_clobber(
    firestore_fake,
):
    repo = TelegramRepository(firestore_fake.client_class())
    accepted = _accepted(repo)
    clock = _Clock()
    requests = []
    pending_plain_revision = {"done": False}
    notification_id = "format-revisions"
    body = "Literal <tag> & _unassigned *status*"

    def handler(request):
        method = request.url.path.rsplit("/", 1)[-1]
        payload = json.loads(request.content)
        requests.append((method, payload))
        if method == "editMessageText" and not pending_plain_revision["done"]:
            pending_plain_revision["done"] = True
            repo.revise_notification(notification_id, body=body, now=clock())
        return httpx.Response(200, json={
            "ok": True, "result": {"message_id": payload.get("message_id", 944)},
        })

    repo.create_notification(
        notification_id, context_id=accepted.context_id, kind="progress",
        body="Initial plain", now=clock(),
    )
    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    publisher = TelegramNotificationPublisher(
        repo, TelegramClient("123456:synthetic-token", http_client=http), clock=clock,
    )

    async def exercise():
        try:
            assert await publisher.publish(notification_id) == "delivered"
            repo.revise_notification(
                notification_id, body="**Formatted answer**", presentation="rich_markdown",
                now=clock(),
            )
            assert await publisher.publish(notification_id) == "pending"
            row = repo.get_notification(notification_id)
            assert row["body"] == body and row["presentation"] is None
            assert row["message_id"] == 944 and row["revision"] == 3
            assert await publisher.publish(notification_id) == "delivered"
        finally:
            await http.aclose()

    _run(exercise())
    assert [method for method, _payload in requests] == [
        "sendMessage", "editMessageText", "editMessageText",
    ]
    assert requests[0][1]["text"] == "Initial plain"
    assert requests[1][1]["rich_message"] == {"markdown": "**Formatted answer**"}
    assert "text" not in requests[1][1] and "parse_mode" not in requests[1][1]
    assert requests[2][1]["text"] == body
    assert "rich_message" not in requests[2][1]
    final = repo.get_notification(notification_id)
    assert final["body"] == body and final["presentation"] is None
    assert final["message_id"] == 944
    assert final["edit_attempts_started"] == 2


def test_rich_unknown_send_replays_only_rich_with_bounded_lifetime_budget(firestore_fake):
    repo = TelegramRepository(firestore_fake.client_class())
    accepted = _accepted(repo)
    clock = _Clock()
    requests = []

    def handler(request):
        method = request.url.path.rsplit("/", 1)[-1]
        requests.append((method, json.loads(request.content)))
        raise httpx.ReadTimeout("synthetic accepted Rich send with lost acknowledgement")

    repo.create_notification(
        "rich-unknown-send", context_id=accepted.context_id, kind="final",
        body="**Complete rich answer**", presentation="rich_markdown", now=clock(),
    )
    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    async def exercise():
        try:
            for attempt, expected, delay in (
                (1, "retry", 0), (2, "retry", 1), (3, "delivery_unknown", 2),
            ):
                if delay:
                    clock.advance(delay)
                restarted_publisher = TelegramNotificationPublisher(
                    repo, TelegramClient("123456:synthetic-token", http_client=http), clock=clock,
                )
                assert await restarted_publisher.publish("rich-unknown-send") == expected
                assert len(requests) == attempt
            exhausted_publisher = TelegramNotificationPublisher(
                repo, TelegramClient("123456:synthetic-token", http_client=http), clock=clock,
            )
            assert await exhausted_publisher.publish("rich-unknown-send") == "delivery_unknown"
        finally:
            await http.aclose()

    _run(exercise())
    assert [method for method, _payload in requests] == ["sendRichMessage"] * 3
    assert all(payload["rich_message"] == {"markdown": "**Complete rich answer**"}
               and "text" not in payload and "parse_mode" not in payload
               for _method, payload in requests)
    row = repo.get_notification("rich-unknown-send")
    assert row["presentation"] == "rich_markdown"
    assert row["state"] == "delivery_unknown" and row["message_id"] is None
    assert row["send_attempts_started"] == 3


def test_receipt_notification_closes_quiet_group_and_edits_ready_save_card(firestore_fake):
    client = firestore_fake.client_class()
    repo = TelegramRepository(client)
    clock, telegram = _Clock(), _Telegram()
    first = repo.accept_forward(
        100, chat_id=-10042, thread_id=5, user_id=7,
        message={"message_id": 110, "text": "one"}, now=clock(),
    )
    publisher = TelegramNotificationPublisher(repo, telegram, clock=clock)
    assert _run(publisher.publish(first.notification_id)) == "delivered"

    clock.advance(0.5)
    second = repo.accept_forward(
        101, chat_id=-10042, thread_id=5, user_id=7,
        message={"message_id": 111, "text": "two"}, now=clock(),
    )
    assert second.notification_id == first.notification_id
    clock.advance(1.0)
    assert _run(publisher.publish(first.notification_id)) == "delivered"

    row = repo.get_notification(first.notification_id)
    assert "2 messages received" in row["body"]
    assert row["reply_markup"]["inline_keyboard"][0][0]["text"] == "Save"
    assert telegram.edited[-1][0:3] == (-10042, 901, row["body"])
    markup = telegram.edited[-1][3]
    callback_data = markup["inline_keyboard"][0][0]["callback_data"]
    assert callback_data == f"s:{row['receipt_control_token']}"
    assert len(callback_data.encode("utf-8")) <= 64


def test_ready_receipt_send_retries_aborted_settlement_without_resending(
    firestore_fake, monkeypatch,
):
    from google.api_core.exceptions import Aborted

    repo = TelegramRepository(firestore_fake.client_class())
    clock, telegram = _Clock(), _Telegram()
    accepted = repo.accept_forward(
        100, chat_id=42, thread_id=5, user_id=7,
        message={"message_id": 110, "text": "one"}, now=clock(),
    )
    original_settlement = repo.settle_notification_attempt
    settlement_calls = []

    def abort_once(notification_id, **kwargs):
        settlement_calls.append((notification_id, kwargs.copy()))
        if len(settlement_calls) == 1:
            raise Aborted("synthetic transaction contention")
        return original_settlement(notification_id, **kwargs)

    monkeypatch.setattr(repo, "settle_notification_attempt", abort_once)
    publisher = TelegramNotificationPublisher(repo, telegram, clock=clock)
    clock.advance(1.1)

    assert _run(publisher.publish(accepted.notification_id)) == "delivered"

    row = repo.get_notification(accepted.notification_id)
    assert len(telegram.sent) == 1
    assert row["message_id"] == 901
    assert row["state"] == "delivered"
    assert len(settlement_calls) == 2
    assert settlement_calls[0] == settlement_calls[1]
    assert settlement_calls[0][1]["outcome"] == "sent"
    assert settlement_calls[0][1]["message_id"] == 901

    callback_data = row["reply_markup"]["inline_keyboard"][0][0]["callback_data"]
    assert callback_data == f"s:{row['receipt_control_token']}"
    save = repo.accept_receipt_save_callback(
        200, chat_id=42, user_id=7, thread_id=5, message_id=901,
        control_token=row["receipt_control_token"], now=clock(),
    )
    assert save.accepted is True

    assert _run(publisher.publish(accepted.notification_id)) == "delivered"
    assert len(telegram.sent) == 1
    assert repo.get_notification(accepted.notification_id)["send_attempts_started"] == 1


def test_slow_transport_matched_burst_reuses_delivered_card_across_close_epochs(firestore_fake):
    client = firestore_fake.client_class()
    repo = TelegramRepository(client)
    clock, telegram = _Clock(), _Telegram()
    transport_second = 1_798_100_000

    first = repo.accept_forward(
        120, chat_id=-10042, thread_id=5, user_id=7,
        message={"message_id": 130, "text": "one"},
        transport_timestamp=transport_second, now=clock(),
    )
    publisher = TelegramNotificationPublisher(repo, telegram, clock=clock)
    assert _run(publisher.publish(first.notification_id)) == "delivered"
    known_message_id = repo.get_notification(first.notification_id)["message_id"]
    assert known_message_id == 901

    # The first card can become Ready and be delivered before the sequential
    # webhook backlog reaches the remaining messages from the same batch.
    clock.advance(1.1)
    assert _run(publisher.publish(first.notification_id)) == "delivered"
    assert "Ready - 1 messages received" in telegram.edited[-1][2]

    clock.advance(8.6)
    second = repo.accept_forward(
        121, chat_id=-10042, thread_id=5, user_id=7,
        message={"message_id": 131, "text": "two"},
        transport_timestamp=transport_second + 1, now=clock(),
    )
    assert second.notification_id == first.notification_id
    assert _run(publisher.publish(first.notification_id)) == "delivered"
    assert "Thinking" in telegram.edited[-1][2]
    assert repo.get_notification(first.notification_id)["message_id"] == known_message_id

    clock.advance(1.2)
    assert _run(publisher.publish(first.notification_id)) == "delivered"
    assert "Ready - 2 messages received" in telegram.edited[-1][2]

    third = repo.accept_forward(
        122, chat_id=-10042, thread_id=5, user_id=7,
        message={"message_id": 132, "text": "three"},
        transport_timestamp=transport_second, now=clock(),
    )
    assert third.notification_id == first.notification_id
    clock.advance(1.1)
    assert _run(publisher.publish(first.notification_id)) == "delivered"
    assert "Ready - 3 messages received" in telegram.edited[-1][2]

    clock.advance(0.1)
    fourth = repo.accept_forward(
        123, chat_id=-10042, thread_id=5, user_id=7,
        message={"message_id": 133, "text": "four"},
        transport_timestamp=transport_second + 1, now=clock(),
    )
    assert fourth.notification_id == first.notification_id
    clock.advance(1.1)
    assert _run(publisher.publish(first.notification_id)) == "delivered"

    ready = repo.get_notification(first.notification_id)
    assert len(telegram.sent) == 1
    assert repo.get_notification(first.notification_id)["message_id"] == known_message_id
    assert ready["body"].startswith("Dialog #1: Ready - 4 messages received.")
    assert ready["reply_markup"]["inline_keyboard"][0][0]["text"] == "Save"


def test_failed_base_card_reuses_one_active_replacement_for_later_members(firestore_fake):
    repo = TelegramRepository(firestore_fake.client_class())
    clock = _Clock()
    telegram = _Telegram(failures=1, failure_category="forbidden")
    publisher = TelegramNotificationPublisher(repo, telegram, clock=clock)
    timestamp = 1_798_110_000

    first = repo.accept_forward(
        124, chat_id=42, user_id=7, media_group_id="replacement-native",
        message={"message_id": 134, "text": "first"},
        transport_timestamp=timestamp, now=clock(),
    )
    assert _run(publisher.publish(first.notification_id)) == "failed"
    failed_base = repo.get_notification(first.notification_id)
    assert failed_base["send_attempts_started"] == 1

    second = repo.accept_forward(
        125, chat_id=42, user_id=7, media_group_id="replacement-native",
        message={"message_id": 135, "text": "second"},
        transport_timestamp=timestamp, now=clock(),
    )
    assert second.notification_id != first.notification_id
    assert _run(publisher.publish(second.notification_id)) == "delivered"
    active_replacement = repo.get_notification(second.notification_id)
    known_message_id = active_replacement["message_id"]
    assert known_message_id == 901

    third = repo.accept_forward(
        126, chat_id=42, user_id=7, media_group_id="replacement-native",
        message={"message_id": 136, "text": "third"},
        transport_timestamp=timestamp, now=clock(),
    )
    assert third.notification_id == second.notification_id
    assert _run(publisher.publish(third.notification_id)) == "delivered"

    assert repo.get_notification(first.notification_id) == failed_base
    current = repo.get_notification(second.notification_id)
    assert current["message_id"] == known_message_id
    assert current["send_attempts_started"] == 1
    assert len(telegram.sent) == 2
    assert len(telegram.edited) == 1


def test_unsupported_first_generic_send_does_not_satisfy_new_draft_first_ack(firestore_fake):
    client = firestore_fake.client_class()
    repo = TelegramRepository(client)
    clock = _Clock()
    skipped = repo.record_unsupported_forward(
        110, chat_id=42, thread_id=5, user_id=7, message_id=120, now=clock(),
    )
    reserved = repo.reserve_notification_attempt(
        skipped.notification_id, attempt_id="generic-send", now=clock(),
    )
    clock.advance(0.25)
    accepted = repo.accept_forward(
        111, chat_id=42, thread_id=5, user_id=7,
        message={"message_id": 121, "text": "accepted source"}, now=clock(),
    )
    assert accepted.notification_id == skipped.notification_id
    repo.record_unsupported_forward(
        112, chat_id=42, thread_id=5, user_id=7, message_id=122, now=clock(),
    )
    repo.settle_notification_attempt(
        skipped.notification_id, attempt_id="generic-send",
        revision=reserved["attempt_revision"], outcome="sent", message_id=901, now=clock(),
    )
    row = repo.get_notification(skipped.notification_id)
    assert row["state"] == "pending"
    assert row.get("first_ack_confirmed") is not True

    telegram = _Telegram()
    publisher = TelegramNotificationPublisher(repo, telegram, clock=clock)
    assert _run(publisher.publish(skipped.notification_id)) == "delivered"
    row = repo.get_notification(skipped.notification_id)
    assert row["first_ack_confirmed"] is True
    assert row["first_ack_confirmed_revision"] == row["attempt_receipt_ack_revision"]
    assert "Dialog #1" in telegram.edited[-1][2]


def test_delayed_first_delivery_of_ready_receipt_confirms_numbered_ack(firestore_fake):
    client = firestore_fake.client_class()
    repo = TelegramRepository(client)
    clock = _Clock()
    accepted = repo.accept_forward(
        113, chat_id=42, thread_id=5, user_id=7,
        message={"message_id": 123, "text": "numbered source"}, now=clock(),
    )
    clock.advance(2)
    telegram = _Telegram()
    publisher = TelegramNotificationPublisher(repo, telegram, clock=clock)

    assert _run(publisher.publish(accepted.notification_id)) == "delivered"
    row = repo.get_notification(accepted.notification_id)
    draft = repo.get_draft(accepted.context_id, accepted.draft_id)
    assert row["body"].startswith("Dialog #1: Ready")
    assert row["first_ack_confirmed"] is True
    assert draft["first_ack_confirmed_at"] is not None
    assert draft["first_ack_notification_id"] == accepted.notification_id


def test_later_receipt_send_failure_cannot_fail_acknowledged_sealed_draft(firestore_fake):
    client = firestore_fake.client_class()
    repo = TelegramRepository(client)
    clock = _Clock()
    first = repo.accept_forward(
        114, chat_id=42, thread_id=5, user_id=7,
        message={"message_id": 124, "text": "first source"}, now=clock(),
    )
    first_delivery = repo.reserve_notification_attempt(
        first.notification_id, attempt_id="first-numbered-send", now=clock(),
    )
    repo.settle_notification_attempt(
        first.notification_id, attempt_id="first-numbered-send",
        revision=first_delivery["attempt_revision"], outcome="sent", message_id=901, now=clock(),
    )
    draft_ref = client.collection("telegram_sessions").document(first.context_id).collection(
        "drafts",
    ).document(first.draft_id)
    draft_ref.update({"state": "processing", "sealed_at": clock(),
                      "manifest_ref": "manifests/m1", "manifest_digest": "digest-m1",
                      "active_save_operation_id": "save-one"})
    clock.advance(2)
    second = repo.accept_forward(
        115, chat_id=42, thread_id=5, user_id=7,
        message={"message_id": 125, "text": "second action"}, now=clock(),
    )
    for index in range(3):
        attempt_id = f"later-send-{index}"
        reserved = repo.reserve_notification_attempt(
            second.notification_id, attempt_id=attempt_id, now=clock(),
        )
        assert reserved["reserved"] is True
        repo.settle_notification_attempt(
            second.notification_id, attempt_id=attempt_id,
            revision=reserved["attempt_revision"], outcome="unknown", now=clock(),
        )
        clock.advance(2)
    assert repo.get_notification(second.notification_id)["state"] == "delivery_unknown"
    assert repo.get_draft(first.context_id, first.draft_id)["state"] == "processing"


def test_create_notification_validates_kind_and_derives_persisted_target(firestore_fake):
    client = firestore_fake.client_class()
    repo = TelegramRepository(client)
    accepted = _accepted(repo)
    for kind in ("queued", "switch_notice", "progress", "final", "error"):
        row = repo.create_notification(f"n-{kind}", context_id=accepted.context_id,
                                       kind=kind, body="trusted", now=NOW)
        assert (row["chat_id"], row["thread_id"]) == (-10042, 5)
    linked = repo.create_notification("n-linked", context_id=accepted.context_id,
                                      kind="queued", body="queued", dialog_number=4,
                                      operation_id="save-4", now=NOW)
    assert (linked["dialog_number"], linked["operation_id"], linked["desired_status_revision"]) == (4, "save-4", 1)
    with pytest.raises(ValueError):
        repo.create_notification("n-invalid", context_id=accepted.context_id,
                                 kind="unknown", body="trusted", now=NOW)
    with pytest.raises(TypeError):
        repo.create_notification("n-target", context_id=accepted.context_id,
                                 kind="queued", body="trusted", chat_id=7, now=NOW)
    with pytest.raises(TypeError):
        repo.create_notification("n-body", context_id=accepted.context_id,
                                 kind="queued", now=NOW)


def test_terminal_notification_reuses_only_matching_linked_final_ledger(firestore_fake, monkeypatch):
    from types import SimpleNamespace
    from services.connectors.telegram.app.terminal_notifications import (
        _linked_final_notification_id,
    )

    client = firestore_fake.client_class()
    repo = TelegramRepository(client)
    accepted = _accepted(repo, update=902)
    terminal = importlib.import_module(
        "services.connectors.telegram.app.terminal_notifications"
    )
    monkeypatch.setattr("core.integrations.firestore.client.get_client", lambda: client)
    operation_id = "save-linked"
    operation_ref = (client.collection("telegram_sessions").document(accepted.context_id)
                     .collection("operations").document(operation_id))
    record = SimpleNamespace(context_id=accepted.context_id, operation_id=operation_id)

    repo.create_notification(
        "canonical-final", context_id=accepted.context_id, kind="final", body="Saved.",
        operation_id=operation_id, now=NOW,
    )
    operation_ref.set({"notification_id": "canonical-final"})
    final_ref = client.collection("notification_outbox").document("canonical-final")
    for transient_state in ("pending", "retry", "sending", "editing"):
        final_ref.update({"state": transient_state})
        assert terminal.update_terminal_notification(record) == "canonical-final"
        assert _linked_final_notification_id(client, record) == "canonical-final"

    repo.create_notification(
        "progress-pointer", context_id=accepted.context_id, kind="progress", body="Working.",
        operation_id=operation_id, now=NOW,
    )
    operation_ref.set({"notification_id": "progress-pointer"})
    assert _linked_final_notification_id(client, record) is None
    repo.create_notification(
        "foreign-final", context_id=accepted.context_id, kind="final", body="Other save.",
        operation_id="other-save", now=NOW,
    )
    operation_ref.set({"notification_id": "foreign-final"})
    assert _linked_final_notification_id(client, record) is None


@pytest.mark.parametrize(
    ("preview_version", "completion_confirmed", "ordinary_save", "expects_link"),
    [(1, True, True, True), (None, True, True, False),
     (1, False, True, False), (1, True, False, False)],
)
def test_terminal_notification_links_only_verified_preview_save(
    firestore_fake, monkeypatch, preview_version, completion_confirmed,
    ordinary_save, expects_link,
):
    from services.connectors.telegram.app import terminal_notifications as terminal

    client = firestore_fake.client_class()
    accepted = _accepted(TelegramRepository(client), update=1903)
    operation_id = "save-terminal-t020"
    record = SimpleNamespace(context_id=accepted.context_id, operation_id=operation_id)
    operation = SimpleNamespace(
        state=SimpleNamespace(value="completed", is_terminal=True),
        title="Verified title", doc_id="safe_doc-123", error=None,
    )
    draft = {"dialog_number": 8, "audio_preview_version": preview_version}
    monkeypatch.setattr("core.integrations.firestore.client.get_client", lambda: client)
    monkeypatch.setattr(
        "core.integrations.firestore.operations.get_operation", lambda *_args: operation,
    )
    monkeypatch.setattr(
        terminal, "_load_terminal_notification_draft",
        lambda *_args: (draft, 8, ordinary_save),
    )
    monkeypatch.setattr(
        terminal, "_verified_completion_details",
        lambda *_args: (completion_confirmed, "Notes/Verified", None),
    )

    notification_id = terminal.update_terminal_notification(record)
    notification = TelegramRepository(client).get_notification(notification_id)

    assert notification is not None
    assert ("https://docs.google.com/document/d/safe_doc-123/edit" in notification["body"]
            ) is expects_link
    if completion_confirmed:
        assert "Folder: Notes/Verified" in notification["body"]
    else:
        assert "Saved and indexed" not in notification["body"]


def test_unknown_send_attempt_budget_survives_replay_and_becomes_delivery_unknown(firestore_fake):
    repo = TelegramRepository(firestore_fake.client_class())
    accepted = _accepted(repo)
    clock, telegram = _Clock(), _Telegram(failures=3)

    def publisher_after_restart():
        return TelegramNotificationPublisher(repo, telegram, clock=clock)

    assert _run(publisher_after_restart().publish(accepted.notification_id)) == "retry"
    clock.advance(1)
    assert _run(publisher_after_restart().publish(accepted.notification_id)) == "retry"
    clock.advance(2)
    assert _run(publisher_after_restart().publish(accepted.notification_id)) == "delivery_unknown"
    assert _run(publisher_after_restart().publish(accepted.notification_id)) == "delivery_unknown"
    row = repo.get_notification(accepted.notification_id)
    assert row["send_attempts_started"] == 3
    assert row["state"] == "delivery_unknown"
    assert len(telegram.sent) == 3


def test_telegram_timeout_error_is_unknown_and_consumes_send_budget(firestore_fake):
    repo = TelegramRepository(firestore_fake.client_class())
    accepted = _accepted(repo)
    clock, telegram = _Clock(), _Telegram(failures=1, failure_category="timeout")
    publisher = TelegramNotificationPublisher(repo, telegram, clock=clock)
    assert _run(publisher.publish(accepted.notification_id)) == "retry"
    row = repo.get_notification(accepted.notification_id)
    assert row["last_outcome"] == "unknown"
    assert row["unknown_send_outcome"] is True
    assert row["send_attempts_started"] == 1


def test_definitive_send_rejection_fails_without_retrying(firestore_fake):
    repo = TelegramRepository(firestore_fake.client_class())
    accepted = _accepted(repo)
    telegram = _Telegram(failures=1, failure_category="forbidden")
    publisher = TelegramNotificationPublisher(repo, telegram, clock=_Clock())

    assert _run(publisher.publish(accepted.notification_id)) == "failed"
    row = repo.get_notification(accepted.notification_id)
    assert row["state"] == "failed"
    assert row["send_attempts_started"] == 1
    assert row["last_outcome"] == "rejected"
    assert row["unknown_send_outcome"] is False

    assert _run(publisher.publish(accepted.notification_id)) == "failed"
    assert len(telegram.sent) == 1


def test_rate_limited_send_honors_retry_after_and_never_exceeds_three_attempts(firestore_fake):
    repo = TelegramRepository(firestore_fake.client_class())
    accepted = _accepted(repo)
    clock = _Clock()
    telegram = _Telegram(failures=3, failure_category="rate_limited", retry_after=7)
    publisher = TelegramNotificationPublisher(repo, telegram, clock=clock)

    assert _run(publisher.publish(accepted.notification_id)) == "retry"
    row = repo.get_notification(accepted.notification_id)
    assert row["last_outcome"] == "rate_limited"
    assert row["retry_not_before"] == NOW + timedelta(seconds=7)
    repo.revise_notification(accepted.notification_id, body="Dialog #1: Updated status", now=clock())
    assert _run(publisher.publish(accepted.notification_id)) == "busy"
    assert len(telegram.sent) == 1

    clock.advance(7)
    assert _run(publisher.publish(accepted.notification_id)) == "retry"
    clock.advance(7)
    assert _run(publisher.publish(accepted.notification_id)) == "failed"
    assert _run(publisher.publish(accepted.notification_id)) == "failed"
    row = repo.get_notification(accepted.notification_id)
    assert row["send_attempts_started"] == 3
    assert row["state"] == "failed"
    assert len(telegram.sent) == 3


def test_unknown_send_followed_by_rate_limits_keeps_delivery_unknown_semantics(firestore_fake):
    class MixedFailures(_Telegram):
        def __init__(self):
            super().__init__()
            self.outcomes = ["timeout", "rate_limited", "rate_limited"]

        async def send_message(self, chat_id, text, *, message_thread_id=None, reply_markup=None,
                               presentation=None):
            self.sent.append((chat_id, text, message_thread_id, reply_markup))
            category = self.outcomes.pop(0)
            raise TelegramAPIError(category, retry_after=7 if category == "rate_limited" else None)

    repo = TelegramRepository(firestore_fake.client_class())
    accepted = _accepted(repo)
    clock, telegram = _Clock(), MixedFailures()
    publisher = TelegramNotificationPublisher(repo, telegram, clock=clock)

    assert _run(publisher.publish(accepted.notification_id)) == "retry"
    clock.advance(1)
    assert _run(publisher.publish(accepted.notification_id)) == "retry"
    assert _run(publisher.publish(accepted.notification_id)) == "busy"
    clock.advance(7)
    assert _run(publisher.publish(accepted.notification_id)) == "delivery_unknown"
    row = repo.get_notification(accepted.notification_id)
    assert row["send_attempts_started"] == 3
    assert row["unknown_send_outcome"] is True
    assert row["last_outcome"] == "rate_limited"
    assert len(telegram.sent) == 3


def test_stale_edit_rate_limit_waits_and_reuses_the_same_message(firestore_fake):
    class StaleEditTelegram(_Telegram):
        def __init__(self, repo, notification_id):
            super().__init__()
            self.repo = repo
            self.notification_id = notification_id
            self.once = True

        async def edit_message_text(self, chat_id, message_id, text, *, presentation=None):
            self.edited.append((chat_id, message_id, text))
            if self.once:
                self.once = False
                self.repo.revise_notification(self.notification_id, body="new body", now=clock())
                raise TelegramAPIError("rate_limited", retry_after=9)
            return {"message_id": message_id}

    repo = TelegramRepository(firestore_fake.client_class())
    accepted = _accepted(repo)
    notification_id = "stale-edit-rate-limit"
    repo.create_notification(notification_id, context_id=accepted.context_id, kind="progress",
                             body="initial", operation_id="edit-op", now=NOW)
    clock = _Clock()
    telegram = StaleEditTelegram(repo, notification_id)
    publisher = TelegramNotificationPublisher(repo, telegram, clock=clock)
    assert _run(publisher.publish(notification_id)) == "delivered"
    repo.revise_notification(notification_id, body="old revision", now=clock())

    assert _run(publisher.publish(notification_id)) == "pending"
    row = repo.get_notification(notification_id)
    assert row["last_outcome"] == "rate_limited"
    assert row["retry_not_before"] == clock() + timedelta(seconds=9)
    assert row["edit_attempts_started"] == 1
    assert _run(publisher.publish(notification_id)) == "busy"
    assert len(telegram.edited) == 1
    clock.advance(9)
    assert _run(publisher.publish(notification_id)) == "delivered"
    row = repo.get_notification(notification_id)
    assert row["edit_attempts_started"] == 2
    assert row["message_id"] == 901
    assert [edit[1] for edit in telegram.edited] == [901, 901]


def test_canonical_not_modified_edit_replay_settles_known_message_without_resend(
    firestore_fake, caplog,
):
    calls = []

    def telegram_response(request):
        method = request.url.path.rsplit("/", 1)[-1]
        calls.append((method, request))
        if method == "sendMessage":
            return httpx.Response(200, json={"ok": True, "result": {"message_id": 933}})
        return httpx.Response(400, json={
            "ok": False, "error_code": 400,
            "description": ("Bad Request: message is not modified: specified new message content "
                            "and reply markup are exactly the same as a current content and reply "
                            "markup of the message"),
        })

    repo = TelegramRepository(firestore_fake.client_class())
    accepted = _accepted(repo)
    notification_id = "known-message-not-modified"
    repo.create_notification(notification_id, context_id=accepted.context_id,
                             kind="progress", body="Initial", operation_id="op-not-modified",
                             now=NOW)
    clock = _Clock()
    transport = httpx.MockTransport(telegram_response)
    http = httpx.AsyncClient(transport=transport)
    publisher = TelegramNotificationPublisher(
        repo, TelegramClient("synthetic-token", http_client=http), clock=clock,
    )
    caplog.set_level("WARNING", logger="services.connectors.telegram.notification_diagnostics")
    try:
        assert _run(publisher.publish(notification_id)) == "delivered"
        repo.revise_notification(notification_id, body="Current", now=clock())
        assert _run(publisher.publish(notification_id)) == "delivered"
        assert _run(publisher.publish(notification_id)) == "delivered"
    finally:
        _run(http.aclose())

    row = repo.get_notification(notification_id)
    assert [method for method, _ in calls] == ["sendMessage", "editMessageText"]
    assert row["message_id"] == 933
    assert row["body"] == "Current"
    assert row["state"] == "delivered"
    assert row["edit_attempts_started"] == 1
    assert not any(
        getattr(record, "event", None) == "telegram_notification_delivery"
        for record in caplog.records
    )


def test_recursive_receipt_refresh_does_not_relabel_settlement_error_as_reservation(
    firestore_fake, caplog,
):
    repo = TelegramRepository(firestore_fake.client_class())
    accepted = _accepted(repo)
    telegram = _Telegram()

    def fail_settlement(*_args, **_kwargs):
        raise RuntimeError("token=secret settlement body=private")

    repo.settle_notification_attempt = fail_settlement
    caplog.set_level("WARNING", logger="services.connectors.telegram.notification_diagnostics")
    publisher = TelegramNotificationPublisher(repo, telegram, clock=_Clock())
    with pytest.raises(RuntimeError):
        _run(publisher.publish(accepted.notification_id))

    diagnostics = [
        record for record in caplog.records
        if getattr(record, "event", None) == "telegram_notification_delivery"
    ]
    assert len(diagnostics) == 1
    assert diagnostics[0].phase == "settlement"
    assert diagnostics[0].category == "storage_error"
    assert diagnostics[0].known_message is True and diagnostics[0].message_id == 901
    assert all(record.phase != "reservation" for record in diagnostics)
    assert len(telegram.sent) == 1


def test_saved_old_group_closure_refreshes_new_draft_card_after_newer_group_closes(firestore_fake):
    repo = TelegramRepository(firestore_fake.client_class())
    first = repo.accept_forward(
        2001, chat_id=-10042, thread_id=5,
        message={"message_id": 201, "text": "first source"}, now=NOW,
    )
    first_card = repo.get_notification(first.notification_id)
    context_ref = repo.client.collection("telegram_sessions").document(first.context_id)
    draft_a_ref = context_ref.collection("drafts").document(first.draft_id)
    final_a_body = "Dialog #1: Saved and indexed. Folder: Client."
    draft_a_ref.update({"state": "completed"})
    context_ref.update({"active_draft_id": None, "draft_status": "completed"})
    repo.client.collection("notification_outbox").document(first.notification_id).update({
        "body": final_a_body, "save_operation_id": "fast-save-a",
        "receipt_terminal": True, "receipt_terminal_kind": "final",
        "receipt_terminal_body": final_a_body,
        "reply_markup": {"inline_keyboard": []},
        "receipt_control_token": None, "state": "delivered",
        "message_id": 911, "revision": first_card["revision"] + 1,
    })

    second_now = NOW + timedelta(seconds=2)
    second = repo.accept_forward(
        2002, chat_id=-10042, thread_id=5,
        message={"message_id": 202, "text": "second source"}, now=second_now,
    )
    assert second.draft_id != first.draft_id
    close_b = repo.refresh_receipt_card(second.notification_id,
                                        now=second_now + timedelta(seconds=2))
    card_b_after_b_close = repo.get_notification(second.notification_id)
    assert close_b == (second.notification_id,)
    assert card_b_after_b_close["body"] == "Dialog #2: Thinking... 1 messages received."
    assert not any(token in card_b_after_b_close["body"] for token in ("РІ", "вЂ"))
    assert card_b_after_b_close["reply_markup"] == {"inline_keyboard": []}
    assert context_ref.get().to_dict()["pending_receipt_groups"] == 1

    close_a = repo.refresh_receipt_card(first.notification_id,
                                        now=second_now + timedelta(seconds=2))
    card_b_ready = repo.get_notification(second.notification_id)
    assert close_a == (first.notification_id, second.notification_id)
    assert card_b_ready["body"].startswith("Dialog #2: Ready - 1 messages received.")
    assert not any(token in card_b_ready["body"] for token in ("РІ", "вЂ"))
    assert "1 messages received" in card_b_ready["body"]
    assert card_b_ready["reply_markup"]["inline_keyboard"][0][0]["text"] == "Save"
    assert repo.get_notification(first.notification_id)["body"] == final_a_body
    assert context_ref.get().to_dict()["pending_receipt_groups"] == 0
    draft_b = repo.get_draft(first.context_id, second.draft_id)
    assert draft_b["ordered_message_ids"] == [202]
    assert draft_b["state"] == "collecting"

    replay = repo.refresh_receipt_card(first.notification_id,
                                       now=second_now + timedelta(seconds=3))
    assert replay == (first.notification_id, second.notification_id)
    assert repo.get_notification(second.notification_id) == card_b_ready
    assert repo.get_notification(first.notification_id)["body"] == final_a_body


def test_last_old_group_closure_refreshes_latest_card_after_terminal_group(firestore_fake):
    repo = TelegramRepository(firestore_fake.client_class())
    first_old = repo.accept_forward(
        2101, chat_id=-10042, thread_id=5,
        message={"message_id": 211, "text": "old group one"}, now=NOW,
    )
    second_old_time = NOW + timedelta(seconds=2)
    second_old = repo.accept_forward(
        2102, chat_id=-10042, thread_id=5,
        message={"message_id": 212, "text": "old group two"}, now=second_old_time,
    )
    assert second_old.draft_id == first_old.draft_id
    assert second_old.notification_id != first_old.notification_id

    context_ref = repo.client.collection("telegram_sessions").document(first_old.context_id)
    draft_a_ref = context_ref.collection("drafts").document(first_old.draft_id)
    terminal_body = "Dialog #1: Saved and indexed. Folder: Client."
    draft_a_ref.update({"state": "completed"})
    context_ref.update({"active_draft_id": None, "draft_status": "completed"})
    second_card = repo.get_notification(second_old.notification_id)
    repo.client.collection("notification_outbox").document(second_old.notification_id).update({
        "body": terminal_body, "save_operation_id": "fast-save-old-a",
        "receipt_terminal": True, "receipt_terminal_kind": "final",
        "receipt_terminal_body": terminal_body,
        "reply_markup": {"inline_keyboard": []},
        "receipt_control_token": None, "state": "delivered",
        "message_id": 912, "revision": second_card["revision"] + 1,
    })

    b_time = NOW + timedelta(seconds=4)
    latest = repo.accept_forward(
        2103, chat_id=-10042, thread_id=5,
        message={"message_id": 213, "text": "new draft source"}, now=b_time,
    )
    assert latest.draft_id != first_old.draft_id
    close_latest = repo.refresh_receipt_card(
        latest.notification_id, now=b_time + timedelta(seconds=2),
    )
    assert close_latest == (latest.notification_id,)
    assert repo.get_notification(latest.notification_id)["body"] == (
        "Dialog #2: Thinking... 1 messages received."
    )

    close_saved_group = repo.refresh_receipt_card(
        second_old.notification_id, now=b_time + timedelta(seconds=3),
    )
    assert close_saved_group == (second_old.notification_id, latest.notification_id)
    latest_while_old_group_pending = repo.get_notification(latest.notification_id)
    assert latest_while_old_group_pending["body"] == "Dialog #2: Thinking... 1 messages received."
    assert repo.client.collection("telegram_sessions").document(first_old.context_id).get().to_dict()[
        "pending_receipt_groups"
    ] == 1

    close_last_old = repo.refresh_receipt_card(
        first_old.notification_id, now=b_time + timedelta(seconds=4),
    )
    latest_ready = repo.get_notification(latest.notification_id)
    assert close_last_old == (first_old.notification_id, latest.notification_id)
    assert latest_ready["body"].startswith("Dialog #2: Ready - 1 messages received.")
    assert latest_ready["reply_markup"]["inline_keyboard"][0][0]["text"] == "Save"
    assert latest_ready["receipt_accepted_count"] == 1
    assert repo.get_notification(second_old.notification_id)["body"] == terminal_body
    assert repo.get_notification(first_old.notification_id)["draft_id"] == first_old.draft_id
    assert repo.client.collection("telegram_sessions").document(first_old.context_id).get().to_dict()[
        "pending_receipt_groups"
    ] == 0

    replay = repo.refresh_receipt_card(
        first_old.notification_id, now=b_time + timedelta(seconds=5),
    )
    assert replay == (first_old.notification_id, latest.notification_id)
    assert repo.get_notification(latest.notification_id) == latest_ready
    assert repo.get_notification(second_old.notification_id)["body"] == terminal_body


@pytest.mark.offline
def test_pending_audio_preview_does_not_publish_a_save_control(
    firestore_fake, sdk_fakes, monkeypatch,
):
    from tests.services.connectors.telegram.test_audio_preview import (
        _PreviewSystem, _accepted_draft, _forward,
    )

    system = _PreviewSystem(
        firestore_fake=firestore_fake, sdk_fakes=sdk_fakes, monkeypatch=monkeypatch,
    )
    app = system.add_worker_app()
    assert system.webhook(app, _forward(
        691, 1691, kind="audio", file_id="audio-691",
    )).status_code == 200
    context_id, draft_id = _accepted_draft(system, [691])
    system.drain_deliveries()

    source = system.repository.list_messages(context_id, draft_id)[0]
    assert source["transcription_state"] == "pending"
    card = system.latest_card(context_id)
    assert card is not None
    assert card.get("receipt_control_token") is None
    assert "Save" not in repr(card.get("reply_markup"))


@pytest.mark.offline
@pytest.mark.parametrize(
    ("manual_outcomes", "save_available"),
    [(["unknown", "unknown", "ok"], True), (["unknown", "unknown", "unknown"], False)],
)
def test_retry_preview_uses_only_unconfirmed_parts_and_a_separate_bounded_round(
    firestore_fake, sdk_fakes, monkeypatch, manual_outcomes, save_available,
):
    from tests.services.connectors.telegram.test_audio_preview import (
        _accepted_draft, _forward, _queue_transcript,
    )

    system, _script = _preview_system(
        firestore_fake, sdk_fakes, monkeypatch,
        script=["ok", "unknown", "unknown", "unknown", *manual_outcomes],
    )
    app = system.apps[0]
    assert system.webhook(app, _forward(
        701, 1701, kind="audio", file_id="audio-701",
    )).status_code == 200
    context_id, draft_id = _accepted_draft(system, [701])
    system.drain_deliveries()

    transcript = "x" * 4_001
    _queue_transcript(sdk_fakes, transcript)
    assert system.dispatch_source(701, app).status_code == 200
    _drive_preview_deliveries(system, app)

    initial_parts = [payload for method, payload in system.sent
                     if method == "sendMessage" and payload.get("reply_parameters")]
    assert len(initial_parts) == 4
    assert initial_parts[0]["reply_parameters"]["message_id"] == 701
    assert all(payload["chat_id"] == 77 and payload.get("message_thread_id") == 5
               for payload in initial_parts)
    assert all(not payload["reply_parameters"].get("allow_sending_without_reply", False)
               for payload in initial_parts)
    assert [payload["text"] for payload in initial_parts[1:]] == [
        initial_parts[1]["text"],
    ] * 3
    from tests.services.connectors.telegram.test_audio_preview import _assert_transcript
    assert _assert_transcript(system.repository, context_id, draft_id, 701) == transcript
    fallback_text = "x" * 32
    assert not [payload for method, payload in system.sent
                if method == "sendMessage" and "reply_parameters" not in payload
                and fallback_text in payload.get("text", "")]
    card = system.latest_card(context_id)
    assert card is not None
    assert card["reply_markup"]["inline_keyboard"][0][0]["text"] == "Retry preview"
    retry_data = card["reply_markup"]["inline_keyboard"][0][0]["callback_data"]
    assert "Save" not in repr(card.get("reply_markup"))
    generated_before_retry = [event for event in sdk_fakes.trace
                              if event.get("boundary") == "gemini"
                              and event.get("operation") == "generate_content"]
    assert len(generated_before_retry) == 1
    downloads_before_retry = list(system.audio_requests)

    callback = {
        "update_id": 2701,
        "callback_query": {
            "id": "preview-retry-1", "from": {"id": 7},
            "message": {
                "message_id": card["message_id"], "date": 1_793_000_000,
                "chat": {"id": 77, "type": "private"}, "message_thread_id": 5,
            },
            "chat_instance": "private-77", "data": retry_data,
        },
    }
    callback_task_start = len(system.tasks)
    assert system.webhook(app, callback).status_code == 200
    retry_action_id = retry_data.removeprefix("rp:")
    from services.connectors.telegram.repository._notifications.preview import (
        _preview_retry_action_doc_id,
    )
    action = (system.db.collection("telegram_audio_preview_actions")
              .document(_preview_retry_action_doc_id(retry_action_id))
              .get().to_dict())
    assert action is not None and action["action_id"] == retry_action_id
    retry_notification = system.repository.get_notification(action["notification_ids"][0])
    old_outbox_id = retry_notification["delivery_outbox_id"]
    sent_before_stale_outbox = len([payload for method, payload in system.sent
                                    if method == "sendMessage"
                                    and payload.get("reply_parameters")])
    stale_delivery = system.deliver(old_outbox_id, app)
    assert stale_delivery.status_code in {200, 503}
    assert (len([payload for method, payload in system.sent
                 if method == "sendMessage" and payload.get("reply_parameters")])
            == sent_before_stale_outbox)
    _drive_preview_dispatches(system, app, callback_task_start)
    assert "Save" not in repr(system.latest_card(context_id).get("reply_markup"))
    pending_observations = []

    def assert_not_ready_before_confirmation(_notification):
        current = system.latest_card(context_id)
        assert current is not None
        assert "Save" not in repr(current.get("reply_markup"))
        pending_observations.append(True)

    _drive_preview_deliveries(
        system, app, on_pending=assert_not_ready_before_confirmation,
    )
    assert pending_observations

    all_parts = [payload for method, payload in system.sent
                 if method == "sendMessage" and payload.get("reply_parameters")]
    assert len(all_parts) == 4 + len(manual_outcomes)
    # The confirmed first part is retained across retry; only part 2 is sent
    # again, from the exact source text committed before the first send.
    assert [payload["reply_parameters"]["message_id"] for payload in all_parts].count(701) == len(all_parts)
    assert all_parts[0]["text"] not in [payload["text"] for payload in all_parts[4:]]
    assert all(payload["text"] == initial_parts[1]["text"] for payload in all_parts[4:])
    assert len([event for event in sdk_fakes.trace
                if event.get("boundary") == "gemini"
                and event.get("operation") == "generate_content"]) == 1

    latest = system.latest_card(context_id)
    assert latest is not None
    fresh_retry_data = None
    if save_available:
        assert latest["reply_markup"]["inline_keyboard"][0][0]["text"] == "Save"
    else:
        assert latest["reply_markup"]["inline_keyboard"][0][0]["text"] == "Retry preview"
        assert "Save" not in repr(latest.get("reply_markup"))
        fresh_retry_data = latest["reply_markup"]["inline_keyboard"][0][0]["callback_data"]
        assert fresh_retry_data != retry_data

    # A redelivered click with a new update ID reuses the action token in both
    # successful and exhausted rounds; it cannot open another send budget.
    callback["update_id"] = 2702
    callback["callback_query"]["id"] = "preview-retry-duplicate"
    callback_task_start = len(system.tasks)
    assert system.webhook(app, callback).status_code == 200
    _drive_preview_dispatches(system, app, callback_task_start)
    _drive_preview_deliveries(system, app)
    duplicate_parts = [payload for method, payload in system.sent
                       if method == "sendMessage" and payload.get("reply_parameters")]
    assert len(duplicate_parts) == len(all_parts)
    assert system.audio_requests == downloads_before_retry
    assert len([event for event in sdk_fakes.trace
                if event.get("boundary") == "gemini"
                and event.get("operation") == "generate_content"]) == len(generated_before_retry)

    sent_before_stale = len([payload for method, payload in system.sent
                             if method == "sendMessage" and payload.get("reply_parameters")])
    downloads_before_stale = list(system.audio_requests)
    recognition_before_stale = len([event for event in sdk_fakes.trace
                                    if event.get("boundary") == "gemini"
                                    and event.get("operation") == "generate_content"])
    assert system.webhook(app, _forward(
        700, 1700, kind="text", text="an earlier composition member",
    )).status_code == 200
    _drive_preview_deliveries(system, app)
    callback["update_id"] = 2703
    callback["callback_query"]["id"] = "preview-retry-stale"
    if fresh_retry_data is not None:
        callback["callback_query"]["data"] = fresh_retry_data
    callback_task_start = len(system.tasks)
    assert system.webhook(app, callback).status_code == 200
    _drive_preview_dispatches(system, app, callback_task_start)
    _drive_preview_deliveries(system, app)
    after_stale = [payload for method, payload in system.sent
                   if method == "sendMessage" and payload.get("reply_parameters")]
    assert len(after_stale) == sent_before_stale
    assert system.audio_requests == downloads_before_stale
    assert len([event for event in sdk_fakes.trace
                if event.get("boundary") == "gemini"
                and event.get("operation") == "generate_content"]) == recognition_before_stale

    assert _accepted_draft(system, [700, 701]) == (context_id, draft_id)


@pytest.mark.offline
def test_missing_native_reply_uses_stable_source_fallback_after_late_insert(
    firestore_fake, sdk_fakes, monkeypatch,
):
    from tests.services.connectors.telegram.test_audio_preview import (
        _accepted_draft, _forward, _queue_transcript,
    )

    system, _script = _preview_system(
        firestore_fake, sdk_fakes, monkeypatch, script=["missing_reply", "ok"],
    )
    app = system.apps[0]
    original_date = 1_793_100_000
    assert system.webhook(app, _forward(
        703, 1703, kind="audio", file_id="audio-703", date=original_date,
    )).status_code == 200
    context_id, draft_id = _accepted_draft(system, [703])
    system.drain_deliveries()
    _queue_transcript(sdk_fakes, "transcript for the original voice")
    assert system.dispatch_source(703, app).status_code == 200
    _drive_preview_deliveries(system, app)

    fallback = [payload for method, payload in system.sent
                if method == "sendMessage" and "reply_parameters" not in payload
                and "transcript for the original voice" in payload.get("text", "")]
    assert len(fallback) == 1
    original_fallback = fallback[0]["text"]
    assert "703" in original_fallback
    assert "Position in this preview" in original_fallback
    position_suffix = original_fallback.split("Position in this preview", 1)[1].lstrip(" :#\t")
    assert position_suffix.startswith("1")
    original_source_time = datetime.fromtimestamp(
        original_date - 60, tz=timezone.utc,
    ).strftime("%H:%M")
    assert original_source_time in original_fallback
    native_attempts = [payload for method, payload in system.sent
                       if method == "sendMessage" and payload.get("reply_parameters")]
    assert len(native_attempts) == 1
    assert native_attempts[0]["reply_parameters"]["message_id"] == 703
    assert native_attempts[0]["chat_id"] == 77
    assert native_attempts[0]["message_thread_id"] == 5

    assert system.webhook(app, _forward(
        702, 1702, kind="audio", file_id="audio-702", date=original_date,
    )).status_code == 200
    assert _accepted_draft(system, [702, 703]) == (context_id, draft_id)
    system.drain_deliveries()
    fallback_after_insert = [payload for method, payload in system.sent
                             if method == "sendMessage" and "reply_parameters" not in payload
                             and "transcript for the original voice" in payload.get("text", "")]
    assert fallback_after_insert == fallback


@pytest.mark.parametrize("retry_after, expected", [
    (90_000, NOW + timedelta(seconds=90_000)),
    (10**100, datetime.max.replace(tzinfo=timezone.utc)),
])
def test_rate_limited_retry_deadline_does_not_truncate_or_overflow(firestore_fake, retry_after, expected):
    repo = TelegramRepository(firestore_fake.client_class())
    accepted = _accepted(repo)
    reservation = repo.reserve_notification_attempt(
        accepted.notification_id, attempt_id="long-retry", now=NOW,
    )

    settled = repo.settle_notification_attempt(
        accepted.notification_id, attempt_id="long-retry",
        revision=reservation["attempt_revision"], outcome="rate_limited",
        retry_after=retry_after, now=NOW,
    )

    assert settled["retry_not_before"] == expected


def test_default_thread_zero_is_persisted_as_no_thread_for_ack_and_new_notice(firestore_fake):
    repo = TelegramRepository(firestore_fake.client_class())
    accepted = repo.accept_forward(
        1, chat_id=-10042, thread_id=0,
        message={"message_id": 11, "text": "source"}, now=NOW,
    )
    ack = repo.get_notification(accepted.notification_id)
    assert ack["thread_id"] is None
    notice = repo.create_notification("default-thread", context_id=accepted.context_id,
                                      kind="switch_notice", body="switched", now=NOW)
    assert notice["thread_id"] is None
    clock, telegram = _Clock(), _Telegram()
    publisher = TelegramNotificationPublisher(repo, telegram, clock=clock)
    assert _run(publisher.publish("default-thread")) == "delivered"
    assert telegram.sent == [(-10042, "switched", None)]


def test_numbered_switch_notice_uses_the_durable_ledger_and_server_authored_body(firestore_fake):
    repo = TelegramRepository(firestore_fake.client_class())
    accepted = _accepted(repo)
    telegram = _Telegram()
    publisher = TelegramNotificationPublisher(repo, telegram, clock=_Clock())

    result = _run(publisher.send_switch_notice(
        context_id=accepted.context_id,
        operation_id="switch-operation",
        notification_id="switch-notification",
        target_doc_id="doc-target",
        dialog_number=12,
    ))

    assert result == "confirmed"
    row = repo.get_notification("switch-notification")
    assert row["kind"] == "switch_notice"
    assert row["operation_id"] == "switch-operation"
    assert row["dialog_number"] == 12
    assert row["body"] == "Starting to process dialog #12."
    assert row["state"] == "delivered"
    assert telegram.sent == [(-10042, "Starting to process dialog #12.", 5)]


@pytest.mark.parametrize("terminal", ["failed", "delivery_unknown", "delivered"])
def test_persisted_switch_notice_state_is_monotonic(firestore_fake, terminal):
    from core.integrations.firestore.operation_queue import claim_head
    from services.connectors.telegram.commands import parse_command
    from services.connectors.telegram.repository import SESSIONS

    client = firestore_fake.client_class()
    repo = TelegramRepository(client)
    accepted = repo.accept_command(
        1, chat_id=42, user_id=7, command=parse_command("open dialog 2"), now=NOW,
    )
    context_ref = client.collection(SESSIONS).document(accepted.context_id)
    lease = claim_head(client, context_ref, owner="switch-worker", now=NOW)
    assert lease is not None
    assert repo.persist_route(
        lease.operation_id,
        {"status": "ok", "kind": "pure_switch", "target_doc_id": "doc-2",
         "conversation_id": "conversation-2", "dialog_number": 2},
        context_id=accepted.context_id, owner=lease.owner, fence=lease.fence, now=NOW,
    ) is True
    set_state = lambda state: repo.set_switch_notice_state(
        accepted.context_id, lease.operation_id, state,
        owner=lease.owner, fence=lease.fence, now=NOW,
    )

    assert set_state("pending") is True
    assert set_state(terminal) is True
    assert set_state("pending") is False
    assert set_state("delivered" if terminal != "delivered" else "failed") is False
    assert repo.get_switch_notice_state(accepted.context_id, lease.operation_id) == terminal


def test_revision_keeps_active_attempt_and_stale_send_is_followed_by_edit(firestore_fake):
    repo = TelegramRepository(firestore_fake.client_class())
    accepted = _accepted(repo)
    reserved = repo.reserve_notification_attempt(accepted.notification_id, attempt_id="attempt-old", now=NOW)
    revised = repo.revise_notification(accepted.notification_id, body="new revision", now=NOW)
    assert revised["in_flight_attempt_id"] == "attempt-old"
    assert revised["revision"] == reserved["attempt_revision"] + 1
    busy = repo.reserve_notification_attempt(accepted.notification_id, attempt_id="attempt-racer", now=NOW)
    assert busy["reserved"] is False

    stale_success = repo.settle_notification_attempt(
        accepted.notification_id, attempt_id="attempt-old", revision=reserved["attempt_revision"],
        outcome="sent", message_id=111, now=NOW,
    )
    assert stale_success["settled"] is True
    assert stale_success["state"] == "pending"
    assert stale_success["message_id"] == 111
    next_attempt = repo.reserve_notification_attempt(
        accepted.notification_id, attempt_id="attempt-edit", now=NOW,
    )
    assert next_attempt["reserved"] is True and next_attempt["is_send"] is False
    assert next_attempt["message_id"] == 111 and next_attempt["body"] == "new revision"
    settled = repo.settle_notification_attempt(
        accepted.notification_id, attempt_id="attempt-edit", revision=next_attempt["attempt_revision"],
        outcome="edited", now=NOW,
    )
    assert settled["state"] == "delivered"
    assert repo.get_notification(accepted.notification_id)["send_attempts_started"] == 1


def test_stale_rejection_does_not_fail_newer_revision(firestore_fake):
    repo = TelegramRepository(firestore_fake.client_class())
    accepted = _accepted(repo)
    reserved = repo.reserve_notification_attempt(accepted.notification_id, attempt_id="old-reject", now=NOW)
    repo.revise_notification(accepted.notification_id, body="new desired body", now=NOW)
    result = repo.settle_notification_attempt(
        accepted.notification_id, attempt_id="old-reject", revision=reserved["attempt_revision"],
        outcome="rejected", now=NOW,
    )
    assert result["state"] == "pending"
    assert result["revision"] == reserved["attempt_revision"] + 1
    retry = repo.reserve_notification_attempt(accepted.notification_id, attempt_id="new-send", now=NOW)
    assert retry["reserved"] is True
    assert retry["body"] == "new desired body"


def test_terminal_unknown_delivery_is_recorded_on_operation(firestore_fake):
    client = firestore_fake.client_class()
    repo = TelegramRepository(client)
    accepted = _accepted(repo)
    operation_ref = client.collection("dialog_operations").document("save-unknown-notice")
    operation_ref.set({"operation_id": "save-unknown-notice", "state": "completed"})
    repo.create_notification("unknown-final", context_id=accepted.context_id, kind="final",
                             body="saved", operation_id="save-unknown-notice", now=NOW)
    clock = _Clock()
    telegram = _Telegram(failures=3)
    publisher = TelegramNotificationPublisher(repo, telegram, clock=clock)
    assert _run(publisher.publish("unknown-final")) == "retry"
    clock.advance(1)
    assert _run(publisher.publish("unknown-final")) == "retry"
    clock.advance(2)
    assert _run(publisher.publish("unknown-final")) == "delivery_unknown"
    operation = operation_ref.get().to_dict()
    assert operation["state"] == "completed"
    assert operation["final_delivery_state"] == "delivery_unknown"
    assert len(telegram.sent) == 3


def test_terminal_notification_delivery_is_durable_and_suppresses_stale_progress(firestore_fake):
    client = firestore_fake.client_class()
    repo = TelegramRepository(client)
    accepted = _accepted(repo)
    operation_ref = client.collection("dialog_operations").document("save-final")
    operation_ref.set({"operation_id": "save-final", "state": "completed"})
    final = repo.create_notification("final-save", context_id=accepted.context_id, kind="final",
                                     body="saved", operation_id="save-final", now=NOW)
    assert repo.create_notification("final-save", context_id=accepted.context_id, kind="final",
                                    body="saved", operation_id="save-final", now=NOW) == final
    telegram = _Telegram()
    publisher = TelegramNotificationPublisher(repo, telegram, clock=_Clock())
    assert _run(publisher.publish("final-save")) == "delivered"
    operation = operation_ref.get().to_dict()
    assert operation["state"] == "completed"
    assert operation["final_delivery_state"] == "delivered"

    repo.create_notification("later-error", context_id=accepted.context_id, kind="error",
                             body="later failure", operation_id="save-final", now=NOW)
    failing_publisher = TelegramNotificationPublisher(
        repo, _Telegram(failures=1, failure_category="forbidden"), clock=_Clock(),
    )
    assert _run(failing_publisher.publish("later-error")) == "failed"
    operation = operation_ref.get().to_dict()
    assert operation["state"] == "completed"
    assert operation["final_delivery_state"] == "delivered"

    progress = repo.create_notification("stale-progress", context_id=accepted.context_id,
                                        kind="progress", body="still working",
                                        operation_id="save-final", now=NOW)
    assert _run(publisher.publish(progress["notification_id"])) == "superseded"
    assert len(telegram.sent) == 1
    assert repo.get_notification("stale-progress")["send_attempts_started"] == 0
    with pytest.raises(ValueError, match="terminal notification"):
        repo.revise_notification("final-save", body="stale final", now=NOW)


def test_terminal_notification_failure_is_recorded_without_changing_operation_state(firestore_fake):
    client = firestore_fake.client_class()
    repo = TelegramRepository(client)
    accepted = _accepted(repo)
    operation_ref = client.collection("dialog_operations").document("save-failed-notice")
    operation_ref.set({"operation_id": "save-failed-notice", "state": "completed"})
    repo.create_notification("failed-final", context_id=accepted.context_id, kind="error",
                             body="save error", operation_id="save-failed-notice", now=NOW)
    publisher = TelegramNotificationPublisher(
        repo, _Telegram(failures=1, failure_category="forbidden"), clock=_Clock(),
    )
    assert _run(publisher.publish("failed-final")) == "failed"
    operation = operation_ref.get().to_dict()
    assert operation["state"] == "completed"
    assert operation["final_delivery_state"] == "failed"


def test_terminal_ack_failure_keeps_collecting_draft_and_sealed_identity(firestore_fake):
    client = firestore_fake.client_class()
    repo = TelegramRepository(client)
    collecting = _accepted(repo, 1)
    for i in range(3):
        attempt_id = f"collecting-{i}"
        reserved = repo.reserve_notification_attempt(collecting.notification_id, attempt_id=attempt_id,
                                                     now=NOW + timedelta(seconds=i * 3))
        result = repo.settle_notification_attempt(collecting.notification_id, attempt_id=attempt_id,
                                                  revision=reserved["attempt_revision"], outcome="unknown",
                                                  now=NOW + timedelta(seconds=i * 3))
    assert result["state"] == "delivery_unknown"
    context = repo.get_context(collecting.context_id)
    assert context["active_draft_id"] == collecting.draft_id
    assert context["lock_owner"] is None
    assert repo.get_draft(collecting.context_id, collecting.draft_id)["state"] == "collecting"

    sealed = repo.accept_forward(
        2, chat_id=-10043, thread_id=5,
        message={"message_id": 12, "text": "sealed source"}, now=NOW,
    )
    draft_ref = client.collection("telegram_sessions").document(sealed.context_id).collection("drafts").document(sealed.draft_id)
    original = {**repo.get_draft(sealed.context_id, sealed.draft_id),
                "state": "processing", "sealed_at": NOW, "manifest_ref": "manifests/m1",
                "manifest_digest": "digest-1", "active_save_operation_id": "save-child"}
    draft_ref.set(original)
    parent_ref = client.collection("telegram_sessions").document(sealed.context_id).collection("operations").document("fifo-parent")
    parent_ref.set({"operation_id": "fifo-parent", "sequence": 1, "state": "pending",
                    "target_draft_id": sealed.draft_id, "save_operation_id": "save-child",
                    "next_operation_id": "independent-successor"})
    successor_ref = client.collection("telegram_sessions").document(sealed.context_id).collection("operations").document("independent-successor")
    successor_ref.set({"operation_id": "independent-successor", "sequence": 2, "state": "pending"})
    save_ref = client.collection("dialog_operations").document("save-child")
    save_ref.set({"operation_id": "save-child", "state": "running",
                  "lease_owner": "worker-1", "lease_expires_at": NOW + timedelta(minutes=1)})
    ctx_ref = client.collection("telegram_sessions").document(sealed.context_id)
    ctx_ref.update({"reserved_operation_id": "fifo-parent", "head_sequence": 1,
                    "active_draft_id": sealed.draft_id, "draft_status": "collecting"})
    for i in range(3):
        attempt_id = f"sealed-{i}"
        reserved = repo.reserve_notification_attempt(sealed.notification_id, attempt_id=attempt_id,
                                                     now=NOW + timedelta(seconds=i * 3))
        result = repo.settle_notification_attempt(sealed.notification_id, attempt_id=attempt_id,
                                                  revision=reserved["attempt_revision"], outcome="unknown",
                                                  now=NOW + timedelta(seconds=i * 3))
    failed = repo.get_draft(sealed.context_id, sealed.draft_id)
    assert result["ack_failure_action"]["dialog_number"] == 1
    assert result["ack_failure_action"]["operation_id"] == "save-child"
    assert result["ack_failure_action"]["parent_operation_id"] == "fifo-parent"
    assert result["ack_failure_action"]["queue_release_required"] is False
    assert failed["state"] == "failed"
    assert failed["manifest_ref"] == original["manifest_ref"]
    assert failed["manifest_digest"] == original["manifest_digest"]
    assert failed["ordered_message_ids"] == original["ordered_message_ids"]
    context = repo.get_context(sealed.context_id)
    assert context["reserved_operation_id"] == "independent-successor"
    assert context["head_sequence"] == 2
    assert context["active_draft_id"] is None
    parent = parent_ref.get().to_dict()
    assert parent["state"] == "failed"
    assert parent["failure_code"] == "ack_delivery_failed"
    assert parent["next_operation_id"] == "independent-successor"
    successor = successor_ref.get().to_dict()
    assert successor["state"] == "pending"
    assert successor["sequence"] == 2
    child = save_ref.get().to_dict()
    assert child["state"] == "failed"
    assert child["error"]["code"] == "ack_delivery_failed"
    assert child["lease_owner"] is None and child["lease_expires_at"] is None


def test_receipt_ack_revision_and_edit_failure_do_not_fail_sealed_draft(firestore_fake):
    client = firestore_fake.client_class()
    repo = TelegramRepository(client)
    accepted = _accepted(repo)
    reserved = repo.reserve_notification_attempt(accepted.notification_id,
                                                 attempt_id="ack-send", now=NOW)
    repo.settle_notification_attempt(accepted.notification_id, attempt_id="ack-send",
                                     revision=reserved["attempt_revision"], outcome="sent",
                                     message_id=901, now=NOW)
    revised = repo.revise_notification(accepted.notification_id, body="new acknowledgement", now=NOW)
    assert revised["revision"] == 2

    draft_ref = client.collection("telegram_sessions").document(accepted.context_id).collection("drafts").document(accepted.draft_id)
    draft_ref.update({"state": "processing", "sealed_at": NOW,
                      "manifest_ref": "manifests/m1", "manifest_digest": "digest-1"})
    notification_ref = client.collection("notification_outbox").document(accepted.notification_id)
    notification_ref.update({"state": "editing", "revision": 2, "desired_status_revision": 2,
                             "edit_attempts_started": 3, "in_flight_attempt_id": "edit-3",
                             "edit_attempts_by_revision": {"2": 3},
                             "attempt_revision": 2, "attempt_expires_at": NOW})
    result = repo.settle_notification_attempt(accepted.notification_id, attempt_id="edit-3",
                                              revision=2, outcome="rejected", now=NOW)
    assert result["state"] == "failed"
    assert repo.get_draft(accepted.context_id, accepted.draft_id)["state"] == "processing"


def test_legacy_expired_third_edit_keeps_lifetime_edit_cap_without_revision_map(firestore_fake):
    client = firestore_fake.client_class()
    repo = TelegramRepository(client)
    accepted = _accepted(repo, update=1200)
    row = repo.create_notification(
        "legacy-three-edits", context_id=accepted.context_id, kind="progress",
        body="legacy progress", now=NOW,
    )
    ref = client.collection("notification_outbox").document(row["notification_id"])
    ref.update({"message_id": 901, "state": "editing", "edit_attempts_started": 3,
                "in_flight_attempt_id": "expired-third-edit", "attempt_revision": 1,
                "attempt_expires_at": NOW - timedelta(seconds=1)})

    reserved = repo.reserve_notification_attempt(
        row["notification_id"], attempt_id="forbidden-fourth-edit", now=NOW,
    )

    assert reserved["reserved"] is False
    assert reserved["state"] == "failed"
    after = repo.get_notification(row["notification_id"])
    assert after["edit_attempts_started"] == 3
    assert "edit_attempts_by_revision" not in after


def test_sealed_ack_failure_preserves_newer_collecting_pointer_without_exact_parent_link(firestore_fake):
    client = firestore_fake.client_class()
    repo = TelegramRepository(client)
    accepted = repo.accept_forward(
        1, chat_id=-10045, thread_id=5,
        message={"message_id": 21, "text": "sealed source"}, now=NOW,
    )
    draft_ref = client.collection("telegram_sessions").document(accepted.context_id).collection("drafts").document(accepted.draft_id)
    draft = {**repo.get_draft(accepted.context_id, accepted.draft_id), "state": "processing",
             "sealed_at": NOW, "manifest_ref": "manifests/old", "manifest_digest": "old-digest",
             "active_save_operation_id": "save-child"}
    draft_ref.set(draft)
    context_ref = client.collection("telegram_sessions").document(accepted.context_id)
    context_ref.update({"active_draft_id": "newer-draft", "draft_status": "collecting",
                        "active_conversation_id": f"{accepted.context_id}-2",
                        "selected_dialog_number": 2, "selection_sequence": 2,
                        "reserved_operation_id": "unrelated-parent", "head_sequence": 8})
    client.collection("telegram_sessions").document(accepted.context_id).collection("drafts").document("newer-draft").set(
        {"draft_id": "newer-draft", "state": "collecting"}
    )
    for i in range(3):
        attempt_id = f"unlinked-{i}"
        moment = NOW + timedelta(seconds=i * 3)
        reserved = repo.reserve_notification_attempt(accepted.notification_id, attempt_id=attempt_id, now=moment)
        result = repo.settle_notification_attempt(accepted.notification_id, attempt_id=attempt_id,
                                                  revision=reserved["attempt_revision"], outcome="unknown", now=moment)
    state = repo.get_context(accepted.context_id)
    assert result["ack_failure_action"]["queue_release_required"] is True
    assert state["active_draft_id"] == "newer-draft"
    assert state["draft_status"] == "collecting"
    assert state["active_conversation_id"] == f"{accepted.context_id}-2"
    assert state["selected_dialog_number"] == 2
    assert state["selection_sequence"] == 2
    assert state["reserved_operation_id"] == "unrelated-parent"
    assert repo.get_draft(accepted.context_id, accepted.draft_id)["manifest_digest"] == "old-digest"


def _publish_t011_clarification(
    firestore_fake, *, update_id=99001, chat_id=910, user_id=77, thread_id=5,
):
    """Create a real accepted/claimed operation and publish a T011 prompt."""
    import hashlib

    from core.integrations.firestore.operation_queue import claim_head
    from services.connectors.telegram.models import (
        ClarificationState, PendingClarification, build_clarification_id,
    )
    from services.connectors.telegram.repository._common import SESSIONS
    from services.connectors.telegram.repository._clarifications import build_clarification_request
    from services.connectors.telegram.runtime.ledger import FirestoreAgentLedger
    from services.connectors.telegram.runtime.routing_context import BoundRef, RoutingContextSnapshot
    from services.connectors.telegram.commands import parse_command

    client = firestore_fake.client_class()
    repository = TelegramRepository(client)
    command = parse_command("Move the conversation to Archive")
    accepted = repository.accept_command(
        update_id, chat_id=chat_id, user_id=user_id, thread_id=thread_id,
        command=command, now=NOW,
    )
    context_ref = client.collection(SESSIONS).document(accepted.context_id)
    lease = claim_head(client, context_ref, owner="clarifier", now=NOW)
    assert lease is not None
    operation = context_ref.collection("operations").document(accepted.operation_id).get().to_dict()
    conversation_id = "conversation-clarification-test"
    command_ref = BoundRef(
        ref=operation["input_ref"], digest=hashlib.sha256(command.text.encode()).hexdigest(),
        context_id=accepted.context_id, actor_id=user_id, conversation_id=conversation_id,
        operation_id=accepted.operation_id,
    )
    history_ref = BoundRef(
        ref="history-test", digest=hashlib.sha256(b"history").hexdigest(),
        context_id=accepted.context_id, actor_id=user_id, conversation_id=conversation_id,
        operation_id="history-test-op",
    )
    snapshot = RoutingContextSnapshot(
        context_id=accepted.context_id, actor_id=user_id, operation_id=accepted.operation_id,
        selected_conversation_id=conversation_id, selected_conversation_kind="chat",
        accepted_command=command.text, accepted_command_ref=command_ref,
        full_history_ref=history_ref,
    )
    ledger = FirestoreAgentLedger(
        client, context_id=accepted.context_id, operation_id=accepted.operation_id,
        owner=lease.owner, fence=lease.fence, clock=lambda: NOW,
    )
    context_checkpoint = ledger.save_routing_checkpoint(
        "context", actor_id=user_id, conversation_id=conversation_id, value=snapshot.to_dict(),
    )
    clarification_id = build_clarification_id(accepted.context_id, accepted.operation_id)
    prefix = f"{SESSIONS}/{accepted.context_id}/clarifications/{clarification_id}/"
    pending = PendingClarification(
        clarification_id=clarification_id, context_id=accepted.context_id, actor_id=user_id,
        initiating_operation_id=accepted.operation_id,
        origin_conversation_id=conversation_id,
        original_command_ref=context_checkpoint["ref"],
        original_command_digest=context_checkpoint["digest"], action="move_transcript",
        resolved_parameters={"doc_id": "doc-a"}, missing_slots=("destination",),
        evidence_snapshot_ref=context_checkpoint["ref"],
        evidence_snapshot_digest=context_checkpoint["digest"],
        state=ClarificationState.WAITING, created_at=NOW, updated_at=NOW,
        questions_ref=prefix + "questions", answers_ref=prefix + "answers",
    )
    request = build_clarification_request(
        pending, context_checkpoint,
        question={"slot": "destination", "options": ["A", "B"]},
        prompt_body="Which destination should I use?",
    )
    intent_checkpoint = ledger.save_routing_checkpoint(
        "intent", actor_id=user_id, conversation_id=conversation_id, value=request,
    )
    completion = repository.prepare_clarification_completion(intent_checkpoint)
    assert repository.complete_with_clarification(
        accepted.context_id, accepted.operation_id, owner=lease.owner,
        fence=lease.fence, completion=completion, now=NOW, clock=lambda: NOW,
    )
    return client, repository, accepted, completion.pending


def test_t011_clarification_publishes_verified_question_delivery_evidence(firestore_fake):
    import hashlib

    from core.integrations.firestore.outbox import get_outbox_record, task_payload
    from services.connectors.telegram.repository._common import SESSIONS

    client, repository, accepted, pending = _publish_t011_clarification(firestore_fake)
    telegram = _Telegram()
    publisher = TelegramNotificationPublisher(repository, telegram, clock=lambda: NOW)
    notification_id = "tgclarif-" + hashlib.sha256(
        f"{pending.clarification_id}:1".encode()
    ).hexdigest()

    assert _run(publisher.publish(notification_id)) == "delivered"
    assert telegram.sent == [(910, "Which destination should I use?", 5)]
    notification = repository.get_notification(notification_id)
    assert notification["operation_id"] is None
    assert notification["message_id"] == 901
    evidence = notification["question_delivery_evidence"]
    assert evidence["context_id"] == accepted.context_id
    assert evidence["clarification_id"] == pending.clarification_id
    assert evidence["question_ref"].endswith("/questions/1")
    assert evidence["message_id"] == 901 and evidence["delivered_at"].tzinfo is not None
    assert evidence["prompt_digest"] == hashlib.sha256(
        notification["body"].encode("utf-8")
    ).hexdigest()
    operation = client.collection(SESSIONS).document(accepted.context_id).collection(
        "operations").document(accepted.operation_id).get().to_dict()
    assert operation["state"] == "completed"
    assert operation.get("lease_owner") is None
    task = get_outbox_record(client, operation["result"]["prompt_outbox_id"])
    assert task.context_id == accepted.context_id
    assert task.notification_id == notification_id
    assert task.operation_id is None
    assert "operation_id" not in task_payload(task)
    assert _run(publisher.publish(notification_id)) == "delivered"
    assert len(telegram.sent) == 1


def test_superseded_clarification_reservation_does_not_send_or_charge_budget(firestore_fake):
    import hashlib

    from services.connectors.telegram.repository._common import SESSIONS

    client, repository, accepted, pending = _publish_t011_clarification(firestore_fake)
    context_ref = client.collection(SESSIONS).document(accepted.context_id)
    context = context_ref.get().to_dict()
    context["pending_clarification_id"] = None
    context_ref.set(context)
    notification_id = "tgclarif-" + hashlib.sha256(
        f"{pending.clarification_id}:1".encode()
    ).hexdigest()
    telegram = _Telegram()
    publisher = TelegramNotificationPublisher(repository, telegram, clock=lambda: NOW)

    assert _run(publisher.publish(notification_id)) == "superseded"
    assert telegram.sent == []
    row = repository.get_notification(notification_id)
    assert row["send_attempts_started"] == 0
    assert row.get("question_delivery_evidence") is None


def test_clarification_send_settlement_keeps_evidence_after_concurrent_cancellation(firestore_fake):
    import hashlib

    from services.connectors.telegram.models import ClarificationState, PendingClarification
    from services.connectors.telegram.repository._common import SESSIONS

    client, repository, accepted, pending = _publish_t011_clarification(firestore_fake)
    context_ref = client.collection(SESSIONS).document(accepted.context_id)
    parent_ref = context_ref.collection("clarifications").document(pending.clarification_id)
    notification_id = "tgclarif-" + hashlib.sha256(
        f"{pending.clarification_id}:1".encode()
    ).hexdigest()

    class CancellingTelegram(_Telegram):
        async def send_message(self, chat_id, text, *, message_thread_id=None,
                               reply_markup=None, presentation=None):
            parent = PendingClarification.from_dict(parent_ref.get().to_dict()).to_dict()
            parent.update({"state": ClarificationState.CANCELLED.value,
                           "missing_slots": [], "revision": parent["revision"] + 1,
                           "updated_at": NOW + timedelta(seconds=1)})
            parent_ref.set(parent)
            context = context_ref.get().to_dict()
            context["pending_clarification_id"] = None
            context_ref.set(context)
            return await super().send_message(
                chat_id, text, message_thread_id=message_thread_id,
                reply_markup=reply_markup, presentation=presentation,
            )

    telegram = CancellingTelegram()
    publisher = TelegramNotificationPublisher(repository, telegram, clock=lambda: NOW)
    assert _run(publisher.publish(notification_id)) == "delivered"
    notification = repository.get_notification(notification_id)
    assert notification["message_id"] == 901
    assert notification["question_delivery_evidence"]["message_id"] == 901
    assert notification["question_delivery_evidence"]["clarification_id"] == pending.clarification_id
    assert context_ref.get().to_dict()["pending_clarification_id"] is None


def test_clarification_send_settlement_preserves_newer_waiting_generation(firestore_fake):
    import hashlib

    from services.connectors.telegram.models import PendingClarification
    from services.connectors.telegram.repository._common import SESSIONS

    client, repository, accepted, pending = _publish_t011_clarification(firestore_fake)
    context_ref = client.collection(SESSIONS).document(accepted.context_id)
    parent_ref = context_ref.collection("clarifications").document(pending.clarification_id)
    notification_id = "tgclarif-" + hashlib.sha256(
        f"{pending.clarification_id}:1".encode()
    ).hexdigest()

    class AdvancingTelegram(_Telegram):
        async def send_message(self, chat_id, text, *, message_thread_id=None,
                               reply_markup=None, presentation=None):
            parent = PendingClarification.from_dict(parent_ref.get().to_dict()).to_dict()
            parent.update({"generation": 2, "revision": 2,
                           "updated_at": NOW + timedelta(seconds=1)})
            parent_ref.set(parent)
            context = context_ref.get().to_dict()
            context["pending_clarification_id"] = pending.clarification_id
            context["clarification_generation"] = 2
            context_ref.set(context)
            return await super().send_message(
                chat_id, text, message_thread_id=message_thread_id,
                reply_markup=reply_markup, presentation=presentation,
            )

    telegram = AdvancingTelegram()
    publisher = TelegramNotificationPublisher(repository, telegram, clock=lambda: NOW)
    assert _run(publisher.publish(notification_id)) == "delivered"
    notification = repository.get_notification(notification_id)
    assert notification["message_id"] == 901
    assert notification["question_delivery_evidence"]["generation"] == 1
    assert PendingClarification.from_dict(parent_ref.get().to_dict()).generation == 2
    assert context_ref.get().to_dict()["clarification_generation"] == 2


def test_terminal_unknown_clarification_delivery_fails_only_waiting_intent(firestore_fake):
    import hashlib

    from services.connectors.telegram.models import ClarificationState, PendingClarification
    from services.connectors.telegram.repository._common import SESSIONS

    client, repository, accepted, pending = _publish_t011_clarification(firestore_fake)
    context_ref = client.collection(SESSIONS).document(accepted.context_id)
    parent_ref = context_ref.collection("clarifications").document(pending.clarification_id)
    notification_id = "tgclarif-" + hashlib.sha256(
        f"{pending.clarification_id}:1".encode()
    ).hexdigest()
    clock = _Clock()
    telegram = _Telegram(failures=3)
    publisher = TelegramNotificationPublisher(repository, telegram, clock=clock)

    results = []
    for _ in range(3):
        results.append(_run(publisher.publish(notification_id)))
        clock.advance(100)
    assert results[-1] == "delivery_unknown"
    parent = PendingClarification.from_dict(parent_ref.get().to_dict())
    assert parent.state is ClarificationState.FAILED
    assert parent.missing_slots == ()
    assert parent.safe_error == "clarification_prompt_delivery_failed"
    assert context_ref.get().to_dict()["pending_clarification_id"] is None
    notification = repository.get_notification(notification_id)
    assert notification["message_id"] is None
    assert "question_delivery_evidence" not in notification


def test_late_prompt_settlement_never_rewrites_prior_intake_snapshot(firestore_fake):
    import hashlib

    from services.connectors.telegram.commands import parse_command
    from services.connectors.telegram.repository._common import SESSIONS

    client, repository, accepted, pending = _publish_t011_clarification(firestore_fake)
    notification_id = "tgclarif-" + hashlib.sha256(
        f"{pending.clarification_id}:1".encode()
    ).hexdigest()
    before_send = repository.accept_command(
        99002, chat_id=910, user_id=77, thread_id=5,
        command=parse_command("The second option"), now=NOW + timedelta(seconds=2),
        transport_timestamp=int((NOW + timedelta(seconds=2)).timestamp()),
    )
    before_ref = client.collection(SESSIONS).document(accepted.context_id).collection(
        "commands").document("99002")
    before_snapshot = before_ref.get().to_dict()
    assert before_snapshot["observed_question_delivery_ref"] is None

    telegram = _Telegram()
    publisher = TelegramNotificationPublisher(
        repository, telegram, clock=lambda: NOW + timedelta(seconds=10),
    )
    assert _run(publisher.publish(notification_id)) == "delivered"
    assert before_ref.get().to_dict() == before_snapshot

    after_send = repository.accept_command(
        99003, chat_id=910, user_id=77, thread_id=5,
        command=parse_command("The second option"), now=NOW + timedelta(seconds=12),
        transport_timestamp=int((NOW + timedelta(seconds=12)).timestamp()),
    )
    after_snapshot = client.collection(SESSIONS).document(accepted.context_id).collection(
        "commands").document("99003").get().to_dict()
    evidence = after_snapshot["observed_question_delivery_ref"]
    assert after_snapshot["observed_clarification_id"] == pending.clarification_id
    assert after_snapshot["observed_clarification_generation"] == 1
    assert evidence["notification_id"] == notification_id
    assert evidence["message_id"] == 901
    assert after_send.context_id == accepted.context_id


@pytest.mark.parametrize("tamper", ["actor", "body", "question_revision", "question_digest"])
def test_current_clarification_prompt_tampering_fails_before_attempt_budget(
    firestore_fake, tamper,
):
    import hashlib

    from services.connectors.telegram.repository._common import SESSIONS

    client, repository, accepted, pending = _publish_t011_clarification(firestore_fake)
    notification_id = "tgclarif-" + hashlib.sha256(
        f"{pending.clarification_id}:1".encode()
    ).hexdigest()
    notification_ref = client.collection("notification_outbox").document(notification_id)
    notification = notification_ref.get().to_dict()
    question_ref = client.collection(SESSIONS).document(accepted.context_id).collection(
        "clarifications").document(pending.clarification_id).collection("questions").document("1")
    question = question_ref.get().to_dict()
    if tamper == "actor":
        notification["actor_id"] = 78
        notification_ref.set(notification)
    elif tamper == "body":
        notification["body"] += " changed"
        notification_ref.set(notification)
    elif tamper == "question_revision":
        question["prompt_notification_revision"] = 2
        question_ref.set(question)
    else:
        question["prompt_digest"] = "0" * 64
        question_ref.set(question)

    with pytest.raises(ValueError):
        repository.reserve_notification_attempt(
            notification_id, attempt_id=f"attempt-{tamper}", now=NOW,
        )
    assert repository.get_notification(notification_id)["send_attempts_started"] == 0


@pytest.mark.parametrize("notification_thread_id", [None, 0])
def test_clarification_route_accepts_only_normalized_no_topic_alias(
    firestore_fake, notification_thread_id,
):
    import hashlib

    from services.connectors.telegram.repository._common import SESSIONS
    from services.connectors.telegram.commands import parse_command

    client, repository, accepted, pending = _publish_t011_clarification(
        firestore_fake, thread_id=None,
    )
    notification_id = "tgclarif-" + hashlib.sha256(
        f"{pending.clarification_id}:1".encode()
    ).hexdigest()
    context_ref = client.collection(SESSIONS).document(accepted.context_id)
    context_ref.update({"thread_id": 0})
    notification_ref = client.collection("notification_outbox").document(notification_id)
    notification_ref.update({"thread_id": notification_thread_id})
    telegram = _Telegram()
    publisher = TelegramNotificationPublisher(repository, telegram, clock=lambda: NOW)

    assert _run(publisher.publish(notification_id)) == "delivered"
    assert telegram.sent == [(910, "Which destination should I use?", None)]
    assert repository.get_notification(notification_id)["thread_id"] is None
    answer_date = NOW + timedelta(seconds=5)
    answer = repository.accept_command(
        99031, chat_id=910, user_id=77, thread_id=None,
        command=parse_command("the answer after delivery"), message_id=99032,
        transport_timestamp=int(answer_date.timestamp()), now=NOW + timedelta(seconds=10),
    )
    command = client.collection(SESSIONS).document(accepted.context_id).collection(
        "commands",
    ).document("99031").get().to_dict()
    proof = command["observed_question_delivery_ref"]
    assert answer.context_id == accepted.context_id
    assert proof["notification_id"] == notification_id
    assert proof["message_id"] == 901
    assert proof["binding_kind"] == "plain"


@pytest.mark.parametrize(
    ("route_target", "bad_value"),
    [(target, value) for target in ("context", "notification")
     for value in (False, True, 0.0, "0")],
)
def test_clarification_route_rejects_bool_float_and_string_thread_aliases(
    firestore_fake, route_target, bad_value,
):
    import hashlib

    from services.connectors.telegram.repository._common import SESSIONS

    client, repository, accepted, pending = _publish_t011_clarification(firestore_fake)
    notification_id = "tgclarif-" + hashlib.sha256(
        f"{pending.clarification_id}:1".encode()
    ).hexdigest()
    ref = (client.collection(SESSIONS).document(accepted.context_id)
           if route_target == "context"
           else client.collection("notification_outbox").document(notification_id))
    ref.update({"thread_id": bad_value})
    with pytest.raises(ValueError):
        repository.reserve_notification_attempt(
            notification_id, attempt_id="thread-invalid", now=NOW,
        )
    assert repository.get_notification(notification_id)["send_attempts_started"] == 0


def test_abandoned_clarification_attempt_budget_exhaustion_fails_exact_waiting_parent(firestore_fake):
    import hashlib

    from services.connectors.telegram.models import ClarificationState, PendingClarification
    from services.connectors.telegram.repository._common import SESSIONS

    client, repository, accepted, pending = _publish_t011_clarification(firestore_fake)
    notification_id = "tgclarif-" + hashlib.sha256(
        f"{pending.clarification_id}:1".encode()
    ).hexdigest()
    context_ref = client.collection(SESSIONS).document(accepted.context_id)
    parent_ref = context_ref.collection("clarifications").document(pending.clarification_id)
    parent_ref.update({"forward_compatible_metadata": {"keep": True}})

    reservations = [
        repository.reserve_notification_attempt(
            notification_id, attempt_id=f"abandoned-{index}",
            now=NOW + timedelta(seconds=61 * index),
        )
        for index in range(3)
    ]
    assert all(reservation["reserved"] for reservation in reservations)
    exhausted = repository.reserve_notification_attempt(
        notification_id, attempt_id="after-budget", now=NOW + timedelta(seconds=183),
    )

    assert exhausted["reserved"] is False
    assert exhausted["state"] == "delivery_unknown"
    row = repository.get_notification(notification_id)
    assert row["send_attempts_started"] == 3
    assert "question_delivery_evidence" not in row
    parent = parent_ref.get().to_dict()
    assert parent["state"] == ClarificationState.FAILED.value
    assert parent["missing_slots"] == []
    assert parent["forward_compatible_metadata"] == {"keep": True}
    assert context_ref.get().to_dict()["pending_clarification_id"] is None


def test_clarification_attempt_binding_is_stored_and_required_for_settlement(firestore_fake):
    import copy
    import hashlib

    client, repository, _accepted, pending = _publish_t011_clarification(firestore_fake)
    notification_id = "tgclarif-" + hashlib.sha256(
        f"{pending.clarification_id}:1".encode()
    ).hexdigest()
    reservation = repository.reserve_notification_attempt(
        notification_id, attempt_id="binding-attempt", now=NOW,
    )
    stored = repository.get_notification(notification_id)["attempt_clarification_binding"]
    original_binding = copy.deepcopy(stored["question_binding"])
    assert stored["attempt_id"] == "binding-attempt"
    assert stored["attempt_revision"] == reservation["attempt_revision"]
    reservation["clarification_binding"]["generation"] = True
    assert stored["question_binding"] == original_binding

    with pytest.raises(ValueError, match="binding"):
        repository.settle_notification_attempt(
            notification_id, attempt_id="binding-attempt", revision=1,
            outcome="sent", message_id=901, now=NOW,
        )
    for altered in (
        {**original_binding, "generation": True},
        {**original_binding, "revision": True},
        {**original_binding, "clarification_revision": True},
    ):
        with pytest.raises(ValueError, match="binding"):
            repository.settle_notification_attempt(
                notification_id, attempt_id="binding-attempt", revision=1,
                outcome="sent", message_id=901, now=NOW,
                clarification_binding=altered,
            )
    client.collection("notification_outbox").document(notification_id).update({
        "attempt_clarification_binding": None,
    })
    with pytest.raises(ValueError, match="binding"):
        repository.settle_notification_attempt(
            notification_id, attempt_id="binding-attempt", revision=1,
            outcome="sent", message_id=901, now=NOW,
            clarification_binding=original_binding,
        )
    client.collection("notification_outbox").document(notification_id).update({
        "attempt_clarification_binding": stored,
    })
    settled = repository.settle_notification_attempt(
        notification_id, attempt_id="binding-attempt", revision=1,
        outcome="sent", message_id=901, now=NOW,
        clarification_binding=original_binding,
    )
    assert settled["settled"] is True
    assert settled["question_delivery_evidence"]["message_id"] == 901


@pytest.mark.parametrize("advance", ["claimed", "unknown", "new_generation", "new_pointer"])
def test_terminal_clarification_rejection_preserves_advanced_parent_and_pointer(
    firestore_fake, advance,
):
    import hashlib

    from services.connectors.telegram.models import PendingClarification
    from services.connectors.telegram.repository._common import SESSIONS

    client, repository, accepted, pending = _publish_t011_clarification(firestore_fake)
    notification_id = "tgclarif-" + hashlib.sha256(
        f"{pending.clarification_id}:1".encode()
    ).hexdigest()
    context_ref = client.collection(SESSIONS).document(accepted.context_id)
    parent_ref = context_ref.collection("clarifications").document(pending.clarification_id)

    class AdvancingRejectTelegram(_Telegram):
        async def send_message(self, chat_id, text, *, message_thread_id=None,
                               reply_markup=None, presentation=None):
            parent = PendingClarification.from_dict(parent_ref.get().to_dict()).to_dict()
            context = context_ref.get().to_dict()
            if advance in {"claimed", "unknown"}:
                parent.update({
                    "state": advance, "missing_slots": [], "revision": 2,
                    "resolved_parameters": {"doc_id": "doc-a", "destination_id": "folder-a"},
                    "execution_operation_id": "new-execution",
                    "execution_plan_ref": (
                        f"{SESSIONS}/{accepted.context_id}/operations/new-execution/plans/pinned"
                    ),
                    "execution_plan_digest": "a" * 64,
                })
                if advance == "unknown":
                    parent["safe_error"] = "effect_outcome_unknown"
            elif advance == "new_generation":
                parent.update({"generation": 2, "revision": 2})
                context["clarification_generation"] = 2
            else:
                parent.update({"state": "replaced", "missing_slots": [],
                               "revision": 2, "safe_error": "replaced_by_new_intent"})
                context.update({"pending_clarification_id": "new-pending",
                                "clarification_generation": 2})
            parent_ref.set(parent)
            context_ref.set(context)
            raise TelegramAPIError("forbidden")

    publisher = TelegramNotificationPublisher(
        repository, AdvancingRejectTelegram(), clock=lambda: NOW,
    )
    assert _run(publisher.publish(notification_id)) == "failed"
    parent = parent_ref.get().to_dict()
    context = context_ref.get().to_dict()
    if advance == "claimed":
        assert PendingClarification.from_dict(parent).state.value == "claimed"
        assert context["pending_clarification_id"] == pending.clarification_id
    elif advance == "unknown":
        assert PendingClarification.from_dict(parent).state.value == "unknown"
        assert context["pending_clarification_id"] == pending.clarification_id
    elif advance == "new_generation":
        assert parent["state"] == "waiting" and parent["generation"] == 2
        assert context["clarification_generation"] == 2
    else:
        assert parent["state"] == "replaced"
        assert context["pending_clarification_id"] == "new-pending"
    assert "question_delivery_evidence" not in repository.get_notification(notification_id)


def test_clarification_attempt_contention_and_rate_limits_remain_bounded(firestore_fake):
    import hashlib

    _client, repository, _accepted, pending = _publish_t011_clarification(firestore_fake)
    notification_id = "tgclarif-" + hashlib.sha256(
        f"{pending.clarification_id}:1".encode()
    ).hexdigest()
    clock = _Clock()
    original_reserve = repository.reserve_notification_attempt
    contention = []

    def on_send_contend():
        contention.append(original_reserve(
            notification_id, attempt_id="contender", now=clock.now + timedelta(seconds=1),
        ))

    class ContendingRateLimitTelegram(_Telegram):
        async def send_message(self, chat_id, text, *, message_thread_id=None,
                               reply_markup=None, presentation=None):
            if not contention:
                on_send_contend()
            return await super().send_message(
                chat_id, text, message_thread_id=message_thread_id,
                reply_markup=reply_markup, presentation=presentation,
            )

    telegram = ContendingRateLimitTelegram(
        failures=3, failure_category="rate_limited", retry_after=5,
    )
    publisher = TelegramNotificationPublisher(repository, telegram, clock=clock)
    assert _run(publisher.publish(notification_id)) == "retry"
    assert contention[0]["reserved"] is False
    assert len(telegram.sent) == 1
    assert _run(publisher.publish(notification_id)) == "busy"
    clock.advance(4)
    assert _run(publisher.publish(notification_id)) == "busy"
    clock.advance(1)
    assert _run(publisher.publish(notification_id)) == "retry"
    clock.advance(5)
    assert _run(publisher.publish(notification_id)) == "failed"
    row = repository.get_notification(notification_id)
    assert row["send_attempts_started"] == 3
    assert len(telegram.sent) == 3
    assert "question_delivery_evidence" not in row


def _prepare_later_generation_clarification(firestore_fake, *, corrupt_scope=False):
    """Build a metadata-only later prompt produced by a distinct answer operation."""
    import hashlib

    from services.connectors.telegram.repository._common import (
        NOTIFICATIONS, SESSIONS, _routing_checkpoint_path,
    )

    client, repository, accepted, pending = _publish_t011_clarification(firestore_fake)
    context_ref = client.collection(SESSIONS).document(accepted.context_id)
    parent_ref = context_ref.collection("clarifications").document(pending.clarification_id)
    context = context_ref.get().to_dict()
    parent = parent_ref.get().to_dict()
    context["clarification_generation"] = 2
    parent.update({"generation": 2, "revision": 2, "updated_at": NOW})
    context_ref.set(context)
    parent_ref.set(parent)

    body = "Which account should receive the updated request?"
    notification_id = "tgclarif-" + hashlib.sha256(
        f"{pending.clarification_id}:2".encode("utf-8")
    ).hexdigest()
    producer_operation_id = "answer-operation-2"
    payload_ref = _routing_checkpoint_path(
        accepted.context_id, producer_operation_id, "intent",
    )
    question_path = (
        f"{SESSIONS}/{accepted.context_id}/clarifications/{pending.clarification_id}"
        "/questions/2"
    )
    question_payload_ref = payload_ref
    if corrupt_scope:
        question_payload_ref = _routing_checkpoint_path(
            accepted.context_id, "other-answer-operation", "intent",
        )
    context_ref.collection("clarifications").document(
        pending.clarification_id,
    ).collection("questions").document("2").set({
        "protocol": "clarification-question-v1",
        "context_id": accepted.context_id,
        "actor_id": 77,
        "clarification_id": pending.clarification_id,
        "generation": 2,
        "question_ref": question_path,
        "created_at": NOW,
        "prompt_notification_id": notification_id,
        "prompt_notification_revision": 1,
        "prompt_digest": hashlib.sha256(body.encode("utf-8")).hexdigest(),
        "question_payload_ref": question_payload_ref,
        "question_payload_digest": hashlib.sha256(b"later intent checkpoint").hexdigest(),
    })
    initial_notification_id = "tgclarif-" + hashlib.sha256(
        f"{pending.clarification_id}:1".encode("utf-8")
    ).hexdigest()
    notification = repository.get_notification(initial_notification_id)
    notification.update({
        "notification_id": notification_id,
        "producer_operation_id": producer_operation_id,
        "generation": 2,
        "revision": 1,
        "desired_status_revision": 1,
        "body": body,
        "message_id": None,
        "state": "pending",
        "send_attempts_started": 0,
        "attempt_revision": 0,
        "attempt_clarification_binding": None,
        "in_flight_attempt_id": None,
        "attempt_expires_at": None,
        "delivered_at": None,
        "failed_at": None,
        "last_error": None,
        "terminal_failure": None,
        "retry_not_before": None,
    })
    client.collection(NOTIFICATIONS).document(notification_id).set(notification)
    return client, repository, notification_id, question_path


def test_later_clarification_generation_uses_its_own_producer_and_payload_scope(firestore_fake):
    _client, repository, notification_id, question_path = _prepare_later_generation_clarification(
        firestore_fake,
    )
    telegram = _Telegram()
    publisher = TelegramNotificationPublisher(repository, telegram, clock=lambda: NOW)

    assert _run(publisher.publish(notification_id)) == "delivered"
    notification = repository.get_notification(notification_id)
    assert telegram.sent == [(910, "Which account should receive the updated request?", 5)]
    assert notification["question_delivery_evidence"]["generation"] == 2
    assert notification["question_delivery_evidence"]["question_ref"] == question_path
    binding = notification["attempt_clarification_binding"]["question_binding"]
    assert binding["producer_operation_id"] == "answer-operation-2"
    assert binding["question_payload_ref"].endswith(
        "/operations/answer-operation-2/routing_checkpoints/intent",
    )


def test_later_clarification_generation_rejects_mismatched_producer_payload_scope(firestore_fake):
    _client, repository, notification_id, _question_path = _prepare_later_generation_clarification(
        firestore_fake, corrupt_scope=True,
    )
    telegram = _Telegram()
    publisher = TelegramNotificationPublisher(repository, telegram, clock=lambda: NOW)

    with pytest.raises(ValueError, match="payload reference"):
        _run(publisher.publish(notification_id))
    assert telegram.sent == []
    notification = repository.get_notification(notification_id)
    assert notification["send_attempts_started"] == 0
    assert notification.get("attempt_clarification_binding") is None


def test_t011_clarification_delivery_accepts_negative_group_chat_id(firestore_fake):
    import hashlib

    chat_id = -10042
    from services.connectors.telegram.repository._common import NOTIFICATIONS, SESSIONS

    client, repository, accepted, pending = _publish_t011_clarification(firestore_fake)
    notification_id = "tgclarif-" + hashlib.sha256(
        f"{pending.clarification_id}:1".encode("utf-8")
    ).hexdigest()
    context_ref = client.collection(SESSIONS).document(accepted.context_id)
    context = context_ref.get().to_dict()
    context["chat_id"] = chat_id
    context_ref.set(context)
    notification_ref = client.collection(NOTIFICATIONS).document(notification_id)
    notification = notification_ref.get().to_dict()
    notification["chat_id"] = chat_id
    notification_ref.set(notification)
    telegram = _Telegram()
    publisher = TelegramNotificationPublisher(repository, telegram, clock=lambda: NOW)

    assert _run(publisher.publish(notification_id)) == "delivered"
    assert telegram.sent == [(chat_id, "Which destination should I use?", 5)]
    evidence = repository.get_notification(notification_id)["question_delivery_evidence"]
    assert evidence["chat_id"] == chat_id
    assert evidence["message_id"] == 901


def _preview_notification_row(
    repo, *, notification_id, exhausted=False, seed_notification=True,
    part_notification_id=None,
):
    import hashlib

    row = repo.get_notification(notification_id)
    context_ref = repo.client.collection("telegram_sessions").document(row["context_id"])
    context = context_ref.get().to_dict()
    draft_id = context["active_draft_id"]
    draft_ref = context_ref.collection("drafts").document(draft_id)
    draft = draft_ref.get().to_dict()
    source_id = 126
    part_notification_id = part_notification_id or notification_id
    body = "verified transcript"
    body_digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
    transcript_digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
    context.update({"chat_id": 910, "thread_id": 5})
    draft.update({"state": "collecting", "audio_preview_version": 1,
                  "dialog_number": 4, "ordered_message_ids": [125, source_id]})
    source = {
        "message_id": source_id, "input_epoch": 1, "transcription_state": "completed",
        "transcription_digest": transcript_digest,
        "transcription_byte_length": len(body.encode("utf-8")),
        "latest_input_message_id": 158,
        "transcription_response_manifest": {
            "context_id": row["context_id"], "draft_id": draft_id,
            "source_id": source_id, "input_epoch": 1,
            "transcript_sha256": transcript_digest,
            "transcript_byte_length": len(body.encode("utf-8")),
            "accepted_audio_message_id": 158,
            "original_time_label": "2026-10-22T00:00:00Z",
            "parts": [{
                "part_number": 1, "notification_id": part_notification_id,
                "body_sha256": body_digest,
            }],
        },
    }
    context_ref.set(context)
    draft_ref.set(draft)
    draft_ref.collection("messages").document(str(source_id)).set(source)
    row.update({
        "kind": "audio_preview", "preview_part": True,
        "context_id": row["context_id"], "draft_id": draft_id,
        "source_id": source_id, "input_epoch": 1, "part_number": 1,
        "preview_position": 2, "preview_reply_to_message_id": 158,
        "preview_fallback_prefix": (
            "Dialog #4 · Voice #126 · 2026-10-22T00:00:00Z · Reply unavailable · "
            "Position in this preview: 2"
        ),
        "body": body, "body_sha256": body_digest,
        "chat_id": 910, "thread_id": 5, "dialog_number": 4,
        "state": "delivery_unknown" if exhausted else "pending",
        "message_id": None, "send_attempts_started": 3 if exhausted else 0,
        "in_flight_attempt_id": None, "attempt_expires_at": None,
        "retry_not_before": None, "unknown_send_outcome": exhausted,
        "preview_reply_target_missing": False,
    })
    if seed_notification:
        repo.client.collection("notification_outbox").document(notification_id).set(row)
    return row


def test_audio_preview_confirmed_missing_reply_uses_bounded_fallback_on_next_attempt(
    firestore_fake,
):
    client = firestore_fake.client_class()
    repo = TelegramRepository(client)
    accepted = _accepted(repo)
    _preview_notification_row(repo, notification_id=accepted.notification_id)
    clock = _Clock()

    class MissingReplyThenSuccess(_Telegram):
        async def send_message(self, chat_id, text, *, message_thread_id=None,
                               reply_markup=None, presentation=None,
                               reply_to_message_id=None):
            self.sent.append((chat_id, text, message_thread_id, reply_to_message_id))
            if len(self.sent) == 1:
                raise TelegramAPIError("reply_target_missing")
            return {"message_id": 991}

    telegram = MissingReplyThenSuccess()
    publisher = TelegramNotificationPublisher(repo, telegram, clock=clock)
    assert _run(publisher.publish_audio_preview_part(accepted.notification_id)) == "delivered"
    assert telegram.sent == [
        (910, "verified transcript", 5, 158),
        (910, "Dialog #4 · Voice #126 · 2026-10-22T00:00:00Z · Reply unavailable · "
         "Position in this preview: 2\n\nverified transcript", 5, None),
    ]
    row = repo.get_notification(accepted.notification_id)
    assert row["message_id"] == 991
    assert row["send_attempts_started"] == 2
    assert row["preview_reply_target_missing"] is True
    assert row["last_outcome"] == "sent"


def test_audio_preview_part_creation_uses_recovered_carrier_and_freezes_position(
    firestore_fake,
):
    client = firestore_fake.client_class()
    repo = TelegramRepository(client)
    accepted = _accepted(repo)
    row = _preview_notification_row(
        repo, notification_id=accepted.notification_id, seed_notification=False,
        part_notification_id="tgaudiopreview-test-part",
    )
    created = repo.create_audio_preview_part_notification(
        context_id=row["context_id"], draft_id=row["draft_id"],
        source_id=row["source_id"], input_epoch=row["input_epoch"],
        notification_id="tgaudiopreview-test-part", body=row["body"],
        part_number=row["part_number"], preview_position=row["preview_position"], now=NOW,
    )
    assert created["preview_reply_to_message_id"] == 158
    assert created["source_id"] == 126
    assert "Voice #126" in created["preview_fallback_prefix"]
    assert "Position in this preview: 2" in created["preview_fallback_prefix"]
    outbox = client.collection("task_outbox").document(created["delivery_outbox_id"]).get().to_dict()
    assert outbox["target_kind"] == "telegram_dispatch"
    assert outbox["notification_id"] == "tgaudiopreview-test-part"

    draft_ref = client.collection("telegram_sessions").document(row["context_id"]).collection(
        "drafts",
    ).document(row["draft_id"])
    draft = draft_ref.get().to_dict()
    draft["ordered_message_ids"] = [124, 125, 126]
    draft_ref.set(draft)
    replay = repo.create_audio_preview_part_notification(
        context_id=row["context_id"], draft_id=row["draft_id"],
        source_id=row["source_id"], input_epoch=row["input_epoch"],
        notification_id="tgaudiopreview-test-part", body=row["body"],
        part_number=row["part_number"], preview_position=3, now=NOW + timedelta(seconds=1),
    )
    assert replay["preview_position"] == 2
    assert replay["preview_fallback_prefix"] == created["preview_fallback_prefix"]


def test_audio_preview_retry_action_is_exact_idempotent_and_separate_from_initial_budget(
    firestore_fake,
):
    client = firestore_fake.client_class()
    repo = TelegramRepository(client)
    accepted = _accepted(repo)
    row = _preview_notification_row(
        repo, notification_id=accepted.notification_id, exhausted=True,
    )
    action = repo.reserve_audio_preview_retry_action(
        action_id="retry-token-1", context_id=row["context_id"],
        draft_id=row["draft_id"], notification_ids=[accepted.notification_id], now=NOW,
    )
    replay = repo.reserve_audio_preview_retry_action(
        action_id="retry-token-1", context_id=row["context_id"],
        draft_id=row["draft_id"], notification_ids=[accepted.notification_id], now=NOW,
    )
    assert action["notification_ids"] == replay["notification_ids"]
    assert replay["replayed"] is True

    class UnknownTelegram(_Telegram):
        async def send_message(self, chat_id, text, *, message_thread_id=None,
                               reply_markup=None, presentation=None,
                               reply_to_message_id=None):
            self.sent.append((chat_id, text, message_thread_id, reply_to_message_id))
            raise TelegramAPIError("timeout")

    clock = _Clock()
    telegram = UnknownTelegram()
    publisher = TelegramNotificationPublisher(repo, telegram, clock=clock)
    assert _run(publisher.publish_audio_preview_part(
        accepted.notification_id, retry_action_id="stale-token",
    )) == "stale_retry_action"
    for _ in range(3):
        assert _run(publisher.publish_audio_preview_part(
            accepted.notification_id, retry_action_id="retry-token-1",
        )) in {"retry", "delivery_unknown"}
        row = repo.get_notification(accepted.notification_id)
        retry_at = row.get("retry_not_before")
        if retry_at is not None and retry_at > clock.now:
            clock.now = retry_at
    row = repo.get_notification(accepted.notification_id)
    assert row["send_attempts_started"] == 3
    round_ref = repo.client.collection("notification_outbox").document(
        accepted.notification_id,
    ).collection("preview_delivery_rounds").document(
        __import__("hashlib").sha256(b"retry-token-1").hexdigest(),
    )
    assert round_ref.get().to_dict()["attempts_started"] == 3
    attempts = len(telegram.sent)
    assert _run(publisher.publish(accepted.notification_id)) == "delivery_unknown"
    assert len(telegram.sent) == attempts
    newer = repo.reserve_audio_preview_retry_action(
        action_id="retry-token-2", context_id=row["context_id"],
        draft_id=row["draft_id"], notification_ids=[accepted.notification_id], now=clock.now,
    )
    assert newer["notification_ids"] == [accepted.notification_id]


def test_audio_preview_retry_action_preserves_final_rate_limit_deadline(firestore_fake):
    client = firestore_fake.client_class()
    repo = TelegramRepository(client)
    accepted = _accepted(repo)
    row = _preview_notification_row(repo, notification_id=accepted.notification_id, exhausted=True)
    deadline = NOW + timedelta(seconds=19)
    row["retry_not_before"] = deadline
    client.collection("notification_outbox").document(accepted.notification_id).set(row)
    repo.reserve_audio_preview_retry_action(
        action_id="retry-rate-limit", context_id=row["context_id"],
        draft_id=row["draft_id"], notification_ids=[accepted.notification_id], now=NOW,
    )

    class SuccessTelegram(_Telegram):
        async def send_message(self, chat_id, text, *, message_thread_id=None,
                               reply_markup=None, presentation=None,
                               reply_to_message_id=None):
            self.sent.append((chat_id, text, message_thread_id, reply_to_message_id))
            return {"message_id": 991}

    clock = _Clock()
    telegram = SuccessTelegram()
    publisher = TelegramNotificationPublisher(repo, telegram, clock=clock)
    assert _run(publisher.publish_audio_preview_part(
        accepted.notification_id, retry_action_id="retry-rate-limit",
    )) == "busy"
    assert telegram.sent == []
    assert repo.get_notification(accepted.notification_id)["retry_not_before"] == deadline
    clock.now = deadline
    assert _run(publisher.publish_audio_preview_part(
        accepted.notification_id, retry_action_id="retry-rate-limit",
    )) == "delivered"
    assert len(telegram.sent) == 1


def test_audio_preview_expired_initial_third_attempt_closes_unknown_and_allows_fresh_action(
    firestore_fake,
):
    client = firestore_fake.client_class()
    repo = TelegramRepository(client)
    accepted = _accepted(repo)
    row = _preview_notification_row(repo, notification_id=accepted.notification_id, exhausted=True)
    row.update({
        "state": "sending", "in_flight_attempt_id": "attempt-third",
        "attempt_expires_at": NOW - timedelta(seconds=1),
        "preview_attempt_evidence": [
            {"attempt_id": "attempt-third", "outcome": "in_flight"},
        ],
    })
    client.collection("notification_outbox").document(accepted.notification_id).set(row)
    closed = repo.reserve_notification_attempt(
        accepted.notification_id, attempt_id="late-delivery", now=NOW,
    )
    assert closed["reserved"] is False and closed["state"] == "delivery_unknown"
    assert closed["in_flight_attempt_id"] is None
    assert closed["attempt_expires_at"] is None
    assert closed["preview_attempt_evidence"] == [
        {"attempt_id": "attempt-third", "outcome": "unknown"},
    ]
    action = repo.reserve_audio_preview_retry_action(
        action_id="fresh-after-abandoned", context_id=row["context_id"],
        draft_id=row["draft_id"], notification_ids=[accepted.notification_id], now=NOW,
    )
    assert action["notification_ids"] == [accepted.notification_id]


def test_audio_preview_expired_manual_third_attempt_closes_its_round_for_fresh_action(
    firestore_fake,
):
    import hashlib

    client = firestore_fake.client_class()
    repo = TelegramRepository(client)
    accepted = _accepted(repo)
    row = _preview_notification_row(repo, notification_id=accepted.notification_id, exhausted=True)
    repo.reserve_audio_preview_retry_action(
        action_id="expired-action", context_id=row["context_id"],
        draft_id=row["draft_id"], notification_ids=[accepted.notification_id], now=NOW,
    )
    action_digest = hashlib.sha256(b"expired-action").hexdigest()
    notification_ref = client.collection("notification_outbox").document(accepted.notification_id)
    row = notification_ref.get().to_dict()
    row.update({
        "state": "sending", "preview_current_retry_action_id": "expired-action",
        "in_flight_attempt_id": "manual-attempt-third",
        "attempt_expires_at": NOW - timedelta(seconds=1),
    })
    notification_ref.set(row)
    round_ref = notification_ref.collection("preview_delivery_rounds").document(action_digest)
    round_ref.set({
        "action_id": "expired-action", "attempts_started": 3,
        "in_flight_attempt_id": "manual-attempt-third",
        "attempt_expires_at": NOW - timedelta(seconds=1),
        "attempt_evidence": [
            {"attempt_id": "manual-attempt-third", "outcome": "in_flight"},
        ],
    })

    closed = repo.reserve_notification_attempt(
        accepted.notification_id, attempt_id="late-manual-work", now=NOW,
        retry_action_id="expired-action",
    )
    assert closed["reserved"] is False and closed["state"] == "delivery_unknown"
    assert closed["in_flight_attempt_id"] is None
    assert round_ref.get().to_dict()["in_flight_attempt_id"] is None
    assert round_ref.get().to_dict()["attempt_evidence"] == [
        {"attempt_id": "manual-attempt-third", "outcome": "unknown"},
    ]
    newer = repo.reserve_audio_preview_retry_action(
        action_id="after-expired-action", context_id=row["context_id"],
        draft_id=row["draft_id"], notification_ids=[accepted.notification_id], now=NOW,
    )
    assert newer["notification_ids"] == [accepted.notification_id]


def test_audio_preview_missing_target_on_third_attempt_uses_fallback_in_fresh_round(
    firestore_fake,
):
    client = firestore_fake.client_class()
    repo = TelegramRepository(client)
    accepted = _accepted(repo)
    row = _preview_notification_row(repo, notification_id=accepted.notification_id)
    row.update({"send_attempts_started": 2, "state": "retry"})
    client.collection("notification_outbox").document(accepted.notification_id).set(row)

    class MissingTarget(_Telegram):
        async def send_message(self, chat_id, text, *, message_thread_id=None,
                               reply_markup=None, presentation=None,
                               reply_to_message_id=None):
            self.sent.append((chat_id, text, message_thread_id, reply_to_message_id))
            raise TelegramAPIError("reply_target_missing")

    clock = _Clock()
    missing = MissingTarget()
    publisher = TelegramNotificationPublisher(repo, missing, clock=clock)
    assert _run(publisher.publish_audio_preview_part(accepted.notification_id)) == "failed"
    failed = repo.get_notification(accepted.notification_id)
    assert failed["send_attempts_started"] == 3
    assert failed["preview_reply_target_missing"] is True
    assert missing.sent[0][-1] == 158

    action = repo.reserve_audio_preview_retry_action(
        action_id="fallback-round", context_id=row["context_id"],
        draft_id=row["draft_id"], notification_ids=[accepted.notification_id], now=clock.now,
    )
    assert action["notification_ids"] == [accepted.notification_id]

    class Success(_Telegram):
        async def send_message(self, chat_id, text, *, message_thread_id=None,
                               reply_markup=None, presentation=None,
                               reply_to_message_id=None):
            self.sent.append((chat_id, text, message_thread_id, reply_to_message_id))
            return {"message_id": 992}

    success = Success()
    publisher = TelegramNotificationPublisher(repo, success, clock=clock)
    assert _run(publisher.publish_audio_preview_part(
        accepted.notification_id, retry_action_id="fallback-round",
    )) == "delivered"
    assert success.sent[0][-1] is None
    assert "Reply unavailable" in success.sent[0][1]
    assert "Position in this preview: 2" in success.sent[0][1]


def test_audio_preview_early_rejection_closes_initial_round_for_fresh_action(firestore_fake):
    client = firestore_fake.client_class()
    repo = TelegramRepository(client)
    accepted = _accepted(repo)
    row = _preview_notification_row(repo, notification_id=accepted.notification_id)

    class Rejected(_Telegram):
        async def send_message(self, chat_id, text, *, message_thread_id=None,
                               reply_markup=None, presentation=None,
                               reply_to_message_id=None):
            self.sent.append((chat_id, text, message_thread_id, reply_to_message_id))
            raise TelegramAPIError("authorization")

    clock = _Clock()
    rejected = Rejected()
    publisher = TelegramNotificationPublisher(repo, rejected, clock=clock)
    assert _run(publisher.publish_audio_preview_part(accepted.notification_id)) == "failed"
    failed = repo.get_notification(accepted.notification_id)
    assert failed["send_attempts_started"] == 1
    assert failed["last_outcome"] == "rejected"
    action = repo.reserve_audio_preview_retry_action(
        action_id="fresh-after-rejection", context_id=row["context_id"],
        draft_id=row["draft_id"], notification_ids=[accepted.notification_id], now=clock.now,
    )
    assert action["notification_ids"] == [accepted.notification_id]

    class Unknown(_Telegram):
        async def send_message(self, chat_id, text, *, message_thread_id=None,
                               reply_markup=None, presentation=None,
                               reply_to_message_id=None):
            self.sent.append((chat_id, text, message_thread_id, reply_to_message_id))
            raise TelegramAPIError("timeout")

    unknown = Unknown()
    publisher = TelegramNotificationPublisher(repo, unknown, clock=clock)
    for _ in range(3):
        assert _run(publisher.publish_audio_preview_part(
            accepted.notification_id, retry_action_id="fresh-after-rejection",
        )) in {"retry", "delivery_unknown"}
        retry_at = repo.get_notification(accepted.notification_id).get("retry_not_before")
        if retry_at is not None and retry_at > clock.now:
            clock.now = retry_at
    second_action = repo.reserve_audio_preview_retry_action(
        action_id="fresh-after-manual-exhaustion", context_id=row["context_id"],
        draft_id=row["draft_id"], notification_ids=[accepted.notification_id], now=clock.now,
    )
    assert second_action["notification_ids"] == [accepted.notification_id]
    assert repo.get_notification(accepted.notification_id)[
        "preview_initial_round_terminal_outcome"
    ] == "rejected"


def test_retry_action_id_cannot_be_used_for_ordinary_notification_or_settled_without_it(
    firestore_fake,
):
    client = firestore_fake.client_class()
    repo = TelegramRepository(client)
    accepted = _accepted(repo)

    class NoSend(_Telegram):
        async def send_message(self, *args, **kwargs):
            self.sent.append((args, kwargs))
            return {"message_id": 999}

    telegram = NoSend()
    publisher = TelegramNotificationPublisher(repo, telegram, clock=lambda: NOW)
    assert _run(publisher.publish_audio_preview_part(
        accepted.notification_id, retry_action_id="forged-action",
    )) == "stale_retry_action"
    assert telegram.sent == []

    row = _preview_notification_row(repo, notification_id=accepted.notification_id, exhausted=True)
    repo.reserve_audio_preview_retry_action(
        action_id="exact-action", context_id=row["context_id"],
        draft_id=row["draft_id"], notification_ids=[accepted.notification_id], now=NOW,
    )
    reservation = repo.reserve_notification_attempt(
        accepted.notification_id, attempt_id="exact-attempt", now=NOW,
        retry_action_id="exact-action",
    )
    assert reservation["reserved"] is True
    unbound = repo.settle_notification_attempt(
        accepted.notification_id, attempt_id="exact-attempt",
        revision=reservation["attempt_revision"], outcome="unknown", now=NOW,
    )
    assert unbound["settled"] is False
    assert repo.get_notification(accepted.notification_id)["in_flight_attempt_id"] == "exact-attempt"
    settled = repo.settle_notification_attempt(
        accepted.notification_id, attempt_id="exact-attempt",
        revision=reservation["attempt_revision"], outcome="unknown", now=NOW,
        retry_action_id="exact-action",
    )
    assert settled["settled"] is True


def test_multi_part_retry_freezes_each_initial_terminal_outcome_independently(firestore_fake):
    import hashlib

    client = firestore_fake.client_class()
    repo = TelegramRepository(client)
    accepted = _accepted(repo)
    first = _preview_notification_row(repo, notification_id=accepted.notification_id)
    first.update({
        "state": "failed", "send_attempts_started": 1, "last_outcome": "rejected",
        "unknown_send_outcome": False,
        "preview_attempt_evidence": [{"attempt_id": "first-reject", "outcome": "rejected"}],
    })
    second_id = "tgaudiopreview-second-part"
    second = dict(first)
    second.update({
        "notification_id": second_id, "part_number": 2,
        "state": "delivery_unknown", "send_attempts_started": 3,
        "last_outcome": "unknown", "unknown_send_outcome": True,
        "preview_attempt_evidence": [{"attempt_id": "third-unknown", "outcome": "unknown"}],
    })
    client.collection("notification_outbox").document(accepted.notification_id).set(first)
    client.collection("notification_outbox").document(second_id).set(second)
    source_ref = client.collection("telegram_sessions").document(first["context_id"]).collection(
        "drafts",
    ).document(first["draft_id"]).collection("messages").document("126")
    source = source_ref.get().to_dict()
    source["transcription_response_manifest"]["parts"] = [
        {"part_number": 1, "notification_id": accepted.notification_id,
         "body_sha256": hashlib.sha256(b"verified transcript").hexdigest()},
        {"part_number": 2, "notification_id": second_id,
         "body_sha256": hashlib.sha256(b"verified transcript").hexdigest()},
    ]
    source_ref.set(source)

    action = repo.reserve_audio_preview_retry_action(
        action_id="multi-part-action", context_id=first["context_id"],
        draft_id=first["draft_id"],
        notification_ids=[accepted.notification_id, second_id], now=NOW,
    )
    assert action["notification_ids"] == [accepted.notification_id, second_id]
    first_after = repo.get_notification(accepted.notification_id)
    second_after = repo.get_notification(second_id)
    assert first_after["preview_initial_round_terminal_outcome"] == "rejected"
    assert second_after["preview_initial_round_terminal_outcome"] == "unknown"

    first_after.update({"state": "delivery_unknown", "last_outcome": "unknown"})
    client.collection("notification_outbox").document(accepted.notification_id).set(first_after)
    round_ref = client.collection("notification_outbox").document(
        accepted.notification_id,
    ).collection("preview_delivery_rounds").document(
        hashlib.sha256(b"multi-part-action").hexdigest(),
    )
    round_ref.set({"action_id": "multi-part-action", "attempts_started": 3,
                   "last_outcome": "unknown", "in_flight_attempt_id": None})
    next_action = repo.reserve_audio_preview_retry_action(
        action_id="multi-part-next", context_id=first["context_id"],
        draft_id=first["draft_id"], notification_ids=[accepted.notification_id], now=NOW,
    )
    assert next_action["notification_ids"] == [accepted.notification_id]
    assert repo.get_notification(accepted.notification_id)[
        "preview_initial_round_terminal_outcome"
    ] == "rejected"

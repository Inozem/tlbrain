"""Webhook and protected-dispatch contracts for addressed audio recovery.

The system composer comes from T021's integration tests so these contracts use
the real Telegram intake, Firestore repositories, notification publisher, and
authenticated app routes. Provider APIs remain behind deterministic fakes.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from threading import Barrier
from typing import Any

import pytest

from tests.services.connectors.telegram.test_audio_preview import (
    _PreviewSystem,
    _accepted_draft,
    _forward,
    _queue_transcript,
)


USER_ID = 7
TELEGRAM_BOT_ID = 900
CHAT_ID = 77
THREAD_ID = 5
NOW_TIMESTAMP = 1_793_000_000


def _system(firestore_fake, sdk_fakes, monkeypatch) -> _PreviewSystem:
    return _PreviewSystem(
        firestore_fake=firestore_fake,
        sdk_fakes=sdk_fakes,
        monkeypatch=monkeypatch,
    )


def _script_telegram_http(system: _PreviewSystem, script) -> None:
    """Wrap the composed client's existing MockTransport after setup traffic."""
    import httpx

    client = system.notification_publisher.client
    current_http = client._http
    base_handler = current_http._transport.handler

    def dispatch(request):
        response = script(request)
        return response if response is not None else base_handler(request)

    client._http = httpx.AsyncClient(transport=httpx.MockTransport(dispatch))


def _drain_new_durable_work(
    system: _PreviewSystem, app, start_index: int, *, allow_delivery_pending: bool = False,
) -> None:
    """Dispatch only recovery work newly published by the exercised action."""
    cursor = start_index
    stop_at = start_index + 64
    while cursor < len(system.tasks) and cursor < stop_at:
        task = system.tasks[cursor]
        cursor += 1
        body = task.get("body") if isinstance(task, dict) else None
        if (not isinstance(body, dict)
                or body.get("target_kind") != "telegram_dispatch"
                or not isinstance(body.get("outbox_id"), str)):
            continue
        outbox_id = body["outbox_id"]
        if outbox_id.startswith("tgaudiocheck"):
            continue
        record = system._get_outbox_record(system.db, outbox_id)
        if record is None:
            continue
        if record.notification_id is not None:
            response = system.deliver(outbox_id, app)
            if allow_delivery_pending and response.status_code == 503:
                continue
        else:
            response = asyncio.run(system.post(
                app, "/internal/dispatch", system._record_payload(outbox_id),
            ))
        assert response.status_code == 200, response.text
    if cursor >= stop_at and cursor < len(system.tasks):
        remaining = system.tasks[cursor:]
        immediate = [
            task for task in remaining
            if isinstance(task, dict)
            and isinstance(task.get("body"), dict)
            and task["body"].get("target_kind") == "telegram_dispatch"
            and isinstance(task["body"].get("outbox_id"), str)
            and not task["body"]["outbox_id"].startswith("tgaudiocheck")
        ]
        assert not immediate, "bounded drainage left immediate recovery work unprocessed"


def _recovery_app(system: _PreviewSystem, *, default_runtime: bool = False):
    """Use the default T028 runtime when selected, otherwise T021's injected worker."""
    return (system.add_default_runtime_app() if default_runtime
            else system.add_worker_app())


def _accept_mixed_sources(system: _PreviewSystem, app) -> tuple[str, str]:
    """Accept A/B/C at one timestamp; B is the source being recovered."""
    updates = (
        _forward(101, 1101, kind="text", text="A", date=NOW_TIMESTAMP),
        _forward(102, 1102, kind="audio", file_id="carrier-B", date=NOW_TIMESTAMP),
        _forward(103, 1103, kind="text", text="C", date=NOW_TIMESTAMP),
    )
    for update in updates:
        response = system.webhook(app, update)
        assert response.status_code == 200, response.text
    context_id, draft_id = _accepted_draft(system, [101, 102, 103])
    system.drain_deliveries()
    sources = system.repository.list_messages(context_id, draft_id)
    assert [row["message_id"] for row in sources] == [101, 102, 103]
    assert [row["message_id"] for row in sources if row.get("audio_file_id")] == [102]
    return context_id, draft_id


def _accept_two_waiting_voices(system: _PreviewSystem, app) -> tuple[str, str]:
    for message_id in (101, 102):
        response = system.webhook(app, _forward(
            message_id, 1100 + message_id, kind="audio",
            file_id=f"carrier-{message_id}", date=NOW_TIMESTAMP,
        ))
        assert response.status_code == 200, response.text
    context_id, draft_id = _accepted_draft(system, [101, 102])
    system.drain_deliveries()
    rows = system.repository.list_messages(context_id, draft_id)
    assert [row["original_date"] for row in rows] == [
        datetime.fromtimestamp(NOW_TIMESTAMP - 60, tz=timezone.utc),
    ] * 2
    return context_id, draft_id


def _expire_started_input(
    system: _PreviewSystem, app, context_id: str, draft_id: str, source_id: int = 102,
    *, allow_delivery_pending: bool = False,
) -> tuple[Any, dict[str, Any]]:
    """Expire the source's real lease and deliver its canonical named check."""
    lease = system.repository.claim_audio_source_work(
        context_id, draft_id, source_id, 1,
        owner="test-stopped-owner", now=system.clock(),
    )
    assert lease is not None, "test must hold the same source lease as a stopped worker"
    system.publisher.publish(lease.lease_check_outbox_id)
    assert system.repository.mark_audio_input_started(lease, now=system.clock())

    source = next(row for row in system.repository.list_messages(context_id, draft_id)
                  if row["message_id"] == source_id)
    input_started_at = source.get("input_started_at")
    assert input_started_at == system.clock(), (
        "the expiry check must distinguish a real input start from a lease-only crash"
    )

    system.clock.advance(3_600)
    check = system._record_payload(lease.lease_check_outbox_id)
    task_start = len(system.tasks)
    response = asyncio.run(system.post(app, "/internal/dispatch", check))
    assert response.status_code == 200, response.text
    replay = asyncio.run(system.post(app, "/internal/dispatch", check))
    assert replay.status_code == 200, replay.text
    _drain_new_durable_work(
        system, app, task_start, allow_delivery_pending=allow_delivery_pending,
    )
    return lease, check


def _send_message_for_source(system: _PreviewSystem, source_id: int) -> tuple[dict[str, Any], int]:
    matches = [
        (index, payload)
        for index, (method, payload) in enumerate(system.sent)
        if method == "sendMessage"
        and payload.get("reply_parameters", {}).get("message_id") == source_id
    ]
    assert len(matches) == 1, "one addressed recovery request must be visibly sent as a reply"
    index, payload = matches[0]
    return payload, 8000 + index + 1


def _assert_recovered_carrier(
    system: _PreviewSystem, context_id: str, draft_id: str, *,
    carrier_message_id: int, file_id: str, sent_at: int,
    ordered_ids: tuple[int, ...] = (101, 102, 103),
    logical_source_id: int = 102,
) -> dict[str, Any]:
    rows = system.repository.list_messages(context_id, draft_id)
    assert [row["message_id"] for row in rows] == list(ordered_ids)
    assert len(rows) == len(ordered_ids)
    source = next(row for row in rows if row["message_id"] == logical_source_id)
    draft = system.repository.get_draft(context_id, draft_id)
    assert draft is not None
    assert draft.get("ordered_message_ids") == list(ordered_ids)
    assert source.get("message_id") == logical_source_id
    assert source.get("original_order_key") == logical_source_id
    assert source.get("source_user_id") == 44
    assert source.get("input_epoch") == 2
    assert source.get("telegram_sent_at") == datetime.fromtimestamp(NOW_TIMESTAMP, tz=timezone.utc)
    assert source.get("original_date") == datetime.fromtimestamp(
        NOW_TIMESTAMP - 60, tz=timezone.utc,
    )
    assert source.get("latest_input_message_id") == carrier_message_id
    assert source.get("latest_input_file_id") == file_id
    # The fixture proves supplied identity through accepted/conflicting replies;
    # the persistent source contract does not expose a latest unique-ID field.
    assert source.get("latest_input_sent_at") == datetime.fromtimestamp(sent_at, tz=timezone.utc)
    return source


def _button_data(payload: dict[str, Any], expected_label: str) -> str:
    keyboard = payload.get("reply_markup", {}).get("inline_keyboard")
    assert isinstance(keyboard, list), "the visible request must include its action keyboard"
    buttons = [button for row in keyboard if isinstance(row, list) for button in row
               if isinstance(button, dict) and button.get("text") == expected_label]
    assert len(buttons) == 1, f"the request must expose exactly one {expected_label!r} button"
    callback_data = buttons[0].get("callback_data")
    assert isinstance(callback_data, str) and callback_data and len(callback_data.encode()) <= 64
    return callback_data


def _callback(
    *, callback_id: str, update_id: int, data: str, message_id: int,
    user_id: int = USER_ID, chat_id: int = CHAT_ID, thread_id: int | None = THREAD_ID,
    message: dict[str, Any] | None = None,
) -> dict[str, Any]:
    prompt = message or {
        "message_id": message_id,
        "date": NOW_TIMESTAMP + 3_600,
        "chat": {"id": chat_id, "type": "private"},
        "message_thread_id": thread_id,
    }
    return {
        "update_id": update_id,
        "callback_query": {
            "id": callback_id,
            "from": {"id": user_id},
            "message": prompt,
            "data": data,
        },
    }


@pytest.mark.offline
def test_named_expiry_check_sends_one_addressed_request_for_the_started_middle_voice(
    firestore_fake, sdk_fakes, monkeypatch,
):
    """Recovery is driven by the recorded input start, with no new Telegram update."""
    system = _system(firestore_fake, sdk_fakes, monkeypatch)
    app = _recovery_app(system)
    context_id, draft_id = _accept_mixed_sources(system, app)
    lease, check = _expire_started_input(system, app, context_id, draft_id)

    assert check["outbox_id"] == lease.lease_check_outbox_id
    assert check["context_id"] == context_id
    assert not [event for event in sdk_fakes.trace
                if event.get("boundary") == "gemini"
                and event.get("operation") == "generate_content"]
    source_rows = system.repository.list_messages(context_id, draft_id)
    assert [row["message_id"] for row in source_rows] == [101, 102, 103]
    source_b = next(row for row in source_rows if row["message_id"] == 102)
    assert source_b.get("audio_input_state") == "awaiting_resend"

    prompt, _prompt_message_id = _send_message_for_source(system, 102)
    expected_original_time = source_b["original_date"].strftime("%H:%M")
    assert "Resend audio" in prompt.get("text", "")
    assert expected_original_time in prompt.get("text", "")
    assert "dialog #1" in prompt.get("text", "").lower()
    assert _button_data(prompt, "Resend audio")
    assert "original telegram message may no longer be available" not in prompt.get("text", "").lower()
    request_rows = [snapshot.to_dict() for snapshot in system.db.collection(
        "telegram_audio_recovery_requests",
    ).stream()]
    request = next(row for row in request_rows if row.get("source_id") == 102)
    assert request.get("draft_id") == draft_id and request.get("input_epoch") == 1
    assert "forward_stage" not in request
    assert request.get("source_binding", {}).get("chat_id") == CHAT_ID
    assert request.get("source_binding", {}).get("thread_id") == THREAD_ID
    assert request.get("source_binding", {}).get("reply_to_message_id") == 102
    notification = system.repository.get_notification(request["notification_id"])
    assert notification.get("draft_id") == draft_id


@pytest.mark.offline
def test_missing_native_reply_falls_back_immediately_with_bounded_ledger(
    firestore_fake, sdk_fakes, monkeypatch,
):
    """A definitive missing source reply immediately retries the saved fallback."""
    import httpx
    import json

    system = _system(firestore_fake, sdk_fakes, monkeypatch)
    app = _recovery_app(system)
    context_id, draft_id = _accept_mixed_sources(system, app)
    requests: list[dict[str, Any]] = []

    def telegram_script(request):
        if request.url.path.endswith("/sendMessage"):
            payload = json.loads(request.content)
            has_resend_button = any(
                button.get("text") == "Resend audio"
                for row in payload.get("reply_markup", {}).get("inline_keyboard", [])
                for button in row if isinstance(button, dict)
            )
            if "reply_parameters" in payload and has_resend_button:
                requests.append(payload)
                if len(requests) == 1:
                    return httpx.Response(400, json={
                        "ok": False, "error_code": 400,
                        "description": "Bad Request: replied message not found",
                    })
        return None

    _script_telegram_http(system, telegram_script)
    _expire_started_input(system, app, context_id, draft_id)
    assert len(requests) == 1
    assert requests[0]["reply_parameters"]["message_id"] == 102
    def has_resend_button(payload):
        return any(
            button.get("text") == "Resend audio"
            for row in payload.get("reply_markup", {}).get("inline_keyboard", [])
            for button in row if isinstance(button, dict)
        )

    fallback_sends = [payload for method, payload in system.sent
                      if method == "sendMessage" and has_resend_button(payload)]
    assert len(fallback_sends) == 1
    assert "original message is unavailable" in fallback_sends[0]["text"].lower()
    assert "position 2 of 3" in fallback_sends[0]["text"].lower()
    assert "reply_parameters" not in fallback_sends[0]
    assert _button_data(fallback_sends[0], "Resend audio")
    request_row = next(row for row in (snapshot.to_dict() for snapshot in
                       system.db.collection("telegram_audio_recovery_requests").stream())
                       if row.get("source_id") == 102)
    notification = system.repository.get_notification(request_row["notification_id"])
    assert notification.get("recovery_reply_target_missing") is True
    assert notification.get("state") == "delivered"


@pytest.mark.offline
def test_expired_lease_before_input_start_requeues_one_first_download(
    firestore_fake, sdk_fakes, monkeypatch,
):
    """A lease-only crash repeats the same epoch's first download without prompting."""
    system = _system(firestore_fake, sdk_fakes, monkeypatch)
    app = _recovery_app(system, default_runtime=True)
    context_id, draft_id = _accept_mixed_sources(system, app)
    lease = system.repository.claim_audio_source_work(
        context_id, draft_id, 102, 1, owner="stopped-before-input", now=system.clock(),
    )
    assert lease is not None
    system.publisher.publish(lease.lease_check_outbox_id)
    from services.connectors.telegram.repository._audio_preview import audio_source_operation_id
    retry_store = system.repository.audio_source_retry_store(lease)
    reserved = retry_store.reserve_attempt(
        operation_id=audio_source_operation_id(context_id, draft_id, 102, 1),
        stage_key="transcribe", owner=lease.owner, fence=lease.fence,
        attempt_id="stopped-before-input-attempt", now=system.clock(),
    )
    assert reserved is not None and reserved.in_flight_attempt_id == "stopped-before-input-attempt"
    source_before = next(row for row in system.repository.list_messages(context_id, draft_id)
                         if row.get("message_id") == 102)
    assert source_before.get("input_started_at") is None

    system.clock.advance(lease.rpc_deadline_at.timestamp() - system.clock().timestamp() + 1)
    _queue_transcript(sdk_fakes, "recovered B")
    task_start = len(system.tasks)
    check = system._record_payload(lease.lease_check_outbox_id)
    response = asyncio.run(system.post(app, "/internal/dispatch", check))
    assert response.status_code == 200, response.text
    replay = asyncio.run(system.post(app, "/internal/dispatch", check))
    assert replay.status_code == 200, replay.text
    _drain_new_durable_work(system, app, task_start)

    source = next(row for row in system.repository.list_messages(context_id, draft_id)
                  if row.get("message_id") == 102)
    assert source.get("audio_input_state") == "transcribed"
    assert source.get("transcription_text") == "recovered B"
    assert len([request for request in system.audio_requests if request[0] == "getFile"]) == 1
    transcript_replies = [payload for method, payload in system.sent
                          if method == "sendMessage"
                          and payload.get("reply_parameters", {}).get("message_id") == 102]
    assert len(transcript_replies) == 1
    assert transcript_replies[0].get("text") == "recovered B"
    assert not any(
        button.get("text") == "Resend audio"
        for payload in transcript_replies
        for row in payload.get("reply_markup", {}).get("inline_keyboard", [])
        for button in row if isinstance(button, dict)
    )


@pytest.mark.offline
def test_lost_restart_enqueue_replays_same_outbox_through_protected_route(
    firestore_fake, sdk_fakes, monkeypatch,
):
    """A lost first-download publication returns 503 and retries its exact outbox."""
    from services.connectors.telegram.app.main import _DurableOutboxPublisher

    system = _system(firestore_fake, sdk_fakes, monkeypatch)
    app = _recovery_app(system)
    context_id, draft_id = _accept_mixed_sources(system, app)
    lease = system.repository.claim_audio_source_work(
        context_id, draft_id, 102, 1, owner="enqueue-recovery-owner", now=system.clock(),
    )
    assert lease is not None
    system.publisher.publish(lease.lease_check_outbox_id)
    system.clock.advance(lease.rpc_deadline_at.timestamp() - system.clock().timestamp() + 1)
    original_publish = _DurableOutboxPublisher.publish
    attempts: list[str] = []

    def lose_first_restart(self, outbox_id):
        if outbox_id.startswith("tgaudiorestart-"):
            attempts.append(outbox_id)
            if len(attempts) == 1:
                raise RuntimeError("synthetic enqueue failure")
        return original_publish(self, outbox_id)

    monkeypatch.setattr(_DurableOutboxPublisher, "publish", lose_first_restart)
    check = system._record_payload(lease.lease_check_outbox_id)
    first = asyncio.run(system.post(app, "/internal/dispatch", check))
    assert first.status_code == 503
    replay = asyncio.run(system.post(app, "/internal/dispatch", check))
    assert replay.status_code == 200, replay.text
    assert len(attempts) == 2 and attempts[0] == attempts[1]

    _queue_transcript(sdk_fakes, "recovered B")
    _drain_new_durable_work(system, app, len(system.tasks) - 1)
    source = next(row for row in system.repository.list_messages(context_id, draft_id)
                  if row.get("message_id") == 102)
    assert source.get("transcription_text") == "recovered B"
    assert len([request for request in system.audio_requests if request[0] == "getFile"]) == 1


@pytest.mark.offline
def test_second_prestart_owner_gets_its_own_restart_after_expiry(
    firestore_fake, sdk_fakes, monkeypatch,
):
    """A prior restart does not mask the next owner's distinct expired fence."""
    system = _system(firestore_fake, sdk_fakes, monkeypatch)
    app = _recovery_app(system)
    context_id, draft_id = _accept_mixed_sources(system, app)
    old = system.repository.claim_audio_source_work(
        context_id, draft_id, 102, 1, owner="first-stopped-owner", now=system.clock(),
    )
    assert old is not None
    system.publisher.publish(old.lease_check_outbox_id)
    system.clock.advance(old.rpc_deadline_at.timestamp() - system.clock().timestamp() + 1)
    first = asyncio.run(system.post(
        app, "/internal/dispatch", system._record_payload(old.lease_check_outbox_id),
    ))
    assert first.status_code == 200, first.text
    first_restart_id = next(
        task["body"]["outbox_id"] for task in reversed(system.tasks)
        if task.get("body", {}).get("outbox_id", "").startswith("tgaudiorestart-")
    )

    second_owner = system.repository.claim_audio_source_work(
        context_id, draft_id, 102, 1, owner="second-stopped-owner", now=system.clock(),
    )
    assert second_owner is not None and second_owner.fence > old.fence
    system.publisher.publish(second_owner.lease_check_outbox_id)
    system.clock.advance(second_owner.rpc_deadline_at.timestamp() - system.clock().timestamp() + 1)
    before_stale = len(system.tasks)
    stale = asyncio.run(system.post(
        app, "/internal/dispatch", system._record_payload(old.lease_check_outbox_id),
    ))
    assert stale.status_code == 200, stale.text
    assert len(system.tasks) == before_stale, "old recovery must not publish a newer owner's work"

    second = asyncio.run(system.post(
        app, "/internal/dispatch",
        system._record_payload(second_owner.lease_check_outbox_id),
    ))
    assert second.status_code == 200, second.text
    restart_ids = [task["body"]["outbox_id"] for task in system.tasks
                   if task.get("body", {}).get("outbox_id", "").startswith("tgaudiorestart-")]
    assert len(set(restart_ids)) == 2
    assert first_restart_id in restart_ids


@pytest.mark.offline
def test_named_check_waits_for_rpc_deadline_and_replays_same_successor(
    firestore_fake, sdk_fakes, monkeypatch,
):
    """The first check never cuts off a protected RPC and reuses its successor ID."""
    system = _system(firestore_fake, sdk_fakes, monkeypatch)
    app = _recovery_app(system)
    context_id, draft_id = _accept_mixed_sources(system, app)
    lease = system.repository.claim_audio_source_work(
        context_id, draft_id, 102, 1, owner="slow-rpc-owner", now=system.clock(),
    )
    assert lease is not None
    system.publisher.publish(lease.lease_check_outbox_id)
    assert system.repository.mark_audio_input_started(lease, now=system.clock())

    system.clock.advance(lease.expires_at.timestamp() - system.clock().timestamp() + 1)
    check = system._record_payload(lease.lease_check_outbox_id)
    first = asyncio.run(system.post(app, "/internal/dispatch", check))
    assert first.status_code == 200, first.text
    latest = system.repository.current_audio_source_lease(
        context_id, draft_id, 102, 1, now=system.clock(),
    )
    assert latest is None  # lease expired; the RPC deadline still protects the source
    pending_checks = [row.to_dict() for row in system.db.collection(
        "telegram_audio_source_checks",
    ).stream()]
    successors = [row for row in pending_checks
                  if row.get("outbox_id") != lease.lease_check_outbox_id
                  and row.get("rpc_deadline_at") == lease.rpc_deadline_at]
    assert len(successors) == 1
    successor_id = successors[0]["outbox_id"]
    successor_record = system._get_outbox_record(system.db, successor_id)
    assert successor_record is not None
    assert successor_record.schedule_at == lease.rpc_deadline_at
    before_replay = len(system.tasks)
    replay = asyncio.run(system.post(app, "/internal/dispatch", check))
    assert replay.status_code == 200, replay.text
    replay_tasks = system.tasks[before_replay:]
    assert all(task.get("body", {}).get("outbox_id") == successor_id for task in replay_tasks)
    assert not [row for method, row in system.sent
                if method == "sendMessage" and row.get("reply_parameters", {}).get(
                    "message_id",
                ) == 102]
    system.clock.advance(lease.rpc_deadline_at.timestamp() - system.clock().timestamp() + 1)
    before_due = len(system.tasks)
    due = asyncio.run(system.post(
        app, "/internal/dispatch", system._record_payload(successor_id),
    ))
    assert due.status_code == 200, due.text
    _drain_new_durable_work(system, app, before_due)
    prompt, _prompt_id = _send_message_for_source(system, 102)
    assert "Resend audio" in prompt.get("text", "")


@pytest.mark.offline
def test_stale_named_check_cannot_release_a_new_source_owner(
    firestore_fake, sdk_fakes, monkeypatch,
):
    """An expired task cannot clear a slot after a newer fence takes ownership."""
    system = _system(firestore_fake, sdk_fakes, monkeypatch)
    app = _recovery_app(system)
    context_id, draft_id = _accept_mixed_sources(system, app)
    old = system.repository.claim_audio_source_work(
        context_id, draft_id, 102, 1, owner="old-owner", now=system.clock(),
    )
    assert old is not None
    system.publisher.publish(old.lease_check_outbox_id)
    system.clock.advance(old.rpc_deadline_at.timestamp() - system.clock().timestamp() + 1)
    current = system.repository.claim_audio_source_work(
        context_id, draft_id, 102, 1, owner="new-owner", now=system.clock(),
    )
    assert current is not None and current.fence > old.fence

    response = asyncio.run(system.post(
        app, "/internal/dispatch", system._record_payload(old.lease_check_outbox_id),
    ))
    assert response.status_code == 200, response.text
    source = next(row for row in system.repository.list_messages(context_id, draft_id)
                  if row.get("message_id") == 102)
    assert source["audio_processing"]["owner"] == "new-owner"
    assert source["audio_processing"]["fence"] == current.fence
    slot = system.db.collection("telegram_audio_processing_slots").document(
        current.slot_id,
    ).get().to_dict()
    assert slot["owner"] == "new-owner" and slot["fence"] == current.fence


@pytest.mark.offline
def test_named_check_short_circuits_a_verified_transcript(
    firestore_fake, sdk_fakes, monkeypatch,
):
    """A valid committed checkpoint prevents recovery after a late lease check."""
    import hashlib

    system = _system(firestore_fake, sdk_fakes, monkeypatch)
    app = _recovery_app(system)
    context_id, draft_id = _accept_mixed_sources(system, app)
    lease = system.repository.claim_audio_source_work(
        context_id, draft_id, 102, 1, owner="transcript-owner", now=system.clock(),
    )
    assert lease is not None
    system.publisher.publish(lease.lease_check_outbox_id)
    assert system.repository.mark_audio_input_started(lease, now=system.clock())
    text = "already checkpointed"
    source_ref = (system.db.collection("telegram_sessions").document(context_id)
                  .collection("drafts").document(draft_id).collection("messages").document("102"))
    source = source_ref.get().to_dict()
    source.update({
        "audio_input_state": "transcribed", "transcription_state": "completed",
        "transcription_text": text,
        "transcription_digest": hashlib.sha256(text.encode()).hexdigest(),
        "transcription_byte_length": len(text.encode()),
    })
    source_ref.set(source)
    system.clock.advance(lease.rpc_deadline_at.timestamp() - system.clock().timestamp() + 1)

    response = asyncio.run(system.post(
        app, "/internal/dispatch", system._record_payload(lease.lease_check_outbox_id),
    ))
    assert response.status_code == 200, response.text
    assert source_ref.get().to_dict().get("transcription_text") == text
    assert source_ref.get().to_dict().get("audio_input_state") == "transcribed"
    assert not [request for request in system.audio_requests if request[0] == "getFile"]
    assert not [payload for method, payload in system.sent
                if method == "sendMessage" and payload.get("reply_parameters", {}).get(
                    "message_id",
                ) == 102]


@pytest.mark.offline
def test_two_same_time_waiting_voices_keep_distinct_prompts_and_only_target_is_replaced(
    firestore_fake, sdk_fakes, monkeypatch,
):
    """Two same-time sources get independent tokens; clicking B leaves A untouched."""
    import httpx
    import json

    forward_requests: list[dict[str, Any]] = []
    system = _system(firestore_fake, sdk_fakes, monkeypatch)
    app = _recovery_app(system)
    context_id, draft_id = _accept_two_waiting_voices(system, app)

    def telegram_script(request):
        if request.url.path.endswith("/forwardMessage"):
            forward_requests.append(json.loads(request.content))
            return httpx.Response(200, json={"ok": True, "result": {
                "message_id": 9702, "date": NOW_TIMESTAMP + 3_601,
                "chat": {"id": CHAT_ID, "type": "private"},
                "from": {"id": TELEGRAM_BOT_ID, "is_bot": True},
                "voice": {"file_id": "forwarded-B", "file_unique_id": "same-audio-102"},
                "forward_origin": {"type": "user", "sender_user": {"id": 44}},
            }})
        return None

    _script_telegram_http(system, telegram_script)
    _expire_started_input(system, app, context_id, draft_id, source_id=101)
    _expire_started_input(system, app, context_id, draft_id, source_id=102)
    prompt_a, prompt_a_id = _send_message_for_source(system, 101)
    prompt_b, prompt_b_id = _send_message_for_source(system, 102)
    token_a = _button_data(prompt_a, "Resend audio")
    token_b = _button_data(prompt_b, "Resend audio")
    assert token_a != token_b
    assert prompt_a_id != prompt_b_id
    expected_time = datetime.fromtimestamp(NOW_TIMESTAMP - 60, tz=timezone.utc).strftime("%H:%M")
    assert expected_time in prompt_a["text"]
    assert expected_time in prompt_b["text"]

    click_b = _callback(callback_id="same-time-B", update_id=1209,
                        data=token_b, message_id=prompt_b_id)
    action_task_start = len(system.tasks)
    assert system.webhook(app, click_b).status_code == 200
    _drain_new_durable_work(system, app, action_task_start)

    rows = system.repository.list_messages(context_id, draft_id)
    assert [row["message_id"] for row in rows] == [101, 102]
    source_a = next(row for row in rows if row["message_id"] == 101)
    assert source_a.get("audio_input_state") == "awaiting_resend"
    assert source_a.get("latest_input_message_id") == 101
    assert len(forward_requests) == 1
    assert forward_requests[0].get("message_id") == 102
    _assert_recovered_carrier(
        system, context_id, draft_id, carrier_message_id=9702, file_id="forwarded-B",
        sent_at=NOW_TIMESTAMP + 3_601,
        ordered_ids=(101, 102),
    )


@pytest.mark.offline
def test_resend_callback_is_bound_to_the_visible_prompt_and_accepted_once(
    firestore_fake, sdk_fakes, monkeypatch,
):
    """A current visible button works; replay, foreign actor, token and message do not."""
    import httpx
    import json

    forward_requests: list[dict[str, Any]] = []

    system = _system(firestore_fake, sdk_fakes, monkeypatch)
    app = _recovery_app(system)
    context_id, draft_id = _accept_mixed_sources(system, app)

    def telegram_script(request):
        if request.url.path.endswith("/forwardMessage"):
            forward_requests.append(json.loads(request.content))
            return httpx.Response(200, json={"ok": True, "result": {
                "message_id": 9702, "date": NOW_TIMESTAMP + 3_601,
                "chat": {"id": CHAT_ID, "type": "private"},
                "from": {"id": 900, "is_bot": True},
                "voice": {"file_id": "forwarded-B", "file_unique_id": "same-audio-102"},
                "forward_origin": {"type": "user", "sender_user": {"id": 44}},
            }})
        return None

    _script_telegram_http(system, telegram_script)
    _expire_started_input(system, app, context_id, draft_id)
    prompt, prompt_id = _send_message_for_source(system, 102)
    token = _button_data(prompt, "Resend audio")

    invalid_callbacks = (
        _callback(callback_id="foreign-resend", update_id=1201, data=token,
                  message_id=prompt_id, user_id=999),
        _callback(callback_id="wrong-message", update_id=1202, data=token,
                  message_id=prompt_id + 1),
        _callback(callback_id="stale-resend", update_id=1204,
                  data=token[:-1] + ("x" if token[-1] != "x" else "y"),
                  message_id=prompt_id),
    )
    for invalid in invalid_callbacks:
        assert system.webhook(app, invalid).status_code == 200
    assert not forward_requests, (
        "foreign, mismatched-message and stale actions must not reserve the visible request"
    )

    action_task_start = len(system.tasks)
    first = _callback(callback_id="valid-resend", update_id=1205, data=token,
                      message_id=prompt_id)
    assert system.webhook(app, first).status_code == 200
    replay = _callback(callback_id="replayed-resend", update_id=1206, data=token,
                       message_id=prompt_id)
    assert system.webhook(app, replay).status_code == 200

    _drain_new_durable_work(system, app, action_task_start)
    assert len(forward_requests) == 1, "only the valid reservation may forward the original"
    forward = forward_requests[0]
    assert forward.get("message_id") == 102
    assert forward.get("chat_id") == CHAT_ID
    assert forward.get("message_thread_id") == THREAD_ID

    _assert_recovered_carrier(
        system, context_id, draft_id, carrier_message_id=9702, file_id="forwarded-B",
        sent_at=NOW_TIMESTAMP + 3_601,
    )


@pytest.mark.offline
def test_lost_prompt_send_needs_matching_bot_message_proof_before_binding(
    firestore_fake, sdk_fakes, monkeypatch,
):
    """An authenticated callback can prove one visible prompt after a lost send response."""
    import httpx
    import json

    captured: dict[str, Any] = {}
    forward_requests: list[dict[str, Any]] = []
    system = _system(firestore_fake, sdk_fakes, monkeypatch)
    app = _recovery_app(system)
    context_id, draft_id = _accept_mixed_sources(system, app)

    def telegram_script(request):
        if request.url.path.endswith("/getMe"):
            return httpx.Response(200, json={"ok": True, "result": {
                "id": 900, "is_bot": True, "username": "synthetic_recovery_bot",
            }})
        if request.url.path.endswith("/forwardMessage"):
            forward_requests.append(json.loads(request.content))
            return httpx.Response(200, json={"ok": True, "result": {
                "message_id": 9901, "date": NOW_TIMESTAMP + 3_601,
                "chat": {"id": CHAT_ID, "type": "private"},
                "from": {"id": 900, "is_bot": True},
                "voice": {"file_id": "forwarded-after-proof", "file_unique_id": "same-audio-102"},
                "forward_origin": {"type": "user", "sender_user": {"id": 44}},
            }})
        if (request.url.path.endswith("/sendMessage")
                and b"Resend audio" in request.content):
            response = httpx.Response(200, json={"ok": True, "result": {
                "message_id": 9900,
            }})
            captured["payload"] = json.loads(request.content)
            captured["sent_message_id"] = response.json()["result"]["message_id"]
            captured["lost_response"] = True
            raise httpx.ReadTimeout("synthetic response lost after Telegram accepted the prompt",
                                    request=request)
        return None

    _script_telegram_http(system, telegram_script)
    _expire_started_input(
        system, app, context_id, draft_id, allow_delivery_pending=True,
    )

    assert captured.get("lost_response") is True
    prompt = captured["payload"]
    prompt_id = captured["sent_message_id"]
    token = _button_data(prompt, "Resend audio")
    proof_message = {
        "message_id": prompt_id,
        "date": NOW_TIMESTAMP + 3_600,
        "chat": {"id": CHAT_ID, "type": "private"},
        "message_thread_id": THREAD_ID,
        "from": {"id": 900, "is_bot": True},
        "reply_markup": prompt["reply_markup"],
    }

    invalid_callbacks = (
        _callback(callback_id="proof-foreign", update_id=1221, data=token,
                  message_id=prompt_id, user_id=999, message=proof_message),
        _callback(callback_id="proof-old-token", update_id=1222,
                  data=token[:-1] + ("x" if token[-1] != "x" else "y"),
                  message_id=prompt_id, message=proof_message),
        _callback(callback_id="proof-wrong-bot", update_id=1223, data=token,
                  message_id=prompt_id,
                  message={**proof_message, "from": {"id": 901, "is_bot": True}}),
        _callback(callback_id="proof-missing-markup", update_id=1224, data=token,
                  message_id=prompt_id,
                  message={key: value for key, value in proof_message.items()
                           if key != "reply_markup"}),
        _callback(callback_id="proof-incomplete-markup", update_id=1225, data=token,
                  message_id=prompt_id,
                  message={**proof_message, "reply_markup": {"inline_keyboard": [[]]}}),
        _callback(callback_id="proof-inaccessible-date", update_id=1226, data=token,
                  message_id=prompt_id, message={**proof_message, "date": 0}),
        {"update_id": 1227, "callback_query": {
            "id": "proof-inaccessible", "from": {"id": USER_ID},
            "inline_message_id": "inline-only", "data": token,
        }},
    )
    for callback in invalid_callbacks:
        response = system.webhook(app, callback)
        assert response.status_code == 200, response.text
    assert forward_requests == [], "unproven prompt actions must not reserve a forward"

    valid = _callback(callback_id="proof-valid", update_id=1228, data=token,
                      message_id=prompt_id, message=proof_message)
    proof_task_start = len(system.tasks)
    assert system.webhook(app, valid).status_code == 200
    duplicate = _callback(callback_id="proof-valid-duplicate", update_id=1229, data=token,
                          message_id=prompt_id, message=proof_message)
    assert system.webhook(app, duplicate).status_code == 200
    _drain_new_durable_work(system, app, proof_task_start)
    conflicting_binding = _callback(
        callback_id="proof-conflicting-id", update_id=1230, data=token,
        message_id=prompt_id + 1,
        message={**proof_message, "message_id": prompt_id + 1},
    )
    assert system.webhook(app, conflicting_binding).status_code == 200
    assert len(forward_requests) == 1
    assert forward_requests[0].get("message_id") == 102
    assert forward_requests[0].get("chat_id") == CHAT_ID
    assert forward_requests[0].get("message_thread_id") == THREAD_ID


@pytest.mark.offline
def test_resend_button_and_manual_reply_race_preserves_one_middle_source(
    firestore_fake, sdk_fakes, monkeypatch,
):
    """Concurrent callback and manual replacement cannot duplicate or relocate B."""
    import httpx
    import json

    forward_requests: list[dict[str, Any]] = []
    system = _system(firestore_fake, sdk_fakes, monkeypatch)
    app = _recovery_app(system)
    context_id, draft_id = _accept_mixed_sources(system, app)

    def telegram_script(request):
        if request.url.path.endswith("/forwardMessage"):
            forward_requests.append(json.loads(request.content))
            return httpx.Response(200, json={"ok": True, "result": {
                "message_id": 9802, "date": NOW_TIMESTAMP + 3_601,
                "chat": {"id": CHAT_ID, "type": "private"},
                "from": {"id": 900, "is_bot": True},
                "voice": {"file_id": "forwarded-B", "file_unique_id": "same-audio-102"},
                "forward_origin": {"type": "user", "sender_user": {"id": 44}},
            }})
        return None

    _script_telegram_http(system, telegram_script)
    _expire_started_input(system, app, context_id, draft_id)
    prompt, prompt_id = _send_message_for_source(system, 102)
    token = _button_data(prompt, "Resend audio")

    click = _callback(callback_id="race-resend", update_id=1230, data=token,
                      message_id=prompt_id)
    manual = _forward(
        204, 1231, kind="audio", file_id="manual-B", date=NOW_TIMESTAMP + 80,
    )["message"]
    manual["voice"]["file_unique_id"] = "same-audio-102"
    manual["reply_to_message"] = {
        "message_id": prompt_id,
        "chat": {"id": CHAT_ID, "type": "private"},
        "message_thread_id": THREAD_ID,
    }
    manual_update = {"update_id": 1231, "message": manual}
    gate = Barrier(2)

    def deliver(update):
        gate.wait(timeout=5)
        return system.webhook(app, update)

    action_task_start = len(system.tasks)
    with ThreadPoolExecutor(max_workers=2) as pool:
        button_result = pool.submit(deliver, click)
        manual_result = pool.submit(deliver, manual_update)
        assert button_result.result(timeout=15).status_code == 200
        assert manual_result.result(timeout=15).status_code == 200

    _drain_new_durable_work(system, app, action_task_start)
    source_b = next(row for row in system.repository.list_messages(context_id, draft_id)
                    if row["message_id"] == 102)
    if source_b.get("latest_input_message_id") == 204:
        _assert_recovered_carrier(
            system, context_id, draft_id, carrier_message_id=204, file_id="manual-B",
            sent_at=NOW_TIMESTAMP + 80,
        )
    else:
        _assert_recovered_carrier(
            system, context_id, draft_id, carrier_message_id=9802, file_id="forwarded-B",
            sent_at=NOW_TIMESTAMP + 3_601,
        )
    assert len(forward_requests) <= 1
    if forward_requests:
        assert forward_requests[0].get("message_id") == 102
        assert forward_requests[0].get("chat_id") == CHAT_ID


@pytest.mark.offline
@pytest.mark.parametrize("forward_outcome", ["protected", "missing", "unknown"])
def test_unavailable_or_unknown_forward_offers_manual_reply_without_blind_replay(
    firestore_fake, sdk_fakes, monkeypatch, forward_outcome,
):
    """A failed or transport-unknown forward is never silently repeated."""
    import httpx
    import json

    transport_requests: list[dict[str, Any]] = []
    system = _system(firestore_fake, sdk_fakes, monkeypatch)
    app = _recovery_app(system)
    context_id, draft_id = _accept_mixed_sources(system, app)

    def telegram_script(request):
        if not request.url.path.endswith("/forwardMessage"):
            return None
        payload = json.loads(request.content)
        transport_requests.append(payload)
        if forward_outcome == "unknown":
            raise httpx.ReadTimeout("synthetic lost Telegram response", request=request)
        description = ("Bad Request: message to forward not found"
                       if forward_outcome == "missing"
                       else "Bad Request: message can't be forwarded")
        return httpx.Response(400, json={
            "ok": False, "error_code": 400, "description": description,
        })

    _script_telegram_http(system, telegram_script)
    _expire_started_input(system, app, context_id, draft_id)
    prompt, prompt_id = _send_message_for_source(system, 102)
    token = _button_data(prompt, "Resend audio")

    click = _callback(callback_id="failed-forward", update_id=1211,
                      data=token, message_id=prompt_id)
    action_task_start = len(system.tasks)
    assert system.webhook(app, click).status_code == 200
    _drain_new_durable_work(system, app, action_task_start)
    assert len(transport_requests) == 1

    replay = _callback(callback_id="failed-forward-replay", update_id=1212,
                       data=token, message_id=prompt_id)
    replay_task_start = len(system.tasks)
    assert system.webhook(app, replay).status_code == 200
    _drain_new_durable_work(system, app, replay_task_start)
    assert len(transport_requests) == 1
    fallback = [
        (method, payload)
        for method, payload in system.sent
        if "send the audio again as a reply" in payload.get("text", "").lower()
        and ((method == "sendMessage"
              and payload.get("reply_parameters", {}).get("message_id") == prompt_id)
             or (method == "editMessageText" and payload.get("message_id") == prompt_id))
    ]
    assert fallback, "the visible manual instruction must be bound to this recovery prompt"

    wrong_identity = _forward(
        201, 1213, kind="audio", file_id="wrong-identity-carrier",
        date=NOW_TIMESTAMP + 49,
    )["message"]
    wrong_identity["voice"]["file_unique_id"] = "different-audio-102"
    wrong_identity["reply_to_message"] = {
        "message_id": prompt_id,
        "chat": {"id": CHAT_ID, "type": "private"},
        "message_thread_id": THREAD_ID,
    }
    assert system.webhook(app, {"update_id": 1213, "message": wrong_identity}).status_code == 200
    source_before_valid = next(
        row for row in system.repository.list_messages(context_id, draft_id)
        if row["message_id"] == 102
    )
    assert source_before_valid.get("latest_input_message_id") == 102

    replacement = _forward(
        202, 1214, kind="audio", file_id="corrected-carrier", date=NOW_TIMESTAMP + 50,
    )["message"]
    replacement["voice"]["file_unique_id"] = "same-audio-102"
    replacement["reply_to_message"] = {
        "message_id": prompt_id,
        "chat": {"id": CHAT_ID, "type": "private"},
        "message_thread_id": THREAD_ID,
    }
    manual_task_start = len(system.tasks)
    assert system.webhook(app, {"update_id": 1214, "message": replacement}).status_code == 200
    assert system.webhook(app, {"update_id": 1215, "message": replacement}).status_code == 200
    _queue_transcript(sdk_fakes, "manual B")
    _drain_new_durable_work(system, app, manual_task_start)
    _assert_recovered_carrier(
        system, context_id, draft_id, carrier_message_id=202,
        file_id="corrected-carrier", sent_at=NOW_TIMESTAMP + 50,
    )


@pytest.mark.offline
def test_manual_recovery_reply_reuses_source_epoch_and_original_position(
    firestore_fake, sdk_fakes, monkeypatch,
):
    """A reply to a confirmed recovery prompt replaces the carrier once."""
    system = _system(firestore_fake, sdk_fakes, monkeypatch)
    app = _recovery_app(system, default_runtime=True)
    context_id, draft_id = _accept_mixed_sources(system, app)
    _expire_started_input(system, app, context_id, draft_id)
    _prompt, prompt_id = _send_message_for_source(system, 102)

    replacement = _forward(
        204, 1217, kind="audio", file_id="manual-resend-B",
        date=NOW_TIMESTAMP + 60,
    )["message"]
    replacement["voice"]["file_unique_id"] = "same-audio-102"
    replacement["reply_to_message"] = {
        "message_id": prompt_id,
        "chat": {"id": CHAT_ID, "type": "private"},
        "message_thread_id": THREAD_ID,
    }
    work_start = len(system.tasks)
    _queue_transcript(sdk_fakes, "manual replacement B")
    assert system.webhook(app, {"update_id": 1217, "message": replacement}).status_code == 200
    # Telegram can redeliver the same carrier in a distinct update envelope.
    assert system.webhook(app, {"update_id": 1218, "message": replacement}).status_code == 200
    _drain_new_durable_work(system, app, work_start)

    _assert_recovered_carrier(
        system, context_id, draft_id, carrier_message_id=204,
        file_id="manual-resend-B", sent_at=NOW_TIMESTAMP + 60,
        ordered_ids=(101, 102, 103),
    )
    rows = system.repository.list_messages(context_id, draft_id)
    assert [row["message_id"] for row in rows] == [101, 102, 103]
    source = next(row for row in rows if row["message_id"] == 102)
    assert source.get("transcription_text") == "manual replacement B"
    assert source.get("original_date") == datetime.fromtimestamp(
        NOW_TIMESTAMP - 60, tz=timezone.utc,
    )


@pytest.mark.offline
def test_retry_transcription_keeps_middle_voice_position_and_does_not_start_twice(
    firestore_fake, sdk_fakes, monkeypatch,
):
    """Retry is source-bound and a redelivered click starts one new generation."""
    system = _system(firestore_fake, sdk_fakes, monkeypatch)
    worker_app = system.add_default_runtime_app()
    updates = (
        _forward(301, 1301, kind="text", text="A", date=NOW_TIMESTAMP),
        _forward(302, 1302, kind="audio", file_id="retry-local-audio", date=NOW_TIMESTAMP),
        _forward(303, 1303, kind="text", text="C", date=NOW_TIMESTAMP),
    )
    for update in updates:
        assert system.webhook(worker_app, update).status_code == 200
    context_id, draft_id = _accepted_draft(system, [301, 302, 303])
    system.drain_deliveries()

    for _attempt in range(3):
        sdk_fakes.gemini.queue(
            "generate_content", error=RuntimeError("synthetic terminal transcription failure"),
        )
    assert system.dispatch_source(302, worker_app).status_code == 200
    failed = next(row for row in system.repository.list_messages(context_id, draft_id)
                  if row["message_id"] == 302)
    assert failed.get("transcription_state") == "failed"
    audio_requests_before_retry = list(system.audio_requests)
    system.drain_deliveries()

    failure_prompt, failure_prompt_id = _send_message_for_source(system, 302)
    assert "Retry transcription" in failure_prompt.get("text", "")
    assert datetime.fromtimestamp(NOW_TIMESTAMP - 60, tz=timezone.utc).strftime(
        "%H:%M",
    ) in failure_prompt.get("text", "")
    assert "transcription" in failure_prompt.get("text", "").lower()
    assert "synthetic terminal transcription failure" not in failure_prompt.get("text", "")
    retry_token = _button_data(failure_prompt, "Retry transcription")
    callback = _callback(callback_id="retry-transcription", update_id=1304,
                         data=retry_token, message_id=failure_prompt_id)
    before = len([event for event in sdk_fakes.trace
                  if event.get("boundary") == "gemini"
                  and event.get("operation") == "generate_content"])
    _queue_transcript(sdk_fakes, "recovered B")
    retry_action_start = len(system.tasks)
    assert system.webhook(worker_app, callback).status_code == 200
    assert system.webhook(worker_app, {**callback, "update_id": 1305}).status_code == 200
    _drain_new_durable_work(system, worker_app, retry_action_start)
    assert not [row for row in system.sent if row[0] == "forwardMessage"], (
        "the original source remains available, so Retry transcription need not forward it"
    )
    source_b = next(row for row in system.repository.list_messages(context_id, draft_id)
                    if row["message_id"] == 302)
    retry_task = system.source_task(302)
    assert retry_task is not None
    retried = asyncio.run(system.post(
        worker_app, "/internal/dispatch", system._record_payload(retry_task["outbox_id"]),
    ))
    assert retried.status_code == 200, retried.text
    redelivered = asyncio.run(system.post(
        worker_app, "/internal/dispatch", system._record_payload(retry_task["outbox_id"]),
    ))
    assert redelivered.status_code == 200, redelivered.text
    after = len([event for event in sdk_fakes.trace
                 if event.get("boundary") == "gemini"
                 and event.get("operation") == "generate_content"])
    assert after == before + 1
    assert system.audio_requests == audio_requests_before_retry, (
        "the current source owner reuses its local copy without another Telegram download"
    )
    assert not [row for row in system.sent if row[0] == "forwardMessage"]

    rows = system.repository.list_messages(context_id, draft_id)
    assert [row["message_id"] for row in rows] == [301, 302, 303]
    assert source_b.get("message_id") == 302
    assert next(row for row in rows if row["message_id"] == 302).get("transcription_text") == "recovered B"
    assert len([row for row in rows if row.get("audio_file_id")]) == 1
    assert not [event for event in sdk_fakes.trace
                if event.get("boundary") in {"drive", "docs", "qdrant"}]


@pytest.mark.offline
def test_retry_transcription_forwards_once_when_the_original_local_holder_is_gone(
    firestore_fake, sdk_fakes, monkeypatch,
):
    """A new managed app instance uses the same guarded forward path for Retry."""
    import httpx
    import json

    system = _system(firestore_fake, sdk_fakes, monkeypatch)
    first_app = system.add_worker_app()
    updates = (
        _forward(301, 1501, kind="text", text="A", date=NOW_TIMESTAMP),
        _forward(302, 1502, kind="audio", file_id="retry-no-longer-local", date=NOW_TIMESTAMP),
        _forward(303, 1503, kind="text", text="C", date=NOW_TIMESTAMP),
    )
    for update in updates:
        assert system.webhook(first_app, update).status_code == 200
    context_id, draft_id = _accepted_draft(system, [301, 302, 303])
    system.drain_deliveries()

    for _attempt in range(3):
        sdk_fakes.gemini.queue(
            "generate_content", error=RuntimeError("synthetic provider error"),
        )
    assert system.dispatch_source(302, first_app).status_code == 200
    system.drain_deliveries()
    prompt, prompt_id = _send_message_for_source(system, 302)
    retry_token = _button_data(prompt, "Retry transcription")

    # This managed app has no live process local copy from the first app's failed
    # worker, so its valid Retry action must reserve the exact same guarded forward.
    retry_app = _recovery_app(system)
    forward_requests: list[dict[str, Any]] = []

    def telegram_script(request):
        if request.url.path.endswith("/forwardMessage"):
            forward_requests.append(json.loads(request.content))
            return httpx.Response(200, json={"ok": True, "result": {
                "message_id": 9902, "date": NOW_TIMESTAMP + 3_601,
                "chat": {"id": CHAT_ID, "type": "private"},
                "from": {"id": TELEGRAM_BOT_ID, "is_bot": True},
                "voice": {"file_id": "forwarded-retry-B", "file_unique_id": "same-audio-302"},
                "forward_origin": {"type": "user", "sender_user": {"id": 44}},
            }})
        return None

    _script_telegram_http(system, telegram_script)
    callback = _callback(callback_id="retry-local-holder-gone", update_id=1504,
                         data=retry_token, message_id=prompt_id)
    retry_task_start = len(system.tasks)
    assert system.webhook(retry_app, callback).status_code == 200
    assert system.webhook(retry_app, {**callback, "update_id": 1505}).status_code == 200
    _queue_transcript(sdk_fakes, "retried B")
    _drain_new_durable_work(system, retry_app, retry_task_start)

    assert len(forward_requests) == 1
    assert forward_requests[0].get("message_id") == 302
    assert forward_requests[0].get("chat_id") == CHAT_ID
    assert forward_requests[0].get("message_thread_id") == THREAD_ID
    _assert_recovered_carrier(
        system, context_id, draft_id, carrier_message_id=9902,
        file_id="forwarded-retry-B", sent_at=NOW_TIMESTAMP + 3_601, logical_source_id=302,
        ordered_ids=(301, 302, 303),
    )

    retry_task = system.source_task(302)
    assert retry_task is not None
    response = asyncio.run(system.post(
        retry_app, "/internal/dispatch", system._record_payload(retry_task["outbox_id"]),
    ))
    assert response.status_code == 200, response.text
    rows = system.repository.list_messages(context_id, draft_id)
    assert [row["message_id"] for row in rows] == [301, 302, 303]
    assert next(row for row in rows if row["message_id"] == 302).get(
        "transcription_text",
    ) == "retried B"
    assert len([event for event in sdk_fakes.trace
                if event.get("boundary") == "gemini"
                and event.get("operation") == "generate_content"]) == 4


@pytest.mark.offline
def test_known_invalid_retry_requests_corrected_file_and_never_recognizes_invalid_bytes(
    firestore_fake, sdk_fakes, monkeypatch,
):
    """Only an explicit correction request permits a changed file identity."""
    import httpx

    system = _system(firestore_fake, sdk_fakes, monkeypatch)
    app = system.add_worker_app()
    updates = (
        _forward(301, 1401, kind="text", text="A", date=NOW_TIMESTAMP),
        _forward(302, 1402, kind="audio", file_id="invalid-carrier", date=NOW_TIMESTAMP),
        _forward(303, 1403, kind="text", text="C", date=NOW_TIMESTAMP),
    )
    updates[1]["message"]["voice"]["file_unique_id"] = "invalid-unique-302"
    for update in updates:
        assert system.webhook(app, update).status_code == 200
    context_id, draft_id = _accepted_draft(system, [301, 302, 303])
    system.drain_deliveries()

    from core.integrations.gemini.client import make_client
    from services.connectors.telegram.audio_preview import TelegramAudioPreviewRuntime
    from services.connectors.telegram.client import TelegramClient
    from tests.services.connectors.telegram.test_audio_preview import BOT_TOKEN

    adapter = system.worker_adapters[-1]
    adapter.worker = TelegramAudioPreviewRuntime(
        repository=system.repository, telegram_client=TelegramClient(BOT_TOKEN),
        gemini_client_factory=make_client, clock=system.clock,
    )
    audio_http = adapter.worker.telegram_client._http
    base_handler = audio_http._transport.handler

    def invalid_original_audio(request):
        if request.method == "GET" and request.url.path.endswith("/voice/invalid-carrier.ogg"):
            return httpx.Response(200, content=b"not an OGG audio stream",
                                  headers={"content-type": "audio/ogg"})
        return base_handler(request)

    adapter.worker.telegram_client._http = httpx.AsyncClient(
        transport=httpx.MockTransport(invalid_original_audio),
    )
    assert system.dispatch_source(302, app).status_code == 200
    first_gemini_calls = [event for event in sdk_fakes.trace
                          if event.get("boundary") == "gemini"
                          and event.get("operation") == "generate_content"]
    assert first_gemini_calls == [], "known invalid bytes stop before recognition"
    failed = next(row for row in system.repository.list_messages(context_id, draft_id)
                  if row["message_id"] == 302)
    assert failed.get("transcription_state") == "failed"
    system.drain_deliveries()

    failure_prompt, prompt_id = _send_message_for_source(system, 302)
    retry_token = _button_data(failure_prompt, "Retry transcription")
    action_task_start = len(system.tasks)
    assert system.webhook(app, _callback(
        callback_id="invalid-retry", update_id=1404,
        data=retry_token, message_id=prompt_id,
    )).status_code == 200
    _drain_new_durable_work(system, app, action_task_start)
    request_for_correction = [
        (method, payload) for method, payload in system.sent
        if ((method == "sendMessage"
             and payload.get("reply_parameters", {}).get("message_id") == prompt_id)
            or (method == "editMessageText" and payload.get("message_id") == prompt_id))
    ]
    assert any("suitable audio" in payload.get("text", "").lower()
               for _method, payload in request_for_correction)
    assert not [row for row in system.sent if row[0] == "forwardMessage"], (
        "a file known invalid must ask for a correction instead of forwarding the same file"
    )

    same_invalid_identity = _forward(
        304, 1405, kind="audio", file_id="same-invalid-carrier",
        date=NOW_TIMESTAMP + 89,
    )["message"]
    same_invalid_identity["voice"]["file_unique_id"] = "invalid-unique-302"
    same_invalid_identity["reply_to_message"] = {
        "message_id": prompt_id,
        "chat": {"id": CHAT_ID, "type": "private"},
        "message_thread_id": THREAD_ID,
    }
    correction_task_start = len(system.tasks)
    assert system.webhook(app, {"update_id": 1405, "message": same_invalid_identity}).status_code == 200
    assert next(row for row in system.repository.list_messages(context_id, draft_id)
                if row["message_id"] == 302).get("latest_input_message_id") == 302

    corrected = _forward(
        305, 1406, kind="audio", file_id="corrected-carrier",
        date=NOW_TIMESTAMP + 90,
    )["message"]
    corrected["voice"]["file_unique_id"] = "corrected-unique-305"
    corrected["reply_to_message"] = {
        "message_id": prompt_id,
        "chat": {"id": CHAT_ID, "type": "private"},
        "message_thread_id": THREAD_ID,
    }
    correction = {"update_id": 1406, "message": corrected}
    assert system.webhook(app, correction).status_code == 200
    assert system.webhook(app, {"update_id": 1407, "message": corrected}).status_code == 200
    assert not [event for event in sdk_fakes.trace
                if event.get("boundary") == "gemini"
                and event.get("operation") == "generate_content"]

    source = next(row for row in system.repository.list_messages(context_id, draft_id)
                  if row["message_id"] == 302)
    assert [row["message_id"] for row in system.repository.list_messages(
        context_id, draft_id,
    )] == [301, 302, 303]
    assert system.repository.get_draft(context_id, draft_id).get(
        "ordered_message_ids",
    ) == [301, 302, 303]
    assert source.get("original_date") == datetime.fromtimestamp(
        NOW_TIMESTAMP - 60, tz=timezone.utc,
    )
    assert source.get("latest_input_message_id") == 305
    assert source.get("latest_input_file_id") == "corrected-carrier"
    assert source.get("latest_input_sent_at") == datetime.fromtimestamp(
        NOW_TIMESTAMP + 90, tz=timezone.utc,
    )

    _queue_transcript(sdk_fakes, "fixed B")
    _drain_new_durable_work(system, app, correction_task_start)
    assert len([event for event in sdk_fakes.trace
                if event.get("boundary") == "gemini"
                and event.get("operation") == "generate_content"]) == 1
    final_rows = system.repository.list_messages(context_id, draft_id)
    assert [row["message_id"] for row in final_rows] == [301, 302, 303]
    assert next(row for row in final_rows if row["message_id"] == 302).get(
        "transcription_text",
    ) == "fixed B"

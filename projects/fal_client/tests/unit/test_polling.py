import json
from itertools import islice
from types import SimpleNamespace

import httpx
import pytest

from fal_client.client import (
    AsyncClient,
    AsyncRequestHandle,
    Completed,
    PollBackoff,
    SyncClient,
    SyncRequestHandle,
)


def test_backoff_grows_from_initial_up_to_maximum():
    delays = PollBackoff(jitter=0).delays()
    assert [next(delays) for _ in range(3)] == pytest.approx([0.25, 0.2625, 0.275625])
    assert next(islice(delays, 1000, None)) == 10.0


def test_backoff_jitter_stays_within_bounds():
    first = {next(PollBackoff().delays()) for _ in range(100)}
    assert len(first) > 1
    assert all(0.2 <= delay <= 0.3 for delay in first)
    assert all(
        delay <= 10.0 for delay in islice(PollBackoff(multiplier=2).delays(), 100)
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"initial": 0},
        {"initial": 11},
        {"maximum": float("inf")},
        {"multiplier": 0.9},
        {"jitter": 1.5},
    ],
)
def test_backoff_rejects_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        PollBackoff(**kwargs)


def _two_polls_then_done():
    remaining = 2

    def respond(request):
        nonlocal remaining
        if remaining > 0:
            remaining -= 1
            return httpx.Response(200, json={"status": "IN_QUEUE", "queue_position": 1})
        return httpx.Response(
            200, json={"status": "COMPLETED", "logs": [], "metrics": {}}
        )

    return respond


@pytest.fixture
def sleeps(monkeypatch):
    recorded = []

    async def async_sleep(delay):
        recorded.append(delay)

    # Replace the module references rather than patching attributes of the
    # stdlib modules, which the running event loop also uses.
    monkeypatch.setattr(
        "fal_client.client.time", SimpleNamespace(sleep=recorded.append)
    )
    monkeypatch.setattr("fal_client.client.asyncio", SimpleNamespace(sleep=async_sleep))
    return recorded


DOUBLING = PollBackoff(initial=1.0, multiplier=2.0, jitter=0.0)
UNUSED = PollBackoff(initial=999.0, maximum=999.0, jitter=0.0)


def _sync_handle():
    http = httpx.Client(transport=httpx.MockTransport(_two_polls_then_done()))
    return SyncRequestHandle.from_request_id(http, "fal-ai/test", "request-id")


def _async_handle():
    http = httpx.AsyncClient(transport=httpx.MockTransport(_two_polls_then_done()))
    return AsyncRequestHandle.from_request_id(http, "fal-ai/test", "request-id")


def test_sync_iter_events_backs_off_per_attempt(sleeps):
    statuses = list(_sync_handle().iter_events(backoff=DOUBLING))

    assert sleeps == [1.0, 2.0]
    assert isinstance(statuses[-1], Completed)


def test_sync_iter_events_fixed_interval_ignores_backoff(sleeps):
    list(_sync_handle().iter_events(interval=0.5, backoff=UNUSED))

    assert sleeps == [0.5, 0.5]


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize("interval", [None, 0.5])
async def test_polling_resets_only_on_status_changes(sleeps, async_mode, interval):
    responses = iter(
        [
            {"status": "IN_QUEUE", "queue_position": 2},
            {"status": "IN_QUEUE", "queue_position": 1},
            {"status": "IN_PROGRESS", "logs": []},
            {"status": "IN_PROGRESS", "logs": [{"message": "working"}]},
            {"status": "IN_QUEUE", "queue_position": 0},
            {"status": "IN_QUEUE", "queue_position": 0},
            {"status": "COMPLETED", "logs": [], "metrics": {}},
        ]
    )
    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, json=next(responses))
    )
    if async_mode:
        async with httpx.AsyncClient(transport=transport) as http:
            handle = AsyncRequestHandle.from_request_id(
                http, "fal-ai/test", "request-id"
            )
            statuses = [
                status
                async for status in handle.iter_events(
                    with_logs=True, interval=interval, backoff=DOUBLING
                )
            ]
    else:
        with httpx.Client(transport=transport) as http:
            handle = SyncRequestHandle.from_request_id(
                http, "fal-ai/test", "request-id"
            )
            statuses = list(
                handle.iter_events(with_logs=True, interval=interval, backoff=DOUBLING)
            )

    assert sleeps == ([1.0, 2.0, 1.0, 2.0, 1.0, 2.0] if interval is None else [0.5] * 6)
    assert len(statuses) == 7
    assert isinstance(statuses[-1], Completed)


async def test_async_iter_events_backs_off_per_attempt(sleeps):
    statuses = [s async for s in _async_handle().iter_events(backoff=DOUBLING)]

    assert sleeps == [1.0, 2.0]
    assert isinstance(statuses[-1], Completed)


async def test_async_iter_events_fixed_interval_ignores_backoff(sleeps):
    async for _ in _async_handle().iter_events(interval=0.5, backoff=UNUSED):
        pass

    assert sleeps == [0.5, 0.5]


REQUEST_URL = "https://queue.fal.run/fal-ai/test/requests/request-id"
REQUEST_PATH = "/fal-ai/test/requests/request-id"
COMPLETED = {"status": "COMPLETED", "logs": None, "metrics": {}}


def _sse(*events):
    body = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=body)


def _queue_server(stream, sent):
    def respond(request):
        sent.append(f"{request.method} {request.url.raw_path.decode()}")
        if request.method == "POST":
            return httpx.Response(
                200,
                json={
                    "request_id": "request-id",
                    "response_url": REQUEST_URL,
                    "status_url": REQUEST_URL + "/status",
                    "cancel_url": REQUEST_URL + "/cancel",
                },
            )
        if request.url.path.endswith("/status/stream"):
            return stream(request)
        if request.url.path.endswith("/status"):
            return httpx.Response(200, json=COMPLETED)
        return httpx.Response(200, json={"result": "from GET"})

    return respond


async def _subscribe(monkeypatch, async_mode, stream, sent, via_get=False, **kwargs):
    transport = httpx.MockTransport(_queue_server(stream, sent))
    monkeypatch.setattr("fal_client.client.BackupDomainTransport", lambda: transport)
    monkeypatch.setattr(
        "fal_client.client.AsyncBackupDomainTransport", lambda: transport
    )
    if async_mode:
        client = AsyncClient(key="key")
        if via_get:
            return await (await client.submit("fal-ai/test", {})).get(**kwargs)
        return await client.subscribe("fal-ai/test", {}, **kwargs)
    client = SyncClient(key="key")
    if via_get:
        return client.submit("fal-ai/test", {}).get(**kwargs)
    return client.subscribe("fal-ai/test", {}, **kwargs)


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize("on_queue_update", [None, lambda status: None])
async def test_default_mode_sends_the_same_requests(
    monkeypatch, async_mode, on_queue_update
):
    sent = []
    result = await _subscribe(
        monkeypatch,
        async_mode,
        lambda request: _sse(COMPLETED),
        sent,
        on_queue_update=on_queue_update,
    )

    polls = 1 if on_queue_update is None else 2
    assert result == {"result": "from GET"}
    assert sent == [
        "POST /fal-ai/test",
        *[f"GET {REQUEST_PATH}/status?logs=false"] * polls,
        f"GET {REQUEST_PATH}",
    ]


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize("via_get", [False, True])
async def test_streaming_returns_result_from_final_event(
    monkeypatch, async_mode, via_get
):
    sent = []
    final_event = {**COMPLETED, "response": {"result": "from event"}}
    result = await _subscribe(
        monkeypatch,
        async_mode,
        lambda request: _sse(
            {"status": "IN_PROGRESS", "logs": None},
            {**final_event, "response_status": 200},
        ),
        sent,
        via_get=via_get,
        mode="streaming",
    )

    assert result == {"result": "from event"}
    assert sent == [
        "POST /fal-ai/test",
        f"GET {REQUEST_PATH}/status/stream?logs=false&fal_response=true",
    ]


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize(
    "final_event",
    [COMPLETED, {**COMPLETED, "response": {"detail": "bad"}, "response_status": 422}],
)
async def test_streaming_gets_result_without_success_response_in_event(
    monkeypatch, async_mode, final_event
):
    sent = []
    result = await _subscribe(
        monkeypatch,
        async_mode,
        lambda request: _sse(final_event),
        sent,
        mode="streaming",
    )

    assert result == {"result": "from GET"}
    assert sent[1:] == [
        f"GET {REQUEST_PATH}/status/stream?logs=false&fal_response=true",
        f"GET {REQUEST_PATH}",
    ]


def _raise_read_timeout(request):
    raise httpx.ReadTimeout("no event", request=request)


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize(
    "stream",
    [
        lambda request: _sse({"status": "IN_PROGRESS", "logs": None}),
        lambda request: _sse({"detail": "Internal server error"}),
        lambda request: httpx.Response(404, json={"detail": "Not found"}),
        _raise_read_timeout,
    ],
    ids=["ends-early", "error-event", "open-error", "read-timeout"],
)
async def test_streaming_falls_back_to_polling(monkeypatch, async_mode, stream):
    sent = []
    result = await _subscribe(monkeypatch, async_mode, stream, sent, mode="streaming")

    assert result == {"result": "from GET"}
    assert sent[2:] == [f"GET {REQUEST_PATH}/status?logs=false", f"GET {REQUEST_PATH}"]


@pytest.mark.parametrize("async_mode", [False, True])
async def test_streaming_updates_carry_all_logs_so_far(monkeypatch, async_mode):
    first, second, third = {"message": "1"}, {"message": "2"}, {"message": "3"}
    final_event = {**COMPLETED, "logs": [third], "response": {"result": "done"}}
    sent, updates = [], []
    await _subscribe(
        monkeypatch,
        async_mode,
        lambda request: _sse(
            {"status": "IN_QUEUE", "queue_position": 0},
            {"status": "IN_PROGRESS", "logs": [first]},
            {"status": "IN_PROGRESS", "logs": []},
            {"status": "IN_PROGRESS", "logs": [second]},
            {**final_event, "response_status": 200},
        ),
        sent,
        mode="streaming",
        with_logs=True,
        on_queue_update=updates.append,
    )

    assert sent[1] == f"GET {REQUEST_PATH}/status/stream?logs=true&fal_response=true"
    assert [getattr(update, "logs", None) for update in updates] == [
        None,
        [first],
        [first],
        [first, second],
        [first, second, third],
    ]

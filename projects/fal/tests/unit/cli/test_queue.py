import io
import json
from types import SimpleNamespace

import httpx
import pytest
from rich.console import Console

from fal.cli.main import parse_args
from fal.sdk import FalServerlessKeyCredentials


@pytest.fixture
def rest(monkeypatch):
    state = SimpleNamespace(
        requests=[],
        response=httpx.Response(200, json={}),
    )

    def handler(request):
        state.requests.append(request)
        return state.response

    real_client = httpx.Client

    def mock_client(**kwargs):
        return real_client(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(httpx, "Client", mock_client)
    monkeypatch.setattr(
        "fal.api.deploy._get_user",
        lambda client: SimpleNamespace(username="owner"),
    )
    monkeypatch.setattr(
        "fal.sdk.get_credentials",
        lambda **kwargs: FalServerlessKeyCredentials("k", "s"),
    )
    return state


def _run(rest, argv, data):
    rest.response = httpx.Response(200, json=data)
    args = parse_args(argv)
    out = io.StringIO()
    args.console = Console(file=out, width=200, force_terminal=False)
    args.func(args)
    return out.getvalue()


def test_size_text_reports_zero_waiting_one_active(rest):
    out = _run(
        rest,
        ["queue", "size", "my-app"],
        {"queue_size": 0, "in_progress": 1},
    )

    lines = out.lower().splitlines()
    assert any("queue" in line and "0" in line for line in lines)
    active_line = next(line for line in lines if "active" in line)
    assert "1" in active_line
    assert "runner" in active_line
    (request,) = rest.requests
    assert request.method == "GET"
    assert request.url.path == "/applications/owner/my-app/queue"


def test_size_json_reports_zero_waiting_one_active(rest):
    out = _run(
        rest,
        ["queue", "size", "my-app", "--json"],
        {"queue_size": 0, "in_progress": 1},
    )

    assert json.loads(out) == {"size": 0, "in_progress": 1}


def test_size_without_active_field_stays_compatible(rest):
    data = {"size": 3}
    out = _run(rest, ["queue", "size", "my-app"], data)
    lines = out.lower().splitlines()
    assert any("queue" in line and "3" in line for line in lines)
    assert "active" not in out.lower()

    out = _run(rest, ["queue", "size", "my-app", "--json"], data)
    assert json.loads(out) == {"size": 3}


def test_flush_reports_scope_and_sends_caller_filter(rest):
    out = _run(
        rest,
        ["queue", "flush", "my-app", "--caller-user-id", "caller-1"],
        {},
    )

    (request,) = rest.requests
    assert request.method == "DELETE"
    assert request.url.path == "/applications/owner/my-app/queue"
    assert request.url.params["caller_user_id"] == "caller-1"
    text = out.lower()
    assert "waiting" in text
    assert "running" in text
    assert "not cancelled" in text
    assert "older servers" in text
    assert "runner" in text
    assert "/requests/<request-id>/cancel" in out

from http import HTTPStatus
from types import SimpleNamespace

import httpx
import pytest

from fal.api.api import FalServerlessError
from fal.api.client import SyncServerlessClient


@pytest.fixture
def rest(monkeypatch):
    state = SimpleNamespace(requests=[], responses=[])
    transport = httpx.MockTransport(
        lambda request: state.requests.append(request) or state.responses.pop(0)
    )
    real = httpx.Client
    monkeypatch.setattr(
        httpx, "Client", lambda **kwargs: real(transport=transport, **kwargs)
    )
    monkeypatch.setenv("FAL_KEY", "k:s")
    monkeypatch.delenv("FAL_USER_ID", raising=False)
    monkeypatch.delenv("FAL_APP_ALIAS", raising=False)
    return state


def test_invalidates_current_app_from_runner_env(rest, monkeypatch):
    monkeypatch.setenv("FAL_USER_ID", "github|123")
    monkeypatch.setenv("FAL_APP_ALIAS", "my-app--staging")
    rest.responses = [httpx.Response(200, json={"checkpoint_generation": 3})]
    generation = SyncServerlessClient(
        host="api.example.com"
    ).apps.invalidate_checkpoints()
    assert generation == 3
    (request,) = rest.requests
    assert request.method == "POST"
    assert request.url.raw_path == (
        b"/applications/github%7C123/my-app--staging/checkpoints/invalidate"
    )
    assert request.headers["authorization"] == "Key k:s"


@pytest.mark.parametrize(
    "env, alias", [(None, "my-app"), ("staging", "my-app--staging")]
)
def test_invalidates_named_app_for_current_user(rest, monkeypatch, env, alias):
    monkeypatch.setattr(
        "fal.sdk.get_credentials",
        lambda **kwargs: SimpleNamespace(
            to_headers=lambda: {
                "Authorization": "Bearer token",
                "X-Fal-User-Id": "team-id",
            }
        ),
    )
    monkeypatch.setattr(
        "fal.api.deploy._get_user",
        lambda rest_client: SimpleNamespace(username="alice"),
    )
    rest.responses = [httpx.Response(200, json={"checkpoint_generation": 1})]
    SyncServerlessClient(
        host="api.example.com", team="team"
    ).apps.invalidate_checkpoints("my-app", environment_name=env)
    (invalidate,) = rest.requests
    assert str(invalidate.url) == (
        f"https://rest.example.com/applications/alice/{alias}/checkpoints/invalidate"
    )
    assert invalidate.headers["authorization"] == "Bearer token"
    assert invalidate.headers["x-fal-user-id"] == "team-id"


@pytest.mark.parametrize(
    "status, detail",
    [
        (HTTPStatus.UNAUTHORIZED, "Not authenticated"),
        (HTTPStatus.FORBIDDEN, "Insufficient permissions: serverless:apps:write"),
        (HTTPStatus.NOT_FOUND, "Application my-app not found."),
    ],
)
def test_surfaces_auth_and_application_errors(rest, monkeypatch, status, detail):
    monkeypatch.setenv("FAL_USER_ID", "u")
    monkeypatch.setenv("FAL_APP_ALIAS", "my-app")
    rest.responses = [httpx.Response(status, json={"detail": detail})]
    with pytest.raises(FalServerlessError) as exc_info:
        SyncServerlessClient().apps.invalidate_checkpoints()
    assert str(exc_info.value) == f"Failed to invalidate checkpoints: {status} {detail}"


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(200, content=b"not json"),
        httpx.Response(200, json={}),
        httpx.Response(200, json={"checkpoint_generation": 0}),
        httpx.Response(200, json={"checkpoint_generation": "1"}),
        httpx.Response(200, json={"checkpoint_generation": True}),
    ],
)
def test_rejects_invalid_generation(rest, monkeypatch, response):
    monkeypatch.setenv("FAL_USER_ID", "u")
    monkeypatch.setenv("FAL_APP_ALIAS", "app")
    rest.responses = [response]
    with pytest.raises(FalServerlessError, match="invalid checkpoint_generation"):
        SyncServerlessClient().apps.invalidate_checkpoints()


@pytest.mark.parametrize(
    "app_name, environment_name, env",
    [
        (None, None, {}),
        (None, None, {"FAL_APP_ALIAS": "my-app"}),
        (None, None, {"FAL_USER_ID": "u"}),
        ("", None, {}),
    ],
)
def test_rejects_bad_app_identity(rest, monkeypatch, app_name, environment_name, env):
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    with pytest.raises(ValueError):
        SyncServerlessClient().apps.invalidate_checkpoints(
            app_name, environment_name=environment_name
        )
    assert rest.requests == []

import json
from http import HTTPStatus
from io import BytesIO, TextIOWrapper
from types import SimpleNamespace

import httpx
import pytest
from rich.console import Console

from fal.api.api import FalServerlessError
from fal.api.client import SyncServerlessClient
from fal.cli.main import parse_args
from fal.exceptions import (
    VolumeAccountNotEligibleError,
    VolumeAlreadyExistsError,
    VolumeControlPlaneUnavailableError,
    VolumeInUseError,
    VolumeInvalidMountPathError,
    VolumeInvalidNameError,
    VolumeNotFoundError,
)
from fal.sdk import FalServerlessKeyCredentials
from fal.volumes import Volume, normalize_volumes


def test_volume_name_is_canonical_lowercase():
    assert Volume("My.Vol_1-x").name == "my.vol_1-x"


@pytest.mark.parametrize("name", ["", "-lead", "has space", "a" * 33, "é", 5])
def test_volume_rejects_invalid_name(name):
    with pytest.raises(VolumeInvalidNameError) as exc_info:
        Volume(name)
    assert exc_info.value.reason == "VOLUME_INVALID_NAME"
    assert exc_info.value.http_status is None
    assert isinstance(exc_info.value, ValueError)


def test_normalize_volumes_accepts_volume_and_str():
    assert normalize_volumes({"/a": Volume("A"), "/b": "B"}) == {"/a": "a", "/b": "b"}


@pytest.mark.parametrize("path", ["/", "/a/b", "a", "/.", "/..", "/a/", "/a b"])
def test_normalize_volumes_rejects_mount_path(path):
    with pytest.raises(VolumeInvalidMountPathError) as exc_info:
        normalize_volumes({path: "vol"})
    assert exc_info.value.mount_path == path


def test_normalize_volumes_rejects_more_than_max():
    volumes = {f"/v{i}": "vol" for i in range(6)}
    with pytest.raises(VolumeInvalidMountPathError, match="At most 5 volumes"):
        normalize_volumes(volumes)
    assert len(normalize_volumes(dict(list(volumes.items())[:5]))) == 5


@pytest.mark.parametrize("volumes", [["/a"], {"/a": 1}, {"/a": None}])
def test_normalize_volumes_rejects_shape(volumes):
    with pytest.raises(ValueError):
        normalize_volumes(volumes)


@pytest.fixture
def rest(monkeypatch):
    """Serve the REST volumes endpoint through an httpx mock transport."""
    state = SimpleNamespace(
        requests=[],
        response=httpx.Response(HTTPStatus.CREATED, json={"name": "my-volume"}),
    )

    def handler(request):
        state.requests.append(request)
        return state.response

    real_client = httpx.Client

    def mock_client(**kwargs):
        state.client_kwargs = kwargs
        return real_client(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(httpx, "Client", mock_client)
    monkeypatch.setattr(
        "fal.sdk.get_credentials",
        lambda **kwargs: FalServerlessKeyCredentials("k", "s"),
    )
    return state


def _error_response(status, content):
    return httpx.Response(status, content=content)


def test_create_volume_returns_canonical_name(rest):
    name = SyncServerlessClient(host="api.example.com").volumes.create("My-Volume")

    assert name == "my-volume"
    (request,) = rest.requests
    assert request.method == "POST"
    assert str(request.url) == "https://rest.example.com/volumes/"
    assert json.loads(request.content) == {"name": "my-volume"}
    assert request.headers["authorization"] == "Key k:s"
    assert rest.client_kwargs["follow_redirects"] is True


@pytest.mark.parametrize("group", ["volume", "volumes"])
def test_delete_volume_cli(rest, capsys, group):
    rest.response = httpx.Response(204)
    args = parse_args([group, "delete", "My-Volume", "--host", "api.example.com"])
    args.console = Console(color_system=None)
    args.func(args)

    assert capsys.readouterr().out == "Deleted volume 'my-volume'\n"
    (request,) = rest.requests
    assert request.method == "DELETE"
    assert str(request.url) == "https://rest.example.com/volumes/my-volume"
    assert request.headers["authorization"] == "Key k:s"


@pytest.mark.parametrize(
    ("status", "reason", "expected"),
    [
        (404, "VOLUME_NOT_FOUND", VolumeNotFoundError),
        (409, "VOLUME_IN_USE", VolumeInUseError),
    ],
)
def test_delete_volume_maps_known_reason(rest, status, reason, expected):
    rest.response = httpx.Response(status, json={"detail": "nope", "reason": reason})
    with pytest.raises(expected, match="nope") as exc_info:
        SyncServerlessClient().volumes.delete("My-Volume")
    assert exc_info.value.volume_name == "my-volume"
    assert exc_info.value.http_status == status


def test_delete_volume_rejects_path_before_request(rest):
    with pytest.raises(VolumeInvalidNameError):
        SyncServerlessClient().volumes.delete("../other")
    assert rest.requests == []


@pytest.mark.parametrize("names", [[], ["cache", "models"]])
def test_list_volumes(rest, names):
    rest.response = httpx.Response(200, json=[{"name": name} for name in names])

    result = SyncServerlessClient(host="api.example.com").volumes.list()

    assert result == names
    (request,) = rest.requests
    assert request.method == "GET"
    assert str(request.url) == "https://rest.example.com/volumes/"
    assert request.headers["authorization"] == "Key k:s"


@pytest.mark.parametrize("command", ["list", "ls"])
@pytest.mark.parametrize("names", [[], ["cache", "models"]])
@pytest.mark.parametrize("encoding", ["utf-8", "cp1252"])
def test_list_volumes_cli(rest, command, names, encoding):
    rest.response = httpx.Response(200, json=[{"name": name} for name in names])
    args = parse_args(["volumes", command, "--host", "api.example.com"])
    output = BytesIO()
    stream = TextIOWrapper(output, encoding=encoding)
    args.console = Console(file=stream)

    args.func(args)

    stream.flush()
    lines = output.getvalue().decode(encoding).splitlines()
    assert lines[1][1:-1].strip() == "Name"
    assert [line[1:-1].strip() for line in lines[3:-1]] == names
    (request,) = rest.requests
    assert request.method == "GET"
    assert str(request.url) == "https://rest.example.com/volumes/"


def test_list_volumes_maps_known_reason(rest):
    rest.response = httpx.Response(
        409,
        json={"detail": "not eligible", "reason": "VOLUME_ACCOUNT_NOT_ELIGIBLE"},
    )
    with pytest.raises(VolumeAccountNotEligibleError) as exc_info:
        SyncServerlessClient().volumes.list()
    assert exc_info.value.http_status == 409
    assert exc_info.value.message == "not eligible"
    assert exc_info.value.volume_name is None


@pytest.mark.parametrize(
    "response, message",
    [
        (httpx.Response(403, json={"detail": "Forbidden"}), "403 Forbidden"),
        (httpx.Response(502, content=b"bad gateway"), "502 bad gateway"),
    ],
)
def test_list_volumes_generic_error(rest, response, message):
    rest.response = response
    with pytest.raises(FalServerlessError, match=f"Failed to list volumes: {message}"):
        SyncServerlessClient().volumes.list()


def test_create_volume_validates_name_before_request(rest):
    with pytest.raises(VolumeInvalidNameError):
        SyncServerlessClient().volumes.create("bad name")
    assert rest.requests == []


@pytest.mark.parametrize(
    ("status", "reason", "expected"),
    [
        (409, "VOLUME_ALREADY_EXISTS", VolumeAlreadyExistsError),
        (503, "VOLUME_CONTROL_PLANE_UNAVAILABLE", VolumeControlPlaneUnavailableError),
    ],
)
def test_create_volume_maps_known_reason(rest, status, reason, expected):
    rest.response = _error_response(
        status, json.dumps({"detail": "nope", "reason": reason}).encode()
    )
    with pytest.raises(expected) as exc_info:
        SyncServerlessClient().volumes.create("my-volume")
    exc = exc_info.value
    assert exc.message == "nope"
    assert exc.reason == reason
    assert exc.http_status == status
    assert exc.grpc_status is None
    assert exc.volume_name == "my-volume"


def test_create_volume_unknown_reason_is_generic(rest):
    rest.response = _error_response(
        418, json.dumps({"detail": "teapot", "reason": "VOLUME_BREWING"}).encode()
    )
    with pytest.raises(FalServerlessError, match="418 teapot"):
        SyncServerlessClient().volumes.create("my-volume")


def test_create_volume_non_json_error_is_generic(rest):
    rest.response = _error_response(502, b"bad gateway")
    with pytest.raises(FalServerlessError, match="502 bad gateway"):
        SyncServerlessClient().volumes.create("my-volume")

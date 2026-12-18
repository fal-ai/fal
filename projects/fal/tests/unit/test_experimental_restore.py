import sys
from datetime import datetime, timedelta, timezone

import cloudpickle
import httpx
import pytest

import fal.experimental
from fal._serialization import patch_pickle
from fal.experimental import RestoreOutcome, _restore, restore
from fal.toolkit.file.providers import fal as fal_provider


def install_hook(monkeypatch, hook):
    monkeypatch.setattr(sys.modules["__main__"], "checkpoint", hook, raising=False)


def test_skipped_without_runtime_hook(monkeypatch, capsys):
    monkeypatch.delattr(sys.modules["__main__"], "checkpoint", raising=False)
    assert restore() is RestoreOutcome.SKIPPED
    assert "no snapshot runtime" in capsys.readouterr().err


@pytest.mark.parametrize(
    "reply, expected",
    [
        ("resume", RestoreOutcome.SAVED),
        ("restore", RestoreOutcome.RESTORED),
        ("skipped", RestoreOutcome.SKIPPED),
    ],
)
def test_maps_runtime_reply(monkeypatch, reply, expected):
    calls = []

    def hook(timeout):
        calls.append(timeout)
        return reply

    install_hook(monkeypatch, hook)
    assert restore(timeout=42) is expected
    assert calls == [42]


def test_default_timeout(monkeypatch):
    calls = []

    def hook(timeout):
        calls.append(timeout)
        return "skipped"

    install_hook(monkeypatch, hook)
    restore()
    assert calls == [_restore.DEFAULT_TIMEOUT]


def test_outcome_compares_and_prints_as_string():
    assert RestoreOutcome.RESTORED == "restore"
    assert str(RestoreOutcome.RESTORED) == "restore"
    assert f"{RestoreOutcome.SKIPPED}" == "skipped"


@pytest.mark.parametrize(
    "error",
    [
        TimeoutError("Checkpoint timed out"),
        RuntimeError("Checkpoint failed"),
        ConnectionRefusedError(),
    ],
)
def test_runtime_errors_become_skipped(monkeypatch, capsys, error):
    def hook(timeout):
        raise error

    install_hook(monkeypatch, hook)
    assert restore() is RestoreOutcome.SKIPPED
    assert repr(error) in capsys.readouterr().err


def test_unknown_reply_becomes_skipped(monkeypatch, capsys):
    install_hook(monkeypatch, lambda timeout: "corrupt")
    assert restore() is RestoreOutcome.SKIPPED
    assert "'corrupt'" in capsys.readouterr().err


def valid_token():
    return fal_provider.FalV3Token(
        token="t",
        token_type="Bearer",
        base_upload_url="https://upload.example.com",
        expires_at=datetime.now(timezone.utc) + timedelta(hours=2),
    )


@pytest.mark.parametrize(
    "reply, invalidated",
    [("restore", True), ("resume", False), ("skipped", False)],
)
def test_restored_runner_drops_cached_cdn_token(monkeypatch, reply, invalidated):
    manager = fal_provider.fal_v3_token_manager
    monkeypatch.setattr(manager, "_token", valid_token())
    install_hook(monkeypatch, lambda timeout: reply)

    restore()

    assert manager._token.is_expired() is invalidated


def test_restored_runner_drops_cached_http_client(monkeypatch):
    install_hook(monkeypatch, lambda timeout: "restore")
    cleared = []
    monkeypatch.setattr(
        _restore._get_http_client, "cache_clear", lambda: cleared.append(True)
    )

    restore()

    assert cleared == [True]


def test_restored_runner_refreshes_fal_client_credentials(monkeypatch):
    fal_client = pytest.importorskip("fal_client")
    client_module = pytest.importorskip("fal_client.client")
    seen = []

    def handler(request):
        assert request.url.host.endswith(".invalid")
        seen.append(request.headers["Authorization"])
        return httpx.Response(200, json={"status": "IN_QUEUE", "queue_position": 1})

    http_client = httpx.Client

    def mock_client(*args, **kwargs):
        if kwargs.get("transport") is None:
            kwargs["transport"] = httpx.MockTransport(handler)
        return http_client(*args, **kwargs)

    monkeypatch.setattr(client_module.httpx, "Client", mock_client)
    monkeypatch.setattr(client_module, "QUEUE_URL_FORMAT", "https://queue.fal.invalid/")
    monkeypatch.setattr(fal_client, "sync_client", fal_client.SyncClient())

    monkeypatch.setenv("FAL_KEY", "old-key")
    fal_client.sync_client.status("fal-ai/test", "request-id")
    monkeypatch.setenv("FAL_KEY", "new-key")
    install_hook(monkeypatch, lambda timeout: "restore")
    assert restore() is RestoreOutcome.RESTORED
    if not hasattr(fal_client, "_reset_sdk_state"):
        pytest.skip("installed fal_client lacks restore reset hook")
    fal_client.sync_client.status("fal-ai/test", "request-id")
    assert seen == ["Key old-key", "Key new-key"]


def test_restore_does_not_import_fal_client(monkeypatch):
    monkeypatch.delitem(sys.modules, "fal_client", raising=False)
    install_hook(monkeypatch, lambda timeout: "restore")

    restore()

    assert "fal_client" not in sys.modules


def test_exported_from_experimental_namespace():
    assert set(fal.experimental.__all__) == {"RestoreOutcome", "restore"}


def test_pickles_without_cli_dependencies():
    # Runners do not install the SDK's CLI dependencies.
    patch_pickle()
    assert b"rich" not in cloudpickle.dumps(restore)

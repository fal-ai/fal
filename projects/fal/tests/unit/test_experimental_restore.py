import io
import subprocess
import sys
from datetime import datetime, timedelta, timezone

import cloudpickle
import pytest

import fal.experimental
from fal._serialization import patch_pickle
from fal.experimental import RestoreOutcome, _restore, restore
from fal.toolkit.file.providers import fal as fal_provider


def install_hook(monkeypatch, hook):
    monkeypatch.setattr(sys.modules["__main__"], "checkpoint", hook, raising=False)
    # Keep the outcome independent of the machine running the tests.
    monkeypatch.setattr(_restore, "_gpu_and_free_memory", lambda: None)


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


def test_skipped_outcome_carries_latest_reason(monkeypatch, capsys):
    install_hook(monkeypatch, lambda timeout: "skipped")
    outcome = restore()
    assert outcome.reason == "a snapshot already exists"
    assert outcome.reason in capsys.readouterr().err

    monkeypatch.setattr(_restore, "_gpu_and_free_memory", lambda: (241.2, 218.8))
    outcome = restore()
    assert outcome is RestoreOutcome.SKIPPED
    assert "only 218.8 GiB is available" in outcome.reason


@pytest.mark.parametrize("reply", ["resume", "restore"])
def test_other_outcomes_have_no_reason(monkeypatch, reply):
    install_hook(monkeypatch, lambda timeout: "skipped")
    restore()
    install_hook(monkeypatch, lambda timeout: reply)
    assert restore().reason is None


def test_unknown_reply_becomes_skipped(monkeypatch, capsys):
    install_hook(monkeypatch, lambda timeout: "corrupt")
    assert restore() is RestoreOutcome.SKIPPED
    assert "'corrupt'" in capsys.readouterr().err


@pytest.mark.parametrize(
    "memory, expected",
    [
        ((241.2, 218.8), RestoreOutcome.SKIPPED),
        ((217.2, 218.8), RestoreOutcome.SKIPPED),
        ((215.2, 218.8), RestoreOutcome.SAVED),
        (None, RestoreOutcome.SAVED),
    ],
)
def test_skips_when_gpu_memory_exceeds_ram(monkeypatch, capsys, memory, expected):
    calls = []

    def hook(timeout):
        calls.append(timeout)
        return "resume"

    install_hook(monkeypatch, hook)
    monkeypatch.setattr(_restore, "_gpu_and_free_memory", lambda: memory)

    assert restore() is expected
    skipped = expected is RestoreOutcome.SKIPPED
    assert bool(calls) is not skipped
    assert ("GiB is available" in capsys.readouterr().err) is skipped


def test_sums_memory_of_all_gpus(monkeypatch):
    monkeypatch.setattr(
        _restore.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args, 0, "1024\n2048\n"),
    )
    monkeypatch.setattr(
        "builtins.open",
        lambda path: io.StringIO("MemTotal: 9 kB\nMemAvailable: 4194304 kB\n"),
    )
    assert _restore._gpu_and_free_memory() == (3.0, 4.0)


def test_memory_is_unknown_without_gpu_tools(monkeypatch):
    def missing(*args, **kwargs):
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(_restore.subprocess, "run", missing)
    assert _restore._gpu_and_free_memory() is None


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


def test_exported_from_experimental_namespace():
    assert set(fal.experimental.__all__) == {"RestoreOutcome", "restore"}


def test_pickles_without_cli_dependencies():
    # Runners do not install the SDK's CLI dependencies.
    patch_pickle()
    assert b"rich" not in cloudpickle.dumps(restore)

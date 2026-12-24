import json
import os
import subprocess
import sys
import time
from datetime import timedelta
from pathlib import Path
from unittest.mock import MagicMock

import httpx
import pytest

from fal import flags
from fal.dev import config
from fal.dev.account import Account
from fal.dev.box import BoxState
from fal.dev.dash import model
from fal.dev.dash.model import (
    Cost,
    Poller,
    Snapshot,
    fetch_cost,
    idle_view,
    parse_probe,
    probe_command,
)
from fal.sdk import RunnerState

FIXTURES = Path(__file__).with_name("fixtures")
REMOTE = Path(model.__file__).parents[1] / "remote"
NOW = 1762380000.0


@pytest.fixture(autouse=True)
def no_usage_calls(monkeypatch):
    """The poller asks the platform for the cost in a thread; never in tests."""
    monkeypatch.setattr(model, "fetch_cost", lambda box, uptime: None)


def _probe(**changes) -> dict:
    probe = json.loads((FIXTURES / "probe_running.json").read_text())
    for key, value in changes.items():
        if isinstance(value, dict) and isinstance(probe.get(key), dict):
            probe[key] = {**probe[key], **value}
        else:
            probe[key] = value
    return probe


def _runner(state=RunnerState.RUNNING, uptime=3600, runner_id="runner-abc"):
    runner = MagicMock()
    runner.runner_id = runner_id
    runner.state = state
    runner.uptime = timedelta(seconds=uptime)
    runner.machine_type = "GPU-H100"
    return runner


def _state(code="running", runner_id="runner-abc") -> BoxState:
    app = MagicMock(min_concurrency=1, machine_types=["GPU-H100"])
    return BoxState(
        code, app, None if code == "stopped" else _runner(runner_id=runner_id)
    )


class FakeDashBox:
    name = "demo"
    app = "sandbox-demo"
    account = Account(None, False, via_key=True)
    host = None
    known_owner = None

    def owner(self):
        return None

    def __init__(self, probe=None, code="running"):
        self.probe = probe or _probe()
        self.code = code
        self.runner_id = "runner-abc"
        self.run_calls = []

    def auth_headers(self):
        return {"Authorization": "Key k"}

    def state(self):
        return _state(self.code, self.runner_id)

    def run(self, runner_id, command, *, timeout=None, until=None):
        self.run_calls.append((command, until))
        out = f"notice from the shell\n{json.dumps(self.probe)}\n{config.PROBE_END}\n"
        return 0, out


def _snapshot(probe=None, code="running", **changes) -> Snapshot:
    box = FakeDashBox(probe, code)
    return Snapshot(
        state=box.state(),
        state_at=NOW,
        probe=box.probe if code == "running" else None,
        probe_at=NOW,
        **changes,
    )


def test_parse_probe_skips_noise_and_stops_at_marker():
    probe = _probe()
    out = f'banner\n{json.dumps(probe)}\n{config.PROBE_END}\n{{"late": true}}\n'
    assert parse_probe(out) == probe
    with pytest.raises(ValueError):
        parse_probe("no json here")


def test_parse_probe_raises_on_probe_error():
    with pytest.raises(ValueError, match="probe failed"):
        parse_probe('{"probe_error": "boom"}\n' + config.PROBE_END)


def test_idle_view_reads_the_watchdogs_published_state():
    view = idle_view(_probe(), NOW)
    assert view.watchdog == "on"
    # The watchdog last saw terminal input 2 minutes ago.
    assert view.last_active == NOW - 120
    assert view.remaining_seconds == 58 * 60
    assert view.reasons == ["terminal input"]
    assert view.active_now == []


def test_idle_view_shows_what_is_awake_right_now():
    probe = _probe(
        activity={"ssh_sessions": 2, "gpu_busy": True},
        idle_state={"last_active": NOW - 600, "idle_minutes": 30, "reasons": []},
    )
    view = idle_view(probe, NOW)
    assert view.active_now == ["2 SSH session(s)", "GPU busy"]
    assert view.remaining_seconds == 20 * 60


def test_idle_view_has_no_countdown_before_the_first_watchdog_tick():
    view = idle_view(_probe(idle_state=None), NOW)
    assert view.remaining_seconds is None


def test_idle_view_detects_watchdog_off():
    probe = _probe(
        admin_key_set=False,
        warnings=["FAL_SANDBOX_ADMIN_KEY is not set, so idle shutdown is off."],
    )
    assert idle_view(probe, NOW).watchdog == "off"


def test_poller_runs_one_exec_per_refresh():
    box = FakeDashBox()
    poller = Poller(box)
    poller.poll_once()
    poller.poll_once()
    assert len(box.run_calls) == 2
    command, until = box.run_calls[0]
    assert command[:2] == ["sh", "-c"]
    assert command[3] == f"{config.PROBE_DIR}/probe.py"
    assert json.loads(command[4]) == {
        "workspace": "/data/devboxes/demo",
        "check_dirty": True,
    }
    assert until == config.PROBE_END.encode()
    assert json.loads(box.run_calls[1][0][4])["check_dirty"] is False
    snapshot = poller.snapshot
    assert snapshot.probe["admin_key_set"] is True
    assert snapshot.errors == {}


def test_poller_keeps_last_dirty_answer_between_checks():
    box = FakeDashBox()
    poller = Poller(box)
    poller.poll_once()
    box.probe = _probe(work={"dirty": None})
    poller.poll_once()
    assert poller.snapshot.probe["work"]["dirty"] is True


def test_poller_reports_probe_errors_without_crashing():
    box = FakeDashBox()
    box.run = lambda *a, **k: (1, "python3: not found")
    poller = Poller(box)
    poller.poll_once()
    assert "no status" in poller.snapshot.errors["probe"]


def test_poller_skips_exec_when_box_is_stopped():
    box = FakeDashBox(code="stopped")
    poller = Poller(box)
    poller.poll_once()
    assert box.run_calls == []


def test_poller_drops_probe_when_box_stops():
    box = FakeDashBox()
    poller = Poller(box)
    poller.poll_once()
    box.code = "stopped"
    poller.poll_once()
    assert poller.snapshot.probe is None


def test_probe_command_names_the_boxs_workspace():
    command = probe_command(FakeDashBox(), check_dirty=False)

    assert command[3] == "/usr/local/lib/devbox-probe/probe.py"
    assert json.loads(command[4])["workspace"] == "/data/devboxes/demo"


@pytest.mark.skipif(os.name == "nt", reason="the probe runs on the Linux sandbox")
def test_probe_script_reads_box_state(tmp_path):
    """Run the real probe, installed like the box does, against a fake box layout."""
    workspace = tmp_path / "devboxes" / "demo"
    transcripts = workspace / ".home" / ".claude" / "projects" / "p"
    transcripts.mkdir(parents=True)
    (transcripts / "s.jsonl").write_text("{}\n")
    (workspace / "work.tar.zst").write_bytes(b"x" * 2048)
    (workspace / "work.lease").write_text("someone-else active 1762380000\n")
    work = tmp_path / "work"
    work.mkdir()
    stamp = tmp_path / "save-stamp"
    stamp.touch()
    (work / "new.py").write_text("print(1)\n")
    hold = tmp_path / "hold"
    hold.write_text("9999999999\n")
    warning = tmp_path / "warning"
    warning.write_text(
        "sandbox: FAL_SANDBOX_ADMIN_KEY is not set, idle shutdown is off.\n"
    )
    overrides = {
        "LOCAL_WORK": work,
        "SAVE_STAMP": stamp,
        "HOLD_FILE": hold,
        "WARNING_FILE": warning,
        "IDLE_STATE_FILE": tmp_path / "missing.json",
        "ADMIN_KEY_SECRET": "FAL_DEV_DASH_TEST_UNSET_KEY",
        "CLAUDE_TMUX_SESSION": "fal-dev-dash-test-no-such-session",
    }
    install = tmp_path / "probe"
    install.mkdir()
    (install / "probe.py").write_text((REMOTE / "probe.py").read_text())
    (install / "signals.py").write_text((REMOTE / "signals.py").read_text())
    (install / "config.py").write_text(
        Path(config.__file__).read_text()
        + "".join(f"{name} = {str(value)!r}\n" for name, value in overrides.items())
    )
    settings = {"workspace": str(workspace), "check_dirty": True}
    out = subprocess.run(
        [sys.executable, str(install / "probe.py"), json.dumps(settings)],
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    ).stdout
    probe = parse_probe(out)
    assert probe["activity"]["held"] is True
    assert probe["activity"]["last_claude_activity"]
    assert probe["admin_key_set"] is False
    assert probe["warnings"] == [
        "FAL_SANDBOX_ADMIN_KEY is not set, idle shutdown is off."
    ]
    assert probe["claude_running"] is False
    assert probe["idle_state"] is None
    assert probe["work"]["snapshot"]["size"] == 2048
    assert probe["work"]["lease"]["owner"] == "someone-else"
    assert probe["work"]["lease"]["mine"] is False
    assert probe["work"]["dirty"] is True
    assert idle_view(probe, probe["now"]).watchdog == "off"


def test_published_idle_state_is_what_the_dash_reads(monkeypatch, tmp_path):
    import runpy

    from fal.dev.box import BOX_APP

    module = runpy.run_path(str(BOX_APP))
    path = tmp_path / "idle.json"
    monkeypatch.setattr(config, "IDLE_STATE_FILE", str(path))
    module["_publish_idle_state"](NOW - 600, ["terminal input"])

    view = idle_view(_probe(idle_state=json.loads(path.read_text())), NOW)
    assert view.reasons == ["terminal input"]
    assert view.remaining_seconds == 60 * 60 - 600


def test_fetch_cost_sums_the_runs_usage(monkeypatch):
    seen = {}

    def get(url, **kwargs):
        seen.update(url=url, **kwargs)
        rows = [
            {"cost": 3.0, "unit_price": 0.00125, "is_surge": False},
            {"cost": 0.5, "unit_price": 0.0025, "is_surge": True},
        ]
        return httpx.Response(
            200, json={"summary": rows}, request=httpx.Request("GET", url)
        )

    monkeypatch.setattr(httpx, "get", get)
    box = FakeDashBox()

    cost = fetch_cost(box, runner_uptime=7200)

    assert cost == Cost(spent=3.5, per_hour=pytest.approx(4.5))
    assert seen["url"] == f"{flags.PLATFORM_URL}/serverless/usage"
    assert seen["params"]["app"] == "sandbox-demo"
    assert seen["params"]["expand"] == "summary"
    assert seen["headers"] == {"Authorization": "Key k"}


def test_fetch_cost_has_no_rate_before_usage_shows_up(monkeypatch):
    monkeypatch.setattr(
        httpx,
        "get",
        lambda url, **kw: httpx.Response(
            200, json={"summary": []}, request=httpx.Request("GET", url)
        ),
    )

    assert fetch_cost(FakeDashBox(), 60) == Cost(spent=0, per_hour=None)


@pytest.mark.parametrize("status", [401, 403])
def test_fetch_cost_is_none_without_billing_access(monkeypatch, status):
    monkeypatch.setattr(
        httpx,
        "get",
        lambda url, **kw: httpx.Response(status, request=httpx.Request("GET", url)),
    )

    assert fetch_cost(FakeDashBox(), 60) is None


def test_refresh_cost_hides_the_line_without_access_and_survives_errors(monkeypatch):
    poller = Poller(FakeDashBox())
    poller.update(state=_state(), state_at=time.time())

    monkeypatch.setattr(model, "fetch_cost", lambda box, uptime: None)
    poller.refresh_cost()
    assert poller.snapshot.cost_hidden

    monkeypatch.setattr(model, "fetch_cost", lambda box, uptime: Cost(1.0, 2.0))
    poller.refresh_cost()
    assert poller.snapshot.cost == Cost(1.0, 2.0)
    assert not poller.snapshot.cost_hidden

    def fail(box, uptime):
        raise httpx.ConnectError("down")

    monkeypatch.setattr(model, "fetch_cost", fail)
    poller.refresh_cost()
    assert poller.snapshot.cost == Cost(1.0, 2.0)
    assert "down" in poller.snapshot.errors["cost"]

    # Asking again a minute later recovers, also from a hidden line.
    monkeypatch.setattr(model, "fetch_cost", lambda box, uptime: Cost(2.0, 2.0))
    poller.refresh_cost()
    assert poller.snapshot.errors == {}


def test_a_failed_cost_lookup_on_another_host_names_the_platform_url(monkeypatch):
    box = FakeDashBox()
    box.host = "api.dev.example"
    poller = Poller(box)
    poller.poll_once()

    def fail(box, uptime):
        raise RuntimeError("down")

    monkeypatch.setattr(model, "fetch_cost", fail)
    poller.refresh_cost()
    assert "FAL_PLATFORM_URL" in poller.snapshot.errors["cost"]


def test_a_failed_first_cost_lookup_shows_nothing_rather_than_stale():
    poller = Poller(FakeDashBox())
    poller.update(state=_state(), state_at=time.time())

    def fail(box, uptime):
        raise httpx.ConnectError("down")

    model.fetch_cost = fail
    poller.refresh_cost()

    assert poller.snapshot.cost is None
    assert "down" in poller.snapshot.errors["cost"]


def test_cost_follows_the_runner_across_a_down_and_up(monkeypatch):
    box = FakeDashBox()
    poller = Poller(box)
    monkeypatch.setattr(model, "fetch_cost", lambda box, uptime: Cost(9.0, 4.5))
    poller.poll_once()
    poller.refresh_cost()
    assert poller.snapshot.cost == Cost(9.0, 4.5)

    # Down: the cost of the old run goes with it.
    box.code = "stopped"
    poller.poll_once()
    assert poller.snapshot.cost is None

    # Up again on another runner: the old run's cost is not this one's.
    box.code = "running"
    box.runner_id = "runner-new"
    poller.poll_once()
    assert poller.snapshot.cost is None
    assert poller.snapshot.cost_runner == "runner-new"


def test_prime_fetches_the_cost_once(monkeypatch):
    calls = []
    monkeypatch.setattr(
        model, "fetch_cost", lambda box, uptime: calls.append(1) or Cost(1.0, 2.0)
    )
    poller = Poller(FakeDashBox())

    poller.prime()

    assert len(calls) == 1
    assert poller.snapshot.cost == Cost(1.0, 2.0)


def test_error_text_cannot_drive_the_terminal():
    assert "\x1b" not in model._short(RuntimeError("a\x1b[2Jb"))


def test_a_box_without_the_probe_answers_at_once_and_says_to_redeploy(tmp_path):
    command = probe_command(FakeDashBox(), check_dirty=False)
    command[3] = str(tmp_path / "no-such-probe.py")

    done = subprocess.run(
        command, capture_output=True, text=True, timeout=10, check=False
    )

    assert done.returncode == 1
    assert config.PROBE_END in done.stdout
    with pytest.raises(ValueError, match="predates the dashboard probe"):
        parse_probe(done.stdout)


def test_probe_output_from_another_version_is_an_error_not_a_crash():
    old = _probe()
    del old["claude_running"]
    with pytest.raises(ValueError, match="another fal version"):
        parse_probe(json.dumps(old))
    short = _probe()
    del short["activity"]["held"]
    with pytest.raises(ValueError, match="another fal version"):
        parse_probe(json.dumps(short))

import io
import json
import os
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from dev.fakes import make_box, make_runner
from fal.dev import box as box_module
from fal.dev import config, state
from fal.dev.account import Account
from fal.dev.box import BOX_APP, _HoldUntilMarker, fal_spec, newest_live, ssh_config
from fal.dev.errors import DevError
from fal.sdk import RunnerState

box_side = pytest.mark.skipif(
    os.name == "nt", reason="runs a script that only ever executes on the Linux sandbox"
)


@pytest.fixture
def ssh_proxy_allowed(monkeypatch):
    # `ssh-proxy` refuses Windows by design; these tests cover what it does elsewhere.
    monkeypatch.setattr(box_module, "_is_windows", lambda: False)


@pytest.fixture(autouse=True)
def state_dir(monkeypatch, tmp_path):
    """A deploy remembers the box's secrets; never in the real home."""
    monkeypatch.setattr(state, "STATE_DIR", tmp_path / "state")


@pytest.mark.parametrize(
    "version, expected",
    [
        ("1.84.0", "fal==1.84.0"),
        ("1.84.1.dev3+g1234abc", "fal"),
        ("1.85.0rc1", "fal"),
        ("not-a-version", "fal"),
    ],
)
def test_fal_spec(version, expected):
    assert fal_spec(version) == expected


def test_newest_live_skips_stopped_runners():
    runners = [
        make_runner("old", uptime=500),
        make_runner("dead", RunnerState.DEAD, uptime=1),
        make_runner("new", RunnerState.IDLE, uptime=10),
    ]

    assert [r.runner_id for r in newest_live(runners)] == ["new", "old"]


@pytest.mark.parametrize(
    "runners, min_concurrency, expected",
    [
        ([make_runner("r1")], 1, "running"),
        ([make_runner("r1", RunnerState.IDLE)], 0, "stopping"),
        ([make_runner("r1", RunnerState.DRAINING)], 0, "stopping"),
        ([make_runner("r1", RunnerState.DOCKER_PULL)], 1, "starting"),
        ([make_runner("r1", RunnerState.CRASH_BACKOFF)], 1, "failed"),
        ([make_runner("r1", RunnerState.DEAD)], 0, "stopped"),
        ([], 0, "stopped"),
    ],
)
def test_state_classifies_the_box(runners, min_concurrency, expected):
    assert make_box(runners, min_concurrency).state().code == expected


def test_state_picks_the_newest_live_runner_and_its_machine_type():
    box = make_box([make_runner("old", uptime=900), make_runner("new", uptime=30)])

    state = box.state()

    assert state.runner.runner_id == "new"
    assert state.machine_type == "GPU-H100"
    assert make_box([]).state().machine_type == "GPU-H100"


def test_run_returns_the_exit_code_and_output(monkeypatch):
    def fake_session(client, runner_id, command, **kwargs):
        assert (runner_id, command, kwargs["interactive"]) == ("r1", ["ls"], False)
        assert kwargs["console"] is None
        kwargs["stdout"].write(b"a\xffb")
        return 3

    monkeypatch.setattr(box_module, "shell_session", fake_session)

    assert make_box().run("r1", ["ls"]) == (3, "a\ufffdb")


def test_run_turns_connection_errors_into_a_dev_error(monkeypatch):
    import grpc

    class Failure(grpc.RpcError):
        def __init__(self, code):
            self._code = code

        def code(self):
            return self._code

        def details(self):
            return "no route"

    def fail(*args, **kwargs):
        raise Failure(grpc.StatusCode.UNAVAILABLE)

    monkeypatch.setattr(box_module, "shell_session", fail)

    with pytest.raises(DevError, match="no route"):
        make_box().run("r1", ["ls"])


def test_run_reuses_its_connection_and_rebuilds_it_once_after_expiry(monkeypatch):
    import grpc

    class Expired(grpc.RpcError):
        def code(self):
            return grpc.StatusCode.UNAUTHENTICATED

        def details(self):
            return "expired"

    box = make_box()
    stubs = []
    box.client._create_host.side_effect = lambda: (
        stubs.append(MagicMock()) or MagicMock(_connection=MagicMock(stub=stubs[-1]))
    )
    used = []

    def session(client, runner_id, command, **kwargs):
        used.append((kwargs["stub"], kwargs["timeout"]))
        if len(used) == 1:
            raise Expired()
        return 0

    monkeypatch.setattr(box_module, "shell_session", session)

    assert box.run("r1", ["ls"]) == (0, "")
    assert box.run("r1", ["ls"]) == (0, "")

    assert len(stubs) == 2
    assert [stub for stub, _ in used] == [stubs[0], stubs[1], stubs[1]]
    assert used[0][1] == box_module.RUN_TIMEOUT_SECONDS


def test_require_runner():
    assert make_box([make_runner("r1")]).require_runner() == "r1"
    with pytest.raises(DevError, match="is stopped"):
        make_box([]).require_runner()
    with pytest.raises(DevError, match="starting, not ready"):
        make_box([make_runner("r1", state=RunnerState.PENDING)]).require_runner()
    with pytest.raises(DevError, match="shutting down"):
        make_box([make_runner("r1")], min_concurrency=0).require_runner()


def test_ssh_proxy_on_windows_does_not_start_the_box(monkeypatch):
    monkeypatch.setattr(box_module, "_is_windows", lambda: True)
    box = make_box([], min_concurrency=0)
    box.start = MagicMock()
    with pytest.raises(DevError, match="Windows"):
        box.ssh_proxy(timeout=1)
    box.start.assert_not_called()
    box.client.apps.scale.assert_not_called()


@pytest.mark.parametrize(
    "runners, min_concurrency, deployed, expected",
    [
        (
            [make_runner("r1")],
            1,
            True,
            "demo  RUNNING  app: sandbox-demo  1x GPU-H100  up ",
        ),
        ([make_runner("r1")], 0, True, "demo  STOPPING  app: sandbox-demo"),
        (
            [make_runner("r1", RunnerState.DRAINING)],
            0,
            True,
            "demo  STOPPING  app: sandbox-demo",
        ),
        (
            [make_runner("r1", RunnerState.PENDING)],
            1,
            True,
            "demo  STARTING  app: sandbox-demo  waiting for a runner (queued)",
        ),
        (
            [make_runner("r1", RunnerState.CRASH_BACKOFF)],
            1,
            True,
            "demo  FAILED  app: sandbox-demo  see why with: fal sandbox logs --all",
        ),
        (
            [],
            0,
            True,
            "demo  STOPPED  app: sandbox-demo  start it with: fal sandbox up",
        ),
        ([], 0, False, "demo  STOPPED  app: sandbox-demo  not deployed"),
    ],
)
def test_status_line(runners, min_concurrency, deployed, expected):
    from fal.dev.cli.summary import status_line
    from fal.dev.dash.model import Snapshot

    box = make_box(runners, min_concurrency, deployed)
    line = status_line(Snapshot(state=box.state(), state_at=time.time()), box)

    assert line.plain.startswith(expected)


def test_stop_scales_to_zero_and_stops_live_runners():
    box = make_box([make_runner("r1"), make_runner("gone", RunnerState.TERMINATED)])
    box.client.apps.runners.side_effect = [
        [make_runner("r1"), make_runner("gone", RunnerState.TERMINATED)],
        [make_runner("r1", RunnerState.TERMINATED)],
    ]

    assert box.stop()
    box.client.apps.scale.assert_called_once_with(
        "sandbox-demo", min_concurrency=0, machine_types=None
    )
    box.client.runners.stop.assert_called_once_with("r1")


def test_wait_until_ready_raises_on_crash(monkeypatch):
    monkeypatch.setattr(box_module, "POLL_SECONDS", 0)
    box = make_box([make_runner("r1", RunnerState.CRASH_BACKOFF)])

    with pytest.raises(DevError, match="image failed"):
        box.wait_until_ready(timeout=5)


def test_wait_until_ready_reports_each_state_change(monkeypatch):
    monkeypatch.setattr(box_module, "POLL_SECONDS", 0)
    box = make_box([])
    box.poll_runners = MagicMock(
        side_effect=[
            [make_runner("r1", RunnerState.PENDING)],
            [make_runner("r1", RunnerState.PENDING)],
            [make_runner("r1", RunnerState.SETUP)],
            [make_runner("r1")],
        ]
    )
    seen = []

    assert box.wait_until_ready(timeout=5, on_wait=seen.append).runner_id == "r1"
    assert seen == ["pending", "setup"]


def test_start_cancels_when_no_runner_comes_up(monkeypatch):
    monkeypatch.setattr(box_module, "POLL_SECONDS", 0)
    box = make_box([])
    box.wait_until_ready = MagicMock(return_value=None)
    box.stop = MagicMock(return_value=True)

    with pytest.raises(DevError, match="cancelled"):
        box.start(timeout=1)
    box.stop.assert_called_once()


def test_save_work_raises_and_keeps_box_up_on_failure():
    box = make_box([make_runner("r1")])
    box.run = MagicMock(return_value=(1, "disk full"))

    with pytest.raises(DevError, match="disk full"):
        box.save_work()
    box.run.assert_called_once_with(
        "r1", [config.SAVE_COMMAND, "--final"], timeout=box_module.SAVE_TIMEOUT_SECONDS
    )


def test_hold_rejects_out_of_range_hours():
    with pytest.raises(DevError, match="at most"):
        make_box([make_runner("r1")]).hold(config.MAX_HOLD_HOURS + 1)


def test_deploy_stops_a_running_box_first_and_restarts_it(monkeypatch):
    box = make_box([make_runner("r1")])
    box.save_work = MagicMock()
    box.stop = MagicMock(return_value=True)

    message = box.deploy(idle_minutes=30)

    box.save_work.assert_called_once()
    box.stop.assert_called_once()
    (ref,), kwargs = box.client.deploy.call_args
    assert ref == (str(BOX_APP), "Sandbox")
    assert kwargs == {
        "app_name": "sandbox-demo",
        "auth": "private",
        "annotations": config.box_annotations("me", image=config.IMAGE_FULL),
        "reset_scale": True,
    }
    box.client.apps.scale.assert_called_once_with(
        "sandbox-demo", min_concurrency=1, machine_types=None
    )
    assert "restarting on the new image" in message


def test_hold_until_marker_drops_setup_output():
    out = io.BytesIO()
    stream = _HoldUntilMarker(out)

    stream.write(b"noise\n__devbox_sshd")
    assert not stream.ready
    stream.write(b"_ready__\nSSH-2.0-OpenSSH\r\n")
    stream.write(b"more")

    assert stream.ready
    assert out.getvalue() == b"SSH-2.0-OpenSSH\r\nmore"


def test_ssh_config_entry():
    entry = ssh_config("demo", "/path to/fal", team="my-team")

    assert "Host sandbox-demo" in entry
    assert (
        "ProxyCommand '/path to/fal' sandbox ssh-proxy --name demo --team my-team"
        in entry
    )


def test_ssh_config_waits_for_a_cold_start_and_reuses_the_connection():
    entry = ssh_config("demo", "fal")

    assert "ConnectTimeout 960" in entry
    assert "ControlMaster auto" in entry and "ControlPersist 2m" in entry
    assert "ControlPath ~/.ssh/fal-dev-%C" in entry


def test_ssh_config_proxy_reaches_the_boxs_host():
    entry = ssh_config("demo", "fal", host="api.example.test")

    assert "sandbox ssh-proxy --name demo --host api.example.test" in entry
    assert "--host" not in ssh_config("demo", "fal")


def test_box_builds_credentials_once_across_many_calls(monkeypatch):
    calls = []
    credentials = MagicMock()
    credentials.to_headers.return_value = {"Authorization": "Bearer t"}
    monkeypatch.setattr(
        "fal.sdk.get_credentials", lambda team: calls.append(team) or credentials
    )
    box = make_box()

    assert [box.auth_headers() for _ in range(20)] == [
        {"Authorization": "Bearer t"}
    ] * 20
    assert calls == ["my-team"]


def test_start_never_stops_a_box_that_was_already_up():
    box = make_box([make_runner("r1")])
    box.client.apps.scale.side_effect = RuntimeError("transient")
    box.stop = MagicMock()

    with pytest.raises(RuntimeError):
        box.start(timeout=1)
    box.stop.assert_not_called()


def test_deploy_rejects_an_unsupported_python(monkeypatch):
    monkeypatch.setattr(box_module, "local_python", lambda: (3, 14))
    box = make_box([])

    with pytest.raises(DevError, match="Python 3.10 to 3.13"):
        box.deploy()
    box.client.deploy.assert_not_called()


def test_box_name_must_match_fully():
    assert config.NAME_PATTERN.fullmatch("demo")
    assert not config.NAME_PATTERN.fullmatch("demo\n")


def test_hold_reports_a_kept_longer_hold():
    box = make_box([make_runner("r1")])
    box.run = MagicMock(return_value=(config.HOLD_KEPT_EXIT, ""))

    assert box.hold(1) is False
    box.run.return_value = (0, "")
    assert box.hold(1) is True
    box.run.return_value = (2, "sh: boom")
    with pytest.raises(DevError, match="boom"):
        box.hold(1)


def test_volume_name_fits_the_controller_limit():
    from fal.volumes import canonical_volume_name

    assert config.volume_name("demo") == "sandbox-demo"
    long_a, long_b = "a" * 40, "a" * 39 + "b"
    for name in (long_a, long_b, "x" * 25, "ab-" + "c" * 37):
        volume = config.volume_name(name)
        assert len(volume) <= config.VOLUME_NAME_MAX
        assert canonical_volume_name(volume) == volume
    assert config.volume_name(long_a) != config.volume_name(long_b)
    assert config.volume_name(long_a) == config.volume_name(long_a)


def test_deploy_mounts_the_box_volume(monkeypatch):
    box = make_box(min_concurrency=0)
    box.stop = MagicMock(return_value=True)
    seen = {}
    box.client.deploy.side_effect = lambda *a, **k: seen.update(
        volume=box_module.os.environ[config.ENV_VOLUME]
    )

    message = box.deploy()

    box.client.volumes.create.assert_called_once()
    assert box.client.volumes.create.call_args.args == ("sandbox-demo",)
    assert seen["volume"] == "sandbox-demo"
    assert "volume sandbox-demo" in message


def test_deploy_with_team_data_skips_the_volume():
    box = make_box(min_concurrency=0)
    box.stop = MagicMock(return_value=True)
    seen = {}
    box.client.deploy.side_effect = lambda *a, **k: seen.update(
        volume=box_module.os.environ[config.ENV_VOLUME]
    )

    message = box.deploy(team_data=True)

    box.client.volumes.create.assert_not_called()
    assert seen["volume"] == ""
    assert "team-shared /data" in message


def test_ensure_volume_reuses_an_existing_volume():
    from fal.exceptions.volumes import VolumeAlreadyExistsError

    box = make_box()
    box.client.volumes.create.side_effect = VolumeAlreadyExistsError("exists")

    assert box.ensure_volume() == "sandbox-demo"


def test_ensure_volume_points_ineligible_teams_at_team_data():
    from fal.exceptions.volumes import VolumeAccountNotEligibleError

    box = make_box()
    box.client.volumes.create.side_effect = VolumeAccountNotEligibleError("no")

    with pytest.raises(DevError, match="--team-data"):
        box.ensure_volume()


def test_deploy_waits_for_a_runner_still_saving(monkeypatch):
    box = make_box([make_runner("r1", state=RunnerState.DRAINING)], min_concurrency=0)
    monkeypatch.setattr(box_module, "POLL_SECONDS", 0)
    monkeypatch.setattr(config, "LEASE_WAIT_SECONDS", 0)

    with pytest.raises(DevError, match="still saving"):
        box.deploy()

    box.client.deploy.assert_not_called()
    box.client.runners.stop.assert_not_called()


def test_deploy_of_a_new_box_does_not_look_up_its_runners():
    box = make_box(deployed=False)

    def runners(app, since=None):
        if not box.client.deploy.called:
            raise RuntimeError("Application not found")
        return []

    box.client.apps.runners.side_effect = runners

    box.deploy()

    box.client.deploy.assert_called_once()


def test_ssh_proxy_retries_the_runner_and_arming_lookups_together(
    monkeypatch, ssh_proxy_allowed
):
    monkeypatch.setattr(box_module.Box, "wait_work_restored", lambda self, *a: None)
    monkeypatch.setattr(box_module.time, "sleep", lambda s: None)
    monkeypatch.setattr(
        box_module,
        "shell_session",
        lambda *a, **k: k["stdout"].write(box_module.SSH_READY_MARKER) or 0,
    )
    monkeypatch.setattr(box_module.sys, "stdout", MagicMock())
    box = make_box([make_runner("r1")])
    box.client.apps.list.side_effect = [
        RuntimeError("blip"),
        box.client.apps.list.return_value,
    ]

    assert box.ssh_proxy(timeout=1) == 0


def test_ssh_wake_reuses_the_app_from_the_retried_state(ssh_proxy_allowed):
    box = make_box([], min_concurrency=0)
    apps = box.client.apps.list
    apps.return_value[0].machine_types = ["XS"]
    apps.side_effect = [apps.return_value, ConnectionError("second lookup failed")]
    box.start = MagicMock(side_effect=DevError("no capacity"))

    with pytest.raises(DevError, match="no capacity"):
        box.ssh_proxy(timeout=5)
    box.start.assert_called_once()
    apps.assert_called_once()


def test_ssh_proxy_says_on_stderr_that_it_is_starting_a_stopped_box(
    capsys, ssh_proxy_allowed
):
    box = make_box([])
    box.start = MagicMock(side_effect=DevError("no capacity"))

    with pytest.raises(DevError):
        box.ssh_proxy(timeout=1)

    err = capsys.readouterr().err
    assert (
        f"starting sandbox {box.app} (about {box_module.COLD_START_MINUTES} min)" in err
    )


def test_ssh_proxy_stays_quiet_on_a_running_box(monkeypatch, capsys, ssh_proxy_allowed):
    monkeypatch.setattr(box_module.Box, "wait_work_restored", lambda self, *a: None)
    monkeypatch.setattr(
        box_module,
        "shell_session",
        lambda *a, **k: k["stdout"].write(box_module.SSH_READY_MARKER) or 0,
    )
    monkeypatch.setattr(box_module.sys, "stdout", MagicMock())

    make_box([make_runner("r1")]).ssh_proxy(timeout=1)

    assert capsys.readouterr().err == ""


def test_save_work_runs_on_the_older_runner_while_the_newer_one_restores():
    box = make_box([make_runner("new", uptime=5), make_runner("old", uptime=600)])
    box.run = MagicMock(
        side_effect=[(config.SAVE_PENDING_EXIT, "not restored yet"), (0, "saved")]
    )

    assert box.save_work() == "saved"
    assert [c.args[0] for c in box.run.call_args_list] == ["new", "old"]


def test_save_work_says_so_when_no_runner_has_work_yet():
    box = make_box([make_runner("new")])
    box.run = MagicMock(return_value=(config.SAVE_PENDING_EXIT, "not restored yet"))

    assert "no runner has restored" in box.save_work()


@pytest.mark.parametrize("stopping", [RunnerState.DRAINING, RunnerState.TERMINATING])
def test_save_work_waits_for_an_older_runner_still_saving_as_it_stops(stopping):
    box = make_box([make_runner("new"), make_runner("old", state=stopping, uptime=600)])
    box.run = MagicMock(return_value=(config.SAVE_PENDING_EXIT, "not restored yet"))

    with pytest.raises(DevError, match="still saving.*--no-save"):
        box.save_work()


def test_save_work_failure_says_the_save_may_still_run():
    box = make_box([make_runner("r1")])
    box.run = MagicMock(side_effect=DevError("timed out"))

    with pytest.raises(DevError, match="may still be in progress.*--no-save"):
        box.save_work()


def test_run_starts_each_attempt_with_an_empty_buffer(monkeypatch):
    import grpc

    class Expired(grpc.RpcError):
        def code(self):
            return grpc.StatusCode.UNAUTHENTICATED

    box = make_box()
    calls = []

    def session(client, runner_id, command, **kwargs):
        calls.append(1)
        kwargs["stdout"].write(b"partial")
        if len(calls) == 1:
            raise Expired()
        return 0

    monkeypatch.setattr(box_module, "shell_session", session)

    assert box.run("r1", ["ls"]) == (0, "partial")


def test_a_new_box_defaults_to_the_fal_deploy_machine_type():
    box = make_box(deployed=False)
    box.ensure_volume = MagicMock(return_value="sandbox-demo")
    box.stop = MagicMock(return_value=True)
    seen = {}
    box.client.deploy.side_effect = lambda *a, **k: seen.update(
        machine=box_module.os.environ[config.ENV_MACHINE_TYPE]
    )

    message = box.deploy()

    from fal.api.api import FAL_SERVERLESS_DEFAULT_MACHINE_TYPE

    assert config.DEFAULT_MACHINE_TYPE == FAL_SERVERLESS_DEFAULT_MACHINE_TYPE
    assert seen["machine"] == "XS"
    assert "on XS" in message


def test_local_public_keys_reads_ssh_dir(monkeypatch, tmp_path):
    ssh = tmp_path / ".ssh"
    ssh.mkdir()
    (ssh / "id_ed25519.pub").write_text("ssh-ed25519 AAAA me@laptop\n")
    (ssh / "notes.pub").write_text("not a key\n")
    (ssh / "id_ed25519-cert.pub").write_text("ssh-ed25519-cert-v01@openssh.com C\n")
    (ssh / "id_ed25519").write_text("PRIVATE")
    monkeypatch.setattr(box_module.Path, "home", lambda: tmp_path)

    assert box_module.local_public_keys() == ["ssh-ed25519 AAAA me@laptop"]


def test_ssh_proxy_authorizes_the_local_keys_before_sshd(
    monkeypatch, ssh_proxy_allowed
):
    monkeypatch.setattr(box_module.Box, "wait_work_restored", lambda self, *a: None)
    monkeypatch.setattr(box_module, "local_public_keys", lambda: ["ssh-ed25519 K"])
    seen = []

    def session(client, runner_id, command, **kwargs):
        seen.append(command)
        kwargs["stdout"].write(box_module.SSH_READY_MARKER)
        return 0

    monkeypatch.setattr(box_module, "shell_session", session)
    monkeypatch.setattr(box_module.sys, "stdout", MagicMock())

    make_box([make_runner("r1")]).ssh_proxy(timeout=1)

    command = seen[0]
    assert command[-1] == "ssh-ed25519 K" and command[-2] == "sh"
    script = command[2]
    assert script.index("authorized_keys") < script.index("sshd -i")


@box_side
def test_the_authorize_script_is_idempotent(tmp_path):
    import subprocess

    script = box_module.AUTHORIZE_KEYS.replace("/root/.ssh", str(tmp_path / ".ssh"))
    for _ in range(2):
        subprocess.run(
            ["sh", "-c", script, "sh", "ssh-ed25519 K1", "ssh-ed25519 K2"], check=True
        )

    keys = (tmp_path / ".ssh" / "authorized_keys").read_text().splitlines()
    assert keys == ["ssh-ed25519 K1", "ssh-ed25519 K2"]
    assert oct((tmp_path / ".ssh" / "authorized_keys").stat().st_mode)[-3:] == "600"


def test_the_authorize_script_never_fails_when_the_dir_is_unwritable(tmp_path):
    import subprocess

    blocker = tmp_path / "file"
    blocker.write_text("x")
    script = box_module.AUTHORIZE_KEYS.replace("/root/.ssh", str(blocker / ".ssh"))

    result = subprocess.run(
        ["sh", "-c", script + " && echo ready", "sh", "ssh-ed25519 K"],
        capture_output=True,
        check=False,
    )

    assert result.stdout.strip() == b"ready"


@box_side
def test_the_authorize_script_keeps_a_key_file_without_a_final_newline(tmp_path):
    import subprocess

    ssh = tmp_path / ".ssh"
    ssh.mkdir()
    (ssh / "authorized_keys").write_text("ssh-ed25519 OLD")
    script = box_module.AUTHORIZE_KEYS.replace("/root/.ssh", str(ssh))

    subprocess.run(["sh", "-c", script, "sh", "ssh-ed25519 NEW"], check=True)

    keys = (ssh / "authorized_keys").read_text().splitlines()
    assert keys == ["ssh-ed25519 OLD", "ssh-ed25519 NEW"]


def test_start_timeout_says_whether_the_box_stopped(monkeypatch):
    box = make_box([])
    box.wait_until_ready = MagicMock(return_value=None)
    box.stop = MagicMock(return_value=False)
    with pytest.raises(DevError, match="may still be starting") as info:
        box.start(timeout=1)
    assert info.value.fixes[0][0] == "fal sandbox down"
    assert box.start_cancelled is False
    box.stop = MagicMock(return_value=True)
    with pytest.raises(DevError, match="scaled back to 0"):
        box.start(timeout=1)
    assert box.start_cancelled is True


def test_a_second_ctrl_c_during_the_cancel_is_not_reported_as_stopped():
    box = make_box([])
    box.wait_until_ready = MagicMock(side_effect=KeyboardInterrupt)
    box.stop = MagicMock(side_effect=KeyboardInterrupt)
    with pytest.raises(KeyboardInterrupt):
        box.start(timeout=1)
    assert box.start_cancelled is False


def test_state_of_a_box_never_deployed_does_not_list_runners():
    box = make_box([], deployed=False)
    box.client.apps.runners.side_effect = AssertionError("listed runners")
    state = box.state()
    assert state.code == "stopped" and state.app is None


def test_clear_hold_reports_whether_one_was_set():
    box = make_box([make_runner("r1")])
    box.run = MagicMock(return_value=(0, ""))
    assert box.clear_hold() is True
    command = box.run.call_args.args[1]
    assert command[-1] == config.HOLD_FILE
    assert "rm -f" in command[2] and "date +%s" in command[2]
    box.run.return_value = (config.HOLD_KEPT_EXIT, "")
    assert box.clear_hold() is False
    box.run.return_value = (2, "sh: boom")
    with pytest.raises(DevError, match="boom"):
        box.clear_hold()
    with pytest.raises(DevError, match="not running"):
        make_box([]).clear_hold()


def _deploy_seen(box, **kwargs):
    """What the box app is given by the deploy: its settings, as environment."""
    seen = {}
    box.client.deploy.side_effect = lambda *a, **k: seen.update(
        secrets=box_module.os.environ[config.ENV_SECRETS],
        env=box_module.os.environ[config.ENV_USER_ENV],
    )
    box.stop = MagicMock(return_value=True)
    box.deploy(**kwargs)
    return seen


def _secrets_in_team(box, *names):
    box.client.secrets.list.return_value = [MagicMock(**{"name": n}) for n in names]
    for entry, name in zip(box.client.secrets.list.return_value, names):
        entry.name = name


def _gpus_and_idle(box, **kwargs):
    seen = {}
    box.client.deploy.side_effect = lambda *a, **k: seen.update(
        gpus=box_module.os.environ[config.ENV_NUM_GPUS],
        idle=box_module.os.environ[config.ENV_IDLE_MINUTES],
    )
    box.stop = MagicMock(return_value=True)
    box.deploy(**kwargs)
    return seen


def test_update_keeps_the_gpu_count_and_idle_time_it_is_not_given():
    box = make_box(min_concurrency=0)
    assert _gpus_and_idle(box, num_gpus=4, idle_minutes=15) == {
        "gpus": "4",
        "idle": "15",
    }

    assert _gpus_and_idle(box) == {"gpus": "4", "idle": "15"}
    assert _gpus_and_idle(box, idle_minutes=30) == {"gpus": "4", "idle": "30"}
    assert _gpus_and_idle(box, num_gpus=2) == {"gpus": "2", "idle": "30"}


def test_a_cpu_update_does_not_inherit_a_remembered_gpu_count():
    box = make_box(min_concurrency=0)
    assert _gpus_and_idle(box, machine_type="GPU-H100", num_gpus=8)["gpus"] == "8"

    assert _gpus_and_idle(box, machine_type="XS")["gpus"] == "1"
    assert _gpus_and_idle(box, machine_type="GPU-H100")["gpus"] == "8"


def test_a_first_deploy_uses_the_default_gpu_count_and_idle_time():
    assert _gpus_and_idle(make_box(min_concurrency=0)) == {
        "gpus": str(config.DEFAULT_NUM_GPUS),
        "idle": str(config.DEFAULT_IDLE_MINUTES),
    }


def test_deploy_passes_secret_names_and_variables_to_the_box_app():
    box = make_box(min_concurrency=0)
    _secrets_in_team(box, "HF_TOKEN", "REGISTRY_TOKEN")

    seen = _deploy_seen(
        box, secrets=["HF_TOKEN", "REGISTRY_TOKEN"], set_env={"FOO": "bar"}
    )

    assert seen == {"secrets": "HF_TOKEN,REGISTRY_TOKEN", "env": '{"FOO": "bar"}'}
    # Names only, for the dashboard: never the values.
    annotations = box.client.deploy.call_args.kwargs["annotations"]
    assert annotations[config.SECRETS_ANNOTATION] == "HF_TOKEN,REGISTRY_TOKEN"


def test_deploy_without_secrets_sends_empty_settings():
    box = make_box(min_concurrency=0)

    assert _deploy_seen(box) == {"secrets": "", "env": ""}
    box.client.secrets.list.assert_not_called()


def test_deploy_remembers_secrets_and_variables_for_the_next_deploy():
    box = make_box(min_concurrency=0)
    _secrets_in_team(box, "HF_TOKEN", "REGISTRY_TOKEN")
    _deploy_seen(box, secrets=["HF_TOKEN"], set_env={"FOO": "bar", "A": "1"})

    seen = _deploy_seen(box, secrets=["REGISTRY_TOKEN"], set_env={"FOO": "baz"})

    assert seen["secrets"] == "HF_TOKEN,REGISTRY_TOKEN"
    assert json.loads(seen["env"]) == {"FOO": "baz", "A": "1"}


def test_update_skips_saved_sandbox_paths_until_explicitly_removed(capsys):
    box = make_box(min_concurrency=0)
    state.update_box(
        box.app,
        box.host,
        secrets=["DEVBOX_WORK", "HF_TOKEN"],
        env={"CLAUDE_CONFIG_DIR": "private-value", "FOO": "bar"},
    )
    _secrets_in_team(box, "HF_TOKEN")

    assert _deploy_seen(box) == {"secrets": "HF_TOKEN", "env": '{"FOO": "bar"}'}
    warnings = capsys.readouterr().err
    assert "--unset-secret DEVBOX_WORK" in warnings
    assert "--unset-env CLAUDE_CONFIG_DIR" in warnings
    assert "private-value" not in warnings
    saved = state.load_box(box.app, box.host)
    assert "DEVBOX_WORK" in saved["secrets"]
    assert saved["env"]["CLAUDE_CONFIG_DIR"] == "private-value"

    _deploy_seen(box, unset_secrets=["DEVBOX_WORK"], unset_env=["CLAUDE_CONFIG_DIR"])
    assert "--unset" not in capsys.readouterr().err
    saved = state.load_box(box.app, box.host)
    assert saved["secrets"] == ["HF_TOKEN"] and saved["env"] == {"FOO": "bar"}


@pytest.mark.parametrize(
    "settings",
    [
        {"secrets": ["TOKEN=private-value"]},
        {"env": {"TOKEN=private-value": "unused"}},
    ],
)
def test_deploy_rejects_malformed_saved_names_without_echoing_them(settings, capsys):
    box = make_box(min_concurrency=0)
    state.update_box(box.app, box.host, **settings)

    with pytest.raises(DevError) as error:
        box.deploy()

    output = capsys.readouterr()
    assert "private-value" not in str(error.value) + output.out + output.err
    assert "not a valid" in str(error.value)
    box.client.secrets.list.assert_not_called()
    box.client.deploy.assert_not_called()


def test_deploy_can_remove_a_remembered_secret_and_variable():
    box = make_box(min_concurrency=0)
    _secrets_in_team(box, "HF_TOKEN", "REGISTRY_TOKEN")
    _deploy_seen(
        box, secrets=["HF_TOKEN", "REGISTRY_TOKEN"], set_env={"FOO": "bar", "A": "1"}
    )

    seen = _deploy_seen(box, unset_secrets=["HF_TOKEN"], unset_env=["FOO"])

    assert seen == {"secrets": "REGISTRY_TOKEN", "env": '{"A": "1"}'}
    assert _deploy_seen(box, unset_secrets=["REGISTRY_TOKEN"], unset_env=["A"]) == {
        "secrets": "",
        "env": "",
    }


def test_deploy_does_not_carry_settings_over_to_another_account():
    box = make_box(min_concurrency=0)
    _secrets_in_team(box, "HF_TOKEN")
    _deploy_seen(box, secrets=["HF_TOKEN"], set_env={"TOKEN": "s3cret"})
    other = make_box(min_concurrency=0)
    other.account = Account("other-team", False)

    seen = _deploy_seen(other)

    assert seen == {"secrets": "", "env": ""}


def test_an_unnamed_key_cannot_deploy():
    box = make_box(min_concurrency=0, deployed=False)
    box.account = Account(None, False, via_key=True)
    box.client.deploy = MagicMock()

    with pytest.raises(DevError, match="account has no name"):
        box.deploy()

    box.client.deploy.assert_not_called()


def _dockerfile_seen(box, **kwargs):
    """The Dockerfile setting the box app is given by the deploy."""
    seen = {}
    box.client.deploy.side_effect = lambda *a, **k: seen.update(
        dockerfile=box_module.os.environ[config.ENV_DOCKERFILE]
    )
    box.stop = MagicMock(return_value=True)
    summary = box.deploy(**kwargs)
    return seen["dockerfile"], summary


def test_deploy_keeps_the_remembered_dockerfile(tmp_path):
    dockerfile = tmp_path / "Dockerfile"
    dockerfile.write_text("FROM ubuntu:22.04\n")
    box = make_box(min_concurrency=0)
    _dockerfile_seen(box, dockerfile=str(dockerfile))

    image, summary = _dockerfile_seen(box)

    assert image == str(dockerfile.resolve())
    assert f"image: {dockerfile}" in summary


def test_deploy_with_dockerfile_default_forgets_the_custom_image(tmp_path):
    dockerfile = tmp_path / "Dockerfile"
    dockerfile.write_text("FROM ubuntu:22.04\n")
    box = make_box(min_concurrency=0)
    _dockerfile_seen(box, dockerfile=str(dockerfile))

    image, summary = _dockerfile_seen(box, dockerfile=box_module.DEFAULT_IMAGE)

    assert image == ""
    assert "image: default" in summary
    assert _dockerfile_seen(box)[0] == ""


def test_deploy_refuses_a_remembered_dockerfile_that_is_gone(tmp_path):
    dockerfile = tmp_path / "Dockerfile"
    dockerfile.write_text("FROM ubuntu:22.04\n")
    box = make_box(min_concurrency=0)
    _dockerfile_seen(box, dockerfile=str(dockerfile))
    dockerfile.unlink()

    with pytest.raises(DevError, match="Dockerfile is gone"):
        box.deploy()


def test_a_failed_deploy_does_not_change_what_is_remembered():
    box = make_box(min_concurrency=0)
    _secrets_in_team(box, "HF_TOKEN")
    box.stop = MagicMock(return_value=True)
    box.client.deploy.side_effect = RuntimeError("build failed")

    with pytest.raises(RuntimeError):
        box.deploy(secrets=["HF_TOKEN"])

    box.client.deploy.side_effect = None
    assert _deploy_seen(box)["secrets"] == ""


def test_deploy_refuses_an_unknown_secret_before_touching_the_box():
    box = make_box([make_runner("r1")])
    _secrets_in_team(box, "HF_TOKEN")
    box.save_work = MagicMock()
    box.stop = MagicMock()

    with pytest.raises(DevError, match="no such secret: NOPE") as err:
        box.deploy(secrets=["HF_TOKEN", "NOPE"])

    assert "fal secrets set NOPE=<value>" in str(err.value)
    box.save_work.assert_not_called()
    box.stop.assert_not_called()
    box.client.deploy.assert_not_called()


def test_deploy_still_works_when_the_secret_list_cannot_be_read():
    box = make_box(min_concurrency=0)
    box.client.secrets.list.side_effect = RuntimeError("no network")

    assert _deploy_seen(box, secrets=["HF_TOKEN"])["secrets"] == "HF_TOKEN"


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"secrets": [config.ADMIN_KEY_SECRET]}, "never reaches your code"),
        ({"set_env": {config.ADMIN_KEY_SECRET: "x"}}, "never reaches your code"),
        ({"secrets": ["DEVBOX_WORK"]}, "DEVBOX_WORK is set by the sandbox"),
        ({"set_env": {"DEVBOX_WORKSPACE": "x"}}, "DEVBOX_WORKSPACE is set"),
        ({"set_env": {"CLAUDE_CONFIG_DIR": "x"}}, "CLAUDE_CONFIG_DIR is set"),
        ({"secrets": ["not a name"]}, "not a valid"),
        ({"set_env": {"1BAD": "x"}}, "not a valid"),
        ({"secrets": ["FOO"], "set_env": {"FOO": "x"}}, "both a secret and"),
    ],
)
def test_deploy_rejects_names_the_box_cannot_export(kwargs, match):
    box = make_box([make_runner("r1")])
    _secrets_in_team(box, "FOO")
    box.save_work = MagicMock()
    box.stop = MagicMock(return_value=False)

    with pytest.raises(DevError, match=match):
        box.deploy(**kwargs)

    box.save_work.assert_not_called()
    box.stop.assert_not_called()


def test_up_passes_secrets_to_the_first_deploy_only():
    box = make_box(deployed=False)
    box.deploy = MagicMock(return_value="deployed")
    box.start = MagicMock()
    box.wait_work_restored = MagicMock()
    box.check_admin_key = MagicMock()
    box.runners = MagicMock(return_value=[])

    box.up(1, secrets=["HF_TOKEN"], set_env={"FOO": "bar"})

    kwargs = box.deploy.call_args.kwargs
    assert kwargs["secrets"] == ["HF_TOKEN"] and kwargs["set_env"] == {"FOO": "bar"}

    existing = make_box()
    existing.deploy = MagicMock()
    existing.start = MagicMock()
    existing.check_admin_key = MagicMock()
    existing.runners = MagicMock(return_value=[])
    with pytest.raises(DevError, match="only when the sandbox is created"):
        existing.up(1, secrets=["HF_TOKEN"])
    with pytest.raises(DevError, match="DEVBOX_WORK is set by the sandbox"):
        existing.up(1, set_env={"DEVBOX_WORK": "/wrong"})
    existing.deploy.assert_not_called()
    existing.start.assert_not_called()


def _up_box(monkeypatch, scaled_to, image):
    """A box currently scaled to `scaled_to`, built with `image` (None: no stamp)."""
    box = make_box()
    box.client.apps.list.return_value[0].machine_types = [scaled_to]
    annotations = {config.IMAGE_ANNOTATION: image} if image else {}
    box._stored_annotations = MagicMock(return_value=annotations)
    box.start = MagicMock()
    box.wait_work_restored = MagicMock()
    box.check_admin_key = MagicMock()
    box.runners = MagicMock(return_value=[])
    return box


def test_up_refuses_gpu_for_a_box_built_on_the_lean_image(monkeypatch):
    box = _up_box(monkeypatch, "XS", config.IMAGE_LEAN)

    with pytest.raises(DevError, match="update --classic --machine-type GPU-H100"):
        box.up(1, machine_type="GPU-H100")
    box.start.assert_not_called()
    box._stored_annotations.reset_mock()
    box.up(1, machine_type="M")  # CPU to CPU is fine, and needs no lookup
    box._stored_annotations.assert_not_called()


def test_up_lets_a_gpu_box_scaled_down_to_cpu_scale_back_to_gpu(monkeypatch):
    box = _up_box(monkeypatch, "XS", config.IMAGE_FULL)

    box.up(1, machine_type="GPU-H100")

    box.start.assert_called_once()


def test_up_treats_a_box_with_no_image_stamp_as_cuda(monkeypatch):
    # Every sandbox deployed before the lean image has CUDA, whatever it is scaled to.
    box = _up_box(monkeypatch, "XS", None)

    box.up(1, machine_type="GPU-H100")

    box.start.assert_called_once()


def test_up_refuses_gpu_when_the_image_cannot_be_looked_up(monkeypatch):
    box = _up_box(monkeypatch, "XS", None)
    box._stored_annotations = MagicMock(return_value=None)  # no team, or no metadata
    with pytest.raises(DevError, match="could not tell which image"):
        box.up(1, machine_type="GPU-H100")

    box._stored_annotations = MagicMock(side_effect=DevError("lookup failed"))
    with pytest.raises(DevError, match="lookup failed"):
        box.up(1, machine_type="GPU-H100")
    box.start.assert_not_called()


def test_up_with_the_type_it_already_has_survives_a_failed_image_lookup(monkeypatch):
    box = _up_box(monkeypatch, "GPU-H100", None)
    box._stored_annotations = MagicMock(return_value=None)

    box.up(1, machine_type="GPU-H100")

    box.start.assert_called_once()


def test_ssh_will_not_wake_a_lean_box_configured_to_a_gpu(monkeypatch):
    box = _up_box(monkeypatch, "GPU-H100", config.IMAGE_LEAN)
    monkeypatch.setattr(box_module, "_is_windows", lambda: False)
    box.stored_kind = lambda: None

    with pytest.raises(DevError, match="update --classic"):
        box.ssh_proxy(timeout=5)
    box.start.assert_not_called()


def test_deploy_stamps_the_image_it_builds():
    own = str(Path(__file__).with_name("test_box.py"))
    for machine_type, dockerfile, stamp in [
        ("XS", None, config.IMAGE_LEAN),
        ("GPU-H100", None, config.IMAGE_FULL),
        ("XS", own, config.IMAGE_FULL),
    ]:
        box = make_box(min_concurrency=0)
        box.deploy(machine_type=machine_type, dockerfile=dockerfile)
        annotations = box.client.deploy.call_args.kwargs["annotations"]
        assert annotations[config.IMAGE_ANNOTATION] == stamp


def test_deploy_summary_says_which_secrets_and_variables_it_applied():
    box = make_box(min_concurrency=0)
    _secrets_in_team(box, "HF_TOKEN")
    box.stop = MagicMock(return_value=True)

    with_env = box.deploy(secrets=["HF_TOKEN"], set_env={"FOO": "bar"})
    without = box.deploy(unset_secrets=["HF_TOKEN"], unset_env=["FOO"])

    assert "secrets: HF_TOKEN, env vars: FOO." in with_env
    assert "secrets: none, env vars: none." in without
    assert "bar" not in with_env


@pytest.mark.parametrize(
    ("account", "expected"),
    [
        # A personal account also carries its name in `team`.
        (Account("me", True), ""),
        (Account("acme", False), "1"),
    ],
)
def test_deploy_marks_only_team_boxes_as_team_boxes(account, expected):
    box = make_box(min_concurrency=0)
    box.account = account
    seen = {}
    box.client.deploy.side_effect = lambda *a, **k: seen.update(
        team=box_module.os.environ[config.ENV_TEAM_BOX]
    )
    box.stop = MagicMock(return_value=True)

    box.deploy()

    assert seen == {"team": expected}


def test_up_without_machine_type_checks_the_type_the_box_is_scaled_to(monkeypatch):
    # A lean box an older CLI scaled to a GPU would otherwise start a GPU with no CUDA.
    box = _up_box(monkeypatch, "GPU-H100", config.IMAGE_LEAN)

    with pytest.raises(DevError, match="update --classic --machine-type GPU-H100"):
        box.up(1)
    box.start.assert_not_called()

    cpu = _up_box(monkeypatch, "XS", config.IMAGE_LEAN)
    cpu.up(1)  # a CPU target needs no image lookup
    cpu._stored_annotations.assert_not_called()


@pytest.mark.parametrize("lookup", [None, DevError("blip")])
def test_up_without_machine_type_is_not_blocked_by_an_unknown_image(
    monkeypatch, lookup
):
    # The box already runs on this type: only a definite lean stamp refuses.
    box = _up_box(monkeypatch, "GPU-H100", None)
    if isinstance(lookup, Exception):
        box._stored_annotations.side_effect = lookup
    else:
        box._stored_annotations.return_value = lookup
    box.up(1)
    box.start.assert_called_once()


def test_rebuild_command_tells_team_data_users_to_repeat_the_flag(monkeypatch):
    box = _up_box(monkeypatch, "XS", config.IMAGE_LEAN)

    with pytest.raises(DevError, match="--team-data") as err:
        box.up(1, machine_type="GPU-H100")
    assert "update --classic --machine-type GPU-H100" in str(err.value)

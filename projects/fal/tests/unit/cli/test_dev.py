import argparse
import importlib
import subprocess
import sys
from datetime import timedelta
from unittest.mock import MagicMock

import pytest

from fal.cli.main import _get_main_parser, parse_args
from fal.cli.parser import FalParserExit
from fal.dev import config, state
from fal.dev.cli import box as box_commands
from fal.dev.cli.common import default_name, remember_name, resolve_name
from fal.dev.errors import DevError
from fal.sdk import RunnerState

pytestmark = pytest.mark.usefixtures("dev_account")


@pytest.fixture(autouse=True)
def state_dir(monkeypatch, tmp_path):
    monkeypatch.setattr(state, "STATE_DIR", tmp_path / "state")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(config.ENV_DEFAULT_NAME, raising=False)


def _run(monkeypatch, module, handler, argv):
    """Parse argv and run the command, with its handler replaced by a recorder."""
    seen = []
    monkeypatch.setattr(f"fal.dev.cli.{module}.cmd_{handler}", seen.append)
    args = parse_args(argv)
    args.func(args)
    return seen[0]


def test_dev_deploy_defaults(monkeypatch):
    args = _run(monkeypatch, "box", "update", ["sandbox", "update"])

    assert args.name is None
    assert args.machine_type is None
    # Unset here; the classic deploy handler falls back to the config defaults.
    assert args.num_gpus is None
    assert args.idle_minutes is None
    assert not args.no_save
    assert args.dockerfile is None
    assert not args.team_data
    assert parse_args(["sandbox", "update", "--team-data"]).team_data


def test_dev_box_commands_run_their_handlers(monkeypatch):
    up = _run(monkeypatch, "box", "up", ["sandbox", "up", "--machine-type", "GPU-B200"])
    assert up.machine_type == "GPU-B200"
    assert _run(monkeypatch, "box", "down", ["sandbox", "down", "--no-save"]).no_save
    proxy = _run(
        monkeypatch, "box", "ssh_proxy", ["sandbox", "ssh-proxy", "--name", "k"]
    )
    assert proxy.name == "k"
    assert _run(monkeypatch, "box", "hold", ["sandbox", "hold", "2.5"]).hours == 2.5
    assert _run(monkeypatch, "box", "hold", ["sandbox", "hold", "--off"]).off
    assert _run(monkeypatch, "box", "hold", ["sandbox", "hold", "0"]).hours == 0
    assert _run(monkeypatch, "box", "down", ["sandbox", "down", "--yes"]).yes


def test_dev_gpu_flag_is_gone():
    with pytest.raises(FalParserExit):
        parse_args(["sandbox", "up", "--gpu", "GPU-B200"])


def test_dev_exec_keeps_command_after_separator(monkeypatch):
    args = _run(
        monkeypatch, "box", "exec", ["sandbox", "exec", "--", "nvidia-smi", "-L"]
    )

    assert args.command[-2:] == ["nvidia-smi", "-L"]


def test_dev_accepts_team():
    args = parse_args(["sandbox", "status", "--team", "my-team"])

    assert args.team == "my-team"


@pytest.mark.parametrize("name", ["Bad", "-x", "a" * 41, "has_underscore"])
@pytest.mark.parametrize("command", ["status", "hold"])
def test_dev_rejects_invalid_box_names(command, name):
    with pytest.raises(FalParserExit):
        parse_args(["sandbox", *command.split(), "--name", name])


def test_dev_exec_help_explains_shell_syntax(capsys):
    with pytest.raises(FalParserExit):
        parse_args(["sandbox", "exec", "--help"])
    out = " ".join(capsys.readouterr().out.split())
    assert "need bash -c" in out
    assert "exec -- bash -c 'df -h && ls /work'" in out
    assert "python -u" in out


def test_default_name_from_env(monkeypatch):
    monkeypatch.setenv(config.ENV_DEFAULT_NAME, "demo")

    assert default_name() == "demo"


def test_default_name_from_user(monkeypatch):
    monkeypatch.setattr("getpass.getuser", lambda: "Jane.Doe")

    assert default_name() == "jane-doe"


def _ns(name=None, host="api.example", team=None):
    return argparse.Namespace(name=name, host=host, team=team)


def test_resolve_name_uses_the_remembered_name_per_folder(monkeypatch, tmp_path):
    monkeypatch.setattr("fal.dev.cli.common.default_name", lambda: "someone")

    assert resolve_name(_ns()) == "someone"
    assert resolve_name(_ns(name="demo")) == "demo"
    # An explicit name alone is not remembered: only a confirmed box is.
    assert resolve_name(_ns()) == "someone"
    remember_name(_ns(), "demo")
    assert resolve_name(_ns()) == "demo"

    # Another folder or host does not see it.
    assert resolve_name(_ns(host="other.example")) == "someone"
    other = tmp_path / "other"
    other.mkdir()
    monkeypatch.chdir(other)
    assert resolve_name(_ns()) == "someone"


def test_building_the_parsers_imports_no_handler_module():
    """`fal` builds every parser on each run, so `fal sandbox` must stay cheap."""
    script = (
        "import sys\n"
        "from fal.cli.main import parse_args\n"
        "commands = [\n"
        "    'update', 'up', 'down', 'status', 'shell', 'exec', 'logs', 'hold',\n"
        "    'ssh-config', 'ssh-proxy',\n"
        "]\n"
        "for command in commands:\n"
        "    try:\n"
        "        parse_args(['dev', *command.split(), '--help'])\n"
        "    except BaseException as exc:\n"
        "        assert type(exc).__name__ == 'FalParserExit', (command, exc)\n"
        "    else:\n"
        "        raise AssertionError(command)\n"
        "heavy = [m for m in sys.modules if m.startswith('fal.dev.') and m not in (\n"
        "    'fal.dev.config', 'fal.dev.cli', 'fal.dev.cli.parser', 'fal.dev.errors',\n"
        "    'fal.dev.remote')]\n"
        "assert not heavy, heavy\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr


def _leaf_parsers(parser):
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for child in action.choices.values():
                yield from _leaf_parsers(child)
    if parser.get_default("func") is not None:
        yield parser


def test_every_dev_command_resolves_its_handler():
    dev = next(
        action.choices["sandbox"]
        for action in _get_main_parser()._actions
        if isinstance(action, argparse._SubParsersAction)
    )
    leaves = list(_leaf_parsers(dev))
    assert len(leaves) >= 13
    for leaf in leaves:
        module, handler = leaf.get_default("func").__name__.split(".")
        implementation = importlib.import_module(f"fal.dev.cli.{module}")
        assert callable(getattr(implementation, f"cmd_{handler}")), leaf.prog


def _runner(runner_id, state, uptime):
    runner = MagicMock(runner_id=runner_id, state=state)
    runner.uptime = timedelta(seconds=uptime)
    return runner


@pytest.fixture
def fake_box(monkeypatch):
    box = MagicMock(app="devbox-k", host=None)
    box.require_runner.return_value = "r1"
    monkeypatch.setattr(box_commands, "get_box", lambda args: box)
    return box


def test_dev_shell_and_exec_open_a_session_on_the_boxs_runner(monkeypatch, fake_box):
    sessions = []
    monkeypatch.setattr(
        box_commands,
        "shell_session",
        lambda *args, **kwargs: sessions.append((args, kwargs)) or 0,
    )
    execs = []
    monkeypatch.setattr(
        box_commands.execute,
        "run",
        lambda *args, **kwargs: execs.append(args) or 0,
    )
    shell = parse_args(["sandbox", "shell"])
    shell.console = MagicMock()
    exec_ = parse_args(["sandbox", "exec", "--", "nvidia-smi"])
    exec_.console = MagicMock()

    assert box_commands.cmd_shell(shell) == 0
    assert box_commands.cmd_exec(exec_) == 0

    ((args, kwargs),) = sessions
    assert args == (fake_box.client, "r1", None)
    assert (kwargs["interactive"], kwargs["remote_tty"]) == (True, True)
    assert execs == [(fake_box.client, "r1", ["nvidia-smi"], exec_.console)]


def test_dev_logs_follow_the_live_runner(monkeypatch, fake_box):
    tail_lines = [{"message": "a"}, {"message": "b"}]
    fake_box.logs.return_value = tail_lines
    shown = MagicMock()
    monkeypatch.setattr(box_commands, "_LinePrinter", lambda console, full: shown)
    followed = []
    monkeypatch.setattr(
        box_commands,
        "_stream_logs",
        lambda *args: followed.append(args) or iter(()),
    )
    args = parse_args(["sandbox", "logs"])
    args.console = MagicMock()

    box_commands.cmd_logs(args)

    ((_, query, since, until),) = followed
    assert query == {"job_id": "r1"} and since is not None and until is None
    # The tail is the newest lines the API returned, oldest first.
    assert [c.args[0] for c in shown.print.call_args_list] == tail_lines
    fake_box.logs.assert_called_once()
    assert fake_box.logs.call_args.args[:2] == ("r1", box_commands.FOLLOW_BACKLOG_LINES)


def test_dev_logs_on_a_stopped_box_points_at_all(fake_box):
    from fal.dev.errors import DevError

    fake_box.require_runner.side_effect = DevError("devbox-k is not running.")
    args = parse_args(["sandbox", "logs"])
    args.console = MagicMock()

    with pytest.raises(DevError, match="not running.*fal sandbox logs --all"):
        box_commands.cmd_logs(args)


def test_dev_logs_all_picks_the_latest_started_not_the_shortest_lived(
    monkeypatch, fake_box
):
    from datetime import datetime, timezone

    printed = []
    monkeypatch.setattr(
        box_commands, "_print_history", lambda *args: printed.append(args)
    )
    # The first runner lived 22 s; the latest lived 13 min: uptime sorts them wrong.
    fake_box.runners.return_value = [
        _runner("first", RunnerState.TERMINATED, 22),
        _runner("latest", RunnerState.TERMINATED, 780),
    ]
    starts = {
        "first": datetime(2026, 11, 6, 0, 13, tzinfo=timezone.utc),
        "latest": datetime(2026, 11, 6, 0, 40, tzinfo=timezone.utc),
    }
    monkeypatch.setattr(
        box_commands,
        "get_runner_info",
        lambda rest, runner_id: MagicMock(started_at=starts[runner_id]),
    )
    args = parse_args(["sandbox", "logs", "--all"])
    args.console = MagicMock()

    box_commands.cmd_logs(args)

    assert printed[0][1] == "latest"


def test_dev_logs_all_reads_the_runner_that_is_still_around(monkeypatch, fake_box):
    printed = []
    monkeypatch.setattr(
        box_commands, "_print_history", lambda *args: printed.append(args)
    )
    monkeypatch.setattr(
        box_commands, "_follow", lambda *a: pytest.fail("--all does not follow")
    )
    fake_box.runners.return_value = [
        _runner("gone", RunnerState.TERMINATED, 5),
        _runner("backing-off", RunnerState.CRASH_BACKOFF, 900),
        _runner("older", RunnerState.PENDING, 1800),
    ]
    args = parse_args(["sandbox", "logs", "--all"])
    args.console = MagicMock()

    box_commands.cmd_logs(args)

    ((_, runner_id, _, since, _),) = printed
    assert runner_id == "backing-off"
    assert since is not None


def test_dev_ssh_config_proxy_keeps_the_host_and_team(monkeypatch, capsys):
    monkeypatch.setattr(
        box_commands, "get_box", lambda *a, **k: MagicMock(app="sandbox-k")
    )
    args = parse_args(
        ["sandbox", "ssh-config", "--name", "k", "--host", "api.test", "--team", "t"]
    )

    box_commands.cmd_ssh_config(args)

    entry = capsys.readouterr().out
    assert "sandbox ssh-proxy --name k --host api.test --team t" in entry


def _named_box(exists):
    box = MagicMock(app="devbox-typo")
    box.name = "typo"
    box.app_info.return_value = MagicMock() if exists else None
    return box


def _patch_get_box(monkeypatch, box):
    from fal.dev.cli import common

    monkeypatch.setattr(common, "resolve_account", lambda *a, **k: MagicMock())
    monkeypatch.setattr(common, "announce", lambda account, *a, **k: None)
    monkeypatch.setattr(common, "Box", lambda *a, **k: box)
    return common


def test_a_name_that_matches_no_box_is_not_remembered(monkeypatch, tmp_path):
    common = _patch_get_box(monkeypatch, _named_box(exists=False))
    monkeypatch.setattr(common, "default_name", lambda: "someone")

    common.get_box(_ns(name="typo"))

    assert resolve_name(_ns()) == "someone"


def test_a_name_that_matches_a_box_is_remembered(monkeypatch):
    common = _patch_get_box(monkeypatch, _named_box(exists=True))

    common.get_box(_ns(name="typo"))

    assert resolve_name(_ns()) == "typo"


def test_a_failed_lookup_does_not_remember_the_name(monkeypatch):
    box = _named_box(exists=True)
    box.app_info.side_effect = RuntimeError("api down")
    common = _patch_get_box(monkeypatch, box)
    monkeypatch.setattr(common, "default_name", lambda: "someone")

    common.get_box(_ns(name="typo"))

    assert resolve_name(_ns()) == "someone"


def test_creating_commands_remember_the_name_only_after_they_succeed(monkeypatch):
    box = _named_box(exists=False)
    box.deploy.side_effect = RuntimeError("deploy failed")
    _patch_get_box(monkeypatch, box)
    monkeypatch.setattr(box_commands, "get_box", lambda args, **kw: box)
    monkeypatch.setattr(box_commands, "_confirm_deploy", lambda *a: None)
    args = parse_args(["sandbox", "update", "--name", "typo"])

    with pytest.raises(RuntimeError):
        box_commands.cmd_update(args)
    assert resolve_name(parse_args(["sandbox", "status"])) != "typo"

    box.deploy.side_effect = None
    box.deploy.return_value = "ok"
    box_commands.cmd_update(args)
    assert resolve_name(parse_args(["sandbox", "status"])) == "typo"


def test_up_says_when_it_creates_a_box_from_a_remembered_name(monkeypatch, capsys):
    remember_name(parse_args(["sandbox", "up"]), "typo")
    box = _named_box(exists=False)
    monkeypatch.setattr(box_commands, "get_box", lambda args, **kw: box)
    monkeypatch.setattr(box_commands, "_confirm_deploy", lambda *a: None)
    box.up.return_value = MagicMock(runner_id="r1", machine_type="GPU-RTXPRO6000")
    args = parse_args(["sandbox", "up"])
    args.console = MagicMock()

    box_commands.cmd_up(args)

    err = capsys.readouterr().err
    assert "no sandbox named typo exists yet (remembered for this folder)" in err
    box.up.assert_called_once()


def test_ssh_proxy_reports_the_failure_reason_on_stderr(monkeypatch, capsys):
    box = MagicMock()
    box.ssh_proxy.side_effect = RuntimeError("fal API unreachable")
    monkeypatch.setattr(box_commands, "get_box", lambda *a, **k: box)
    monkeypatch.setattr(box_commands, "_cleanup_on_hangup", lambda: None)

    args = parse_args(["sandbox", "ssh-proxy", "--name", "k"])

    assert args.func(args) == 1
    err = capsys.readouterr().err
    assert "error: fal sandbox ssh-proxy failed: fal API unreachable" in err


def test_ssh_proxy_leaves_dev_errors_to_the_error_panel(monkeypatch):
    from fal.dev.errors import DevError

    box = MagicMock()
    box.ssh_proxy.side_effect = DevError("devbox-k did not start")
    monkeypatch.setattr(box_commands, "get_box", lambda *a, **k: box)
    monkeypatch.setattr(box_commands, "_cleanup_on_hangup", lambda: None)

    with pytest.raises(DevError, match="did not start"):
        box_commands.cmd_ssh_proxy(parse_args(["sandbox", "ssh-proxy", "--name", "k"]))


def test_dev_hold_off_rejects_hours(monkeypatch):
    args = parse_args(["sandbox", "hold", "--off", "2"])
    monkeypatch.setattr(box_commands, "get_box", lambda a: pytest.fail("no sandbox"))
    with pytest.raises(DevError, match="--off takes no hours") as caught:
        box_commands.cmd_hold(args)
    assert caught.value.code == 2


def test_dev_hold_without_hours_or_off_is_a_usage_error(monkeypatch):
    args = parse_args(["sandbox", "hold"])
    monkeypatch.setattr(box_commands, "get_box", lambda a: pytest.fail("no sandbox"))
    with pytest.raises(DevError, match="say how many hours") as caught:
        box_commands.cmd_hold(args)
    assert caught.value.code == 2


def test_dev_list_status_and_destroy_parse(monkeypatch):
    listed = _run(
        monkeypatch, "box", "list", ["sandbox", "list", "--team", "t", "--json"]
    )
    assert listed.json
    assert listed.team == "t"
    assert not hasattr(listed, "name")
    assert _run(monkeypatch, "box", "status", ["sandbox", "status", "--json"]).json
    assert not _run(monkeypatch, "box", "status", ["sandbox", "status"]).json
    destroy = _run(monkeypatch, "box", "delete", ["sandbox", "delete", "--name", "x"])
    assert destroy.name == "x"
    assert not destroy.yes
    assert parse_args(["sandbox", "delete", "--yes"]).yes
    with pytest.raises(FalParserExit):
        parse_args(["sandbox", "delete", "--keep-data"])


def _destroy_box(monkeypatch, exists=True, app="devbox-gone"):
    box = MagicMock(app=app, host=None)
    box.name = app.removeprefix("devbox-")
    box.volume = app
    box.work_volume = "devwrk-gone"
    box.app_info.return_value = MagicMock() if exists else None
    box.delete.return_value = (["r1", "r2"], True)
    box.purge_volume_files.side_effect = lambda volumes: (list(volumes), [])

    def get_box(args, **kw):
        assert kw == {"remember": False, "remember_team": False}
        return box

    monkeypatch.setattr(box_commands, "get_box", get_box)
    return box


def _destroy_args(**values):
    args = parse_args(["sandbox", "delete", "--name", "gone"])
    args.console = MagicMock()
    for key, value in values.items():
        setattr(args, key, value)
    return args


def test_delete_with_yes_deletes_forgets_and_says_the_volume_is_kept(
    monkeypatch, tmp_path
):
    box = _destroy_box(monkeypatch)
    args = _destroy_args(yes=True)
    state.update_box("devbox-gone", args.host, team="t")
    state.update(tmp_path, args.host, name="gone")

    box_commands.cmd_delete(args)

    box.delete.assert_called_once()
    assert state.load_box("devbox-gone", args.host) == {}
    assert "name" not in state.load(tmp_path, args.host)
    said = " ".join(str(c.args[0]) for c in args.console.print.call_args_list)
    assert "killed 2 runner" in said
    assert "kept volume(s) devbox-gone" in said
    assert "fal files rm /volumes/devbox-gone/" in said
    assert "fal sandbox up --name gone" in said


def test_delete_purge_empties_the_volume_and_says_so(monkeypatch):
    box = _destroy_box(monkeypatch)
    args = _destroy_args(yes=True, purge=True)

    box_commands.cmd_delete(args)

    box.purge_volume_files.assert_called_once_with(["devbox-gone", "devwrk-gone"])
    said = " ".join(str(c.args[0]) for c in args.console.print.call_args_list)
    assert "emptied volume devbox-gone" in said
    assert "kept volume" not in said


def test_delete_purge_failure_names_the_volume_and_how_to_remove_it(monkeypatch):
    box = _destroy_box(monkeypatch)
    box.purge_volume_files.side_effect = None
    box.purge_volume_files.return_value = ([], ["devbox-gone: boom"])
    args = _destroy_args(yes=True, purge=True)

    assert box_commands.cmd_delete(args) == 1

    said = " ".join(str(c.args[0]) for c in args.console.print.call_args_list)
    assert "could not empty volume devbox-gone: boom" in said
    assert "fal files rm /volumes/devbox-gone/" in said


def test_delete_purge_retries_when_the_app_is_gone_but_files_remain(monkeypatch):
    box = _destroy_box(monkeypatch, exists=False)
    box.volume_names.return_value = {"devbox-gone"}
    args = _destroy_args(yes=True, purge=True)

    box_commands.cmd_delete(args)

    box.delete.assert_not_called()
    box.purge_volume_files.assert_called_once_with(["devbox-gone", "devwrk-gone"])


def test_delete_with_yes_needs_an_explicit_name(monkeypatch):
    from fal.dev.errors import DevError

    box = _destroy_box(monkeypatch)

    with pytest.raises(DevError, match="--yes needs --name"):
        box_commands.cmd_delete(_destroy_args(yes=True, name=None))
    box.delete.assert_not_called()


def test_list_does_not_remember_the_team(monkeypatch):
    from fal.dev import inventory

    seen = {}

    def fake_resolve(team, app, host, *, remember=True):
        seen["remember"] = remember
        return MagicMock(fal_team=team, runs_as="team t")

    monkeypatch.setattr(box_commands, "resolve_account", fake_resolve)
    monkeypatch.setattr(inventory, "list_boxes", lambda *a, **k: [])
    monkeypatch.setattr(box_commands, "SyncServerlessClient", MagicMock())
    args = parse_args(["sandbox", "list", "--team", "t"])
    args.console = MagicMock()

    box_commands.cmd_list(args)

    assert seen["remember"] is False


def test_delete_without_a_terminal_requires_yes(monkeypatch):
    from fal.dev.errors import DevError

    box = _destroy_box(monkeypatch)
    monkeypatch.setattr(box_commands.sys, "stdin", MagicMock(isatty=lambda: False))

    with pytest.raises(DevError, match="--yes"):
        box_commands.cmd_delete(_destroy_args())
    box.delete.assert_not_called()


@pytest.mark.parametrize(
    "typed, deleted", [("gone", True), ("nope", False), ("  gone ", True)]
)
def test_delete_on_a_terminal_needs_the_box_name_typed(monkeypatch, typed, deleted):
    from fal.dev.errors import DevError

    box = _destroy_box(monkeypatch)
    monkeypatch.setattr(box_commands.sys, "stdin", MagicMock(isatty=lambda: True))
    monkeypatch.setattr(box_commands.Prompt, "ask", lambda *a, **k: typed)

    if deleted:
        box_commands.cmd_delete(_destroy_args())
        box.delete.assert_called_once()
    else:
        with pytest.raises(DevError, match="cancelled"):
            box_commands.cmd_delete(_destroy_args())
        box.delete.assert_not_called()


def test_delete_refuses_what_is_not_a_devbox(monkeypatch):
    from fal.dev.errors import DevError

    box = _destroy_box(monkeypatch, app="dev-other")

    with pytest.raises(DevError, match="not a sandbox"):
        box_commands.cmd_delete(_destroy_args(yes=True))
    box.delete.assert_not_called()


def test_delete_of_a_missing_box_is_an_error(monkeypatch):
    from fal.dev.errors import DevError

    box = _destroy_box(monkeypatch, exists=False)

    with pytest.raises(DevError, match="no sandbox named"):
        box_commands.cmd_delete(_destroy_args(yes=True))
    box.delete.assert_not_called()


def test_box_destroy_refuses_non_devbox_apps_and_keeps_the_volume(monkeypatch):
    from fal.dev import box as box_module
    from fal.dev.errors import DevError
    from tests.unit.dev.fakes import make_box

    box = make_box()
    calls = []
    monkeypatch.setattr(
        box_module, "_delete_app", lambda *a, **k: calls.append(a) or (["r"], True)
    )

    assert box.delete() == (["r"], True)
    assert calls[0][0] == "sandbox-demo"
    box.app = "dev-other"
    with pytest.raises(DevError, match="not a sandbox"):
        box.delete()


def test_down_points_at_destroy(monkeypatch):
    box = MagicMock()
    monkeypatch.setattr(box_commands, "get_box", lambda args: box)
    args = _destroy_args(yes=True, no_save=False)

    box_commands.cmd_down(args)

    assert "fal sandbox delete" in args.console.print.call_args.args[0]


def test_status_json_prints_the_snapshot_and_exits_zero(monkeypatch):
    from fal.dev.cli import summary

    box = MagicMock()
    box.is_sandbox.return_value = None
    monkeypatch.setattr(box_commands, "get_box", lambda args: box)
    snap = MagicMock()
    monkeypatch.setattr(summary, "snapshot", lambda b: snap)
    monkeypatch.setattr(
        "fal.dev.cli.summary.payload", lambda b, s: '{"info": {"state": "stopped"}}'
    )
    args = parse_args(["sandbox", "status", "--json"])
    args.console = MagicMock()

    assert box_commands.cmd_status(args) is None
    args.console.print_json.assert_called_once_with(
        '{"info": {"state": "stopped"}, "sandbox": null}'
    )


def test_list_prints_json_with_the_remembered_box(monkeypatch):
    import json

    from fal.dev import inventory

    row = inventory.BoxRow(
        "a", "devbox-a", "STOPPED", "GPU-H100", None, None, True, "devbox-a"
    )
    other = inventory.BoxRow(
        "b", "devbox-b", "STOPPED", None, None, None, True, "devbox-b"
    )
    monkeypatch.setattr(inventory, "list_boxes", lambda *a, **k: [row, other])
    monkeypatch.setattr(box_commands, "SyncServerlessClient", MagicMock())
    monkeypatch.setattr(box_commands, "remembered_name", lambda args: "b")
    args = parse_args(["sandbox", "list", "--json"])
    args.console = MagicMock()

    box_commands.cmd_list(args)

    out = json.loads(args.console.print_json.call_args.args[0])
    assert [(r["name"], r["remembered"]) for r in out] == [("a", False), ("b", True)]


def test_hold_until_reads_the_hold_and_raises_on_garbage(monkeypatch):
    import time as time_module

    from fal.dev.errors import DevError
    from tests.unit.dev.fakes import make_box, make_runner

    box = make_box([make_runner("r1")])
    outputs = iter(
        [
            (0, f"{time_module.time() + 600}\n"),
            (0, "0\n"),
            (0, "oops"),
            (1, "sh: error"),
        ]
    )
    monkeypatch.setattr(box, "run", lambda *a, **k: next(outputs))

    assert box.hold_until() > time_module.time()
    assert box.hold_until() is None
    for _ in range(2):
        with pytest.raises(DevError, match="could not read the hold"):
            box.hold_until()


def test_dev_deploy_takes_secrets_and_variables_and_their_removal():
    args = parse_args(
        [
            "sandbox",
            "update",
            "--secret",
            "HF_TOKEN",
            "--secret",
            "REGISTRY_TOKEN",
            "--set-env",
            "FOO=a=b",
            "--set-env",
            "EMPTY=",
            "--unset-secret",
            "OLD",
            "--unset-env",
            "STALE",
        ]
    )

    assert args.secret == ["HF_TOKEN", "REGISTRY_TOKEN"]
    assert dict(args.set_env) == {"FOO": "a=b", "EMPTY": ""}
    assert args.unset_secret == ["OLD"] and args.unset_env == ["STALE"]
    defaults = parse_args(["sandbox", "update"])
    assert defaults.secret == [] and defaults.set_env == []


def test_dev_up_takes_secrets_and_variables_for_the_first_deploy():
    args = parse_args(["sandbox", "up", "--secret", "HF_TOKEN", "--set-env", "A=1"])

    assert args.secret == ["HF_TOKEN"] and dict(args.set_env) == {"A": "1"}
    assert not hasattr(args, "unset_secret")


@pytest.mark.parametrize(
    "flags",
    [
        ["--secret", config.ADMIN_KEY_SECRET],
        ["--secret", "has space"],
        ["--set-env", "NOEQUALS"],
        ["--set-env", "=value"],
        ["--set-env", f"{config.ADMIN_KEY_SECRET}=x"],
    ],
)
def test_dev_deploy_rejects_bad_secret_and_variable_names(flags):
    with pytest.raises(FalParserExit):
        parse_args(["sandbox", "update", *flags])


def test_deploy_help_says_secrets_are_team_level(capsys):
    with pytest.raises(FalParserExit):
        parse_args(["sandbox", "update", "--help"])

    out = " ".join(capsys.readouterr().out.split())
    assert "--secret passes a team secret by name" in out
    assert "fal secrets set" in out
    assert "values are never shown" in out
    assert "—" not in out


def test_cmd_update_hands_secrets_and_variables_to_the_box(monkeypatch):
    box = _named_box(exists=False)
    box.deploy.return_value = "ok"
    monkeypatch.setattr(box_commands, "get_box", lambda args, **kw: box)
    monkeypatch.setattr(box_commands, "_confirm_deploy", lambda *a: None)
    args = parse_args(
        [
            "sandbox",
            "update",
            "--secret",
            "HF_TOKEN",
            "--set-env",
            "A=1",
            "--unset-env",
            "B",
        ]
    )

    box_commands.cmd_update(args)

    kwargs = box.deploy.call_args.kwargs
    assert kwargs["secrets"] == ["HF_TOKEN"]
    assert kwargs["set_env"] == {"A": "1"}
    assert kwargs["unset_env"] == ["B"] and kwargs["unset_secrets"] == []


def test_a_secret_value_slipped_into_a_flag_is_never_echoed(capsys):
    for flags in (["--secret", "HF_TOKEN=hf_leak"], ["--set-env", "hf_leak"]):
        with pytest.raises(FalParserExit):
            parse_args(["sandbox", "update", *flags])
        assert "hf_leak" not in capsys.readouterr().err

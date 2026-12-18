"""Sandboxes are `sandbox-<name>` apps; a team's own `sandbox-` app is not one."""

from __future__ import annotations

import os
import runpy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from fal.dev import box as box_module
from fal.dev import config, execute, inventory, state, team
from fal.dev.account import Account
from fal.dev.box import BOX_APP, REMOTE, Box
from fal.dev.cli import box as box_cli

from .fakes import make_box


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    monkeypatch.setattr(state, "STATE_DIR", tmp_path / "dev-state")


# --- which app a name means -------------------------------------------------


def test_a_box_is_the_sandbox_app_of_its_name_and_volumes_follow_it():
    box = Box("x", account=Account("me", True))
    assert box.app == "sandbox-x"
    assert box.volume == "sandbox-x"
    assert box.work_volume == "sandboxwork-x"


def test_box_names_come_from_the_sandbox_prefix():
    assert config.box_name_of("sandbox-a") == "a"
    assert config.box_name_of("devbox-a") is None
    assert config.box_name_of("sandbox-") is None
    assert config.box_name_of("api") is None


def test_list_shows_sandbox_apps_and_team_counts_none_of_them():
    client = MagicMock()
    apps = [
        MagicMock(alias=a, min_concurrency=0, active_runners=0, machine_types=[])
        for a in ("sandbox-b", "api", "sandbox-a")
    ]
    client.apps.list.return_value = apps
    rows = inventory.list_boxes(client, Account("me", True), None)
    assert [(r.name, r.app, r.volume) for r in rows] == [
        ("a", "sandbox-a", "sandbox-a"),
        ("b", "sandbox-b", "sandbox-b"),
    ]
    assert team.production_apps(client) == ["api"]


def test_the_box_learns_its_app_name_at_deploy(monkeypatch):
    monkeypatch.setenv(config.ENV_NAME, "demo")
    monkeypatch.setenv(config.ENV_APP, "sandbox-other")
    assert runpy.run_path(str(BOX_APP))["APP_NAME"] == "sandbox-other"
    monkeypatch.delenv(config.ENV_APP)
    assert runpy.run_path(str(BOX_APP))["APP_NAME"] == "sandbox-demo"


def test_deploy_passes_the_app_name_to_the_box(monkeypatch):
    box = make_box(min_concurrency=0)
    box.stop = MagicMock(return_value=True)
    seen = {}

    def deploy(*args, **kwargs):
        seen["env"] = os.environ.get(config.ENV_APP)
        seen["app_name"] = kwargs["app_name"]

    box.client.deploy = deploy
    box.deploy(machine_type="M")
    assert seen == {"env": "sandbox-demo", "app_name": "sandbox-demo"}


def test_a_deploy_forgets_the_kind_exec_remembered():
    box = make_box(min_concurrency=0)
    box.stop = MagicMock(return_value=True)
    box.client.deploy = lambda *a, **k: None
    state.update_box(box.app, box.host, kind="t/sandbox-demo:project")
    box.deploy(machine_type="M")
    assert "kind" not in state.load_box(box.app, box.host)


# --- remembered state ----------------------------------------------------------


def test_state_of_a_box_is_read_and_forgotten_under_its_app():
    state.update_box("sandbox-demo", None, project={"app": "x"}, team="new")
    assert state.load_box("sandbox-demo", None)["project"] == {"app": "x"}
    assert state.load_box("sandbox-demo", None)["team"] == "new"
    state.forget_box("sandbox-demo", None)
    assert state.load_box("sandbox-demo", None) == {}


# --- ssh ---------------------------------------------------------------------


def test_ssh_config_host_is_the_app_name(monkeypatch, tmp_path):
    monkeypatch.setattr(box_cli.Path, "home", lambda: tmp_path)
    monkeypatch.setattr(box_cli, "_proxy_fal", lambda: ("fal", None))
    args = SimpleNamespace(name="demo", host=None, team=None, install=False)
    out = []
    monkeypatch.setattr("builtins.print", out.append)
    box_cli.cmd_ssh_config(args)
    assert out[0].startswith("Host sandbox-demo\n    HostName sandbox-demo")


# --- the watchdog's key ---------------------------------------------------------


def _box_app(monkeypatch, **env):
    monkeypatch.delenv(config.ADMIN_KEY_SECRET, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    return runpy.run_path(str(BOX_APP))


def test_the_box_reads_the_admin_key(monkeypatch):
    module = _box_app(monkeypatch, FAL_SANDBOX_ADMIN_KEY="key")
    seen = []
    module["_admin_client"].__globals__["SyncServerlessClient"] = lambda api_key: (
        seen.append(api_key)
    )
    module["_admin_client"]()
    assert seen == ["key"]


def test_the_admin_key_does_not_reach_your_code(monkeypatch):
    module = _box_app(monkeypatch, FAL_SANDBOX_ADMIN_KEY="key")
    env = module["_user_env"]()
    assert config.ADMIN_KEY_SECRET not in env
    wrapped, _ = execute.wrap(["true"])
    assert "unset FAL_SANDBOX_ADMIN_KEY" in wrapped[2]
    with pytest.raises(ValueError, match="watchdog"):
        config.check_env_name(config.ADMIN_KEY_SECRET, "--set-env")


def test_ssh_sessions_do_not_get_the_admin_key(monkeypatch, tmp_path):
    from fal.dev.remote import ssh_setup

    monkeypatch.setenv("FAL_SANDBOX_ADMIN_KEY", "key")
    monkeypatch.setenv("KEPT_VAR", "yes")
    text = ssh_setup.config_text("$ENV", tmp_path / "k", [config.ADMIN_KEY_SECRET])
    assert "KEPT_VAR=yes" in text and "ADMIN_KEY" not in text


def test_the_laptop_accepts_the_admin_key_secret():
    box = make_box()
    box._say = MagicMock()
    box.client.secrets.list.return_value = [
        SimpleNamespace(name=config.ADMIN_KEY_SECRET, default_exposed=False)
    ]
    box.check_admin_key()
    box._say.assert_not_called()


def test_a_missing_admin_key_asks_for_it_by_name():
    box = make_box()
    box._say = MagicMock()
    box.client.secrets.list.return_value = []
    box.check_admin_key()
    assert "FAL_SANDBOX_ADMIN_KEY secret is not set" in box._say.call_args.args[0]


def test_an_exposed_admin_key_is_warned_about():
    box = make_box()
    box._say = MagicMock()
    box.client.secrets.list.return_value = [
        SimpleNamespace(name=config.ADMIN_KEY_SECRET, default_exposed=True)
    ]
    box.check_admin_key()
    said = " ".join(c.args[0] for c in box._say.call_args_list)
    assert config.ADMIN_KEY_SECRET in said


def test_shells_and_ssh_on_the_box_unset_the_admin_key(monkeypatch, tmp_path):
    module, home = _home(monkeypatch, tmp_path)
    module["_prepare_home"]()
    assert "unset FAL_SANDBOX_ADMIN_KEY" in (home / ".bashrc").read_text()
    monkeypatch.setenv("FAL_SANDBOX_ADMIN_KEY", "key")
    monkeypatch.setenv("KEPT_VAR", "yes")
    sshd = module["_sshd_config"](tmp_path / "k")
    assert "KEPT_VAR=yes" in sshd and "ADMIN_KEY" not in sshd


def _home(monkeypatch, tmp_path):
    module = runpy.run_path(str(BOX_APP))
    glb = module["_prepare_home"].__globals__
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(module["Path"], "home", staticmethod(lambda: home))
    monkeypatch.setitem(glb, "WORKSPACE", tmp_path / "ws")
    monkeypatch.setitem(glb, "CLAUDE_CONFIG_DIR", tmp_path / "ws" / "c")
    return module, home


def test_project_sandbox_ssh_sessions_do_not_get_the_admin_key(monkeypatch):
    from fal.dev import project_box

    seen = []
    box = MagicMock()
    box.run = lambda runner, command: seen.append(command) or (0, "")
    monkeypatch.setattr(project_box, "runtime_command", lambda project, c: c)
    project_box.prepare_ssh(box, "r1", {})
    (command,) = seen
    assert command[-1].split(",") == [config.ADMIN_KEY_SECRET]
    # The script really passes that argument to config_text as the excluded names.
    assert 'config_text(sys.argv[2], key, sys.argv[3].split(","))' in command[2]


# --- what the box prints --------------------------------------------------------


def test_the_dashboard_strips_the_log_prefix(monkeypatch):
    # As installed on the box: probe.py beside a flat config.py and signals.py.
    monkeypatch.syspath_prepend(str(Path(config.__file__).parent))
    monkeypatch.syspath_prepend(str(REMOTE))
    probe = runpy.run_path(str(REMOTE / "probe.py"), run_name="probe")
    assert probe["_unprefixed"]("sandbox: key missing") == "key missing"
    assert probe["_unprefixed"]("other") == "other"


def test_a_cleared_warning_removes_only_its_own_lines(monkeypatch, tmp_path):
    module = runpy.run_path(str(BOX_APP))
    warning = tmp_path / "warning"
    warning.write_text("sandbox: gpu gone\nsandbox: keep\n")
    module["_clear_warning"].__globals__["WARNING_FILE"] = warning
    module["_clear_warning"]("gpu")
    assert warning.read_text() == "sandbox: keep\n"


def test_sandbox_save_is_installed_and_reinstalled(monkeypatch, tmp_path):
    module = runpy.run_path(str(BOX_APP))
    path = tmp_path / "sandbox-save"
    monkeypatch.setattr(config, "SAVE_COMMAND", str(path))
    module["_install_save_script"]()
    module["_install_save_script"]()  # a restart reinstalls it
    assert "sandbox-save: saved" in path.read_text()


def test_the_laptop_runs_the_save_by_the_name_the_box_installs():
    assert config.SAVE_COMMAND == "/usr/local/bin/sandbox-save"


def test_save_reports_keep_their_meaning():
    assert box_cli._save_report("sandbox-save: saved /work (4.0K) in 1s") == (
        "/work saved (4.0K)"
    )
    assert (
        box_cli._save_report("sandbox-save: nothing to save")
        == "/work: nothing to save"
    )
    restored = (
        "sandbox-save: saved /work (1K) to x; y could not be restored, so it is kept"
    )
    assert box_cli._save_report(restored).startswith("/work: saved /work")


def test_claude_names_the_box_sandbox():
    source = Path(BOX_APP).read_text()
    assert "f'sandbox {BOX_NAME}'" in source


# --- a team's own `sandbox-<name>` app is never treated as a box ----------------


def _foreign(monkeypatch, owner=None):
    """A team box whose `sandbox-demo` app exists without the owner stamp."""
    box = make_box()
    box.stored_owner = lambda attempts=3: owner
    return box


def test_every_command_refuses_an_unstamped_sandbox_app(monkeypatch):
    box = _foreign(monkeypatch)
    with pytest.raises(box_module.DevError, match="did not deploy"):
        box.ensure_sandbox()


def test_a_stamped_box_is_checked_once_per_team(monkeypatch):
    box = _foreign(monkeypatch, owner="me")
    box.ensure_sandbox()
    box.stored_owner = MagicMock(side_effect=AssertionError("looked again"))
    box.ensure_sandbox()
    # The same name on another team is that team's app: checked again.
    other = _foreign(monkeypatch)
    other.account = Account("other-team", False)
    with pytest.raises(box_module.DevError, match="did not deploy"):
        other.ensure_sandbox()


def test_other_apps_and_new_names_need_no_stamp(monkeypatch):
    box = _foreign(monkeypatch)
    box.stored_owner = MagicMock(side_effect=AssertionError("looked"))
    box.app = "api"
    box.ensure_sandbox()
    new = make_box(deployed=False)
    new.stored_owner = lambda attempts=3: None
    new.ensure_sandbox()


def test_get_box_runs_the_check_for_every_command(monkeypatch):
    from fal.dev.cli import common

    seen = []
    monkeypatch.setattr(common, "resolve_account", lambda *a, **k: Account("t", 0))
    monkeypatch.setattr(Box, "ensure_sandbox", lambda self: seen.append(self.name))
    args = SimpleNamespace(name="demo", host=None, team=None)
    common.get_box(args, quiet=True, remember=False)
    assert seen == ["demo"]


def test_delete_refuses_an_unstamped_sandbox_app(monkeypatch):
    box = _foreign(monkeypatch)
    box.delete = MagicMock()
    monkeypatch.setattr(box_cli, "get_box", lambda *a, **k: box)
    args = SimpleNamespace(name="demo", yes=True, host=None, json=False)
    with pytest.raises(box_module.DevError, match="did not deploy"):
        box_cli.cmd_delete(args)
    box.delete.assert_not_called()


def test_list_never_reads_a_hold_on_an_unstamped_sandbox_app(monkeypatch):
    box = _foreign(monkeypatch)
    box.hold_until = MagicMock()
    assert inventory._hold(box) == (None, False)
    box.hold_until.assert_not_called()

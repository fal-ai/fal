"""New sandboxes are `sandbox-<name>`; boxes made as `devbox-<name>` keep working."""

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
from fal.dev.box import (
    BOX_APP,
    REMOTE,
    Box,
    install_ssh_config,
    resolve_app,
    ssh_config,
)
from fal.dev.cli import box as box_cli

from .fakes import make_box


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    monkeypatch.setattr(state, "STATE_DIR", tmp_path / "dev-state")


def _client(aliases=(), volumes=None):
    client = MagicMock()
    client.apps.list.return_value = [MagicMock(alias=a) for a in aliases]
    return client, volumes


def _resolve(monkeypatch, aliases=(), volumes=None):
    client, volumes = _client(aliases, volumes)
    monkeypatch.setattr(box_module, "volume_names", lambda c: volumes)
    return resolve_app(client, "demo")


# --- which app a name means -------------------------------------------------


def test_a_new_name_gets_a_sandbox_app(monkeypatch):
    assert _resolve(monkeypatch, volumes=set()) == "sandbox-demo"


def test_an_old_box_is_found_by_its_devbox_app(monkeypatch):
    assert _resolve(monkeypatch, ["devbox-demo", "x"]) == "devbox-demo"


def test_a_sandbox_app_is_found(monkeypatch):
    assert _resolve(monkeypatch, ["sandbox-demo"]) == "sandbox-demo"


def test_the_old_app_wins_when_both_exist_and_says_so(monkeypatch, capsys):
    # Older CLIs only know devbox-demo, so both CLIs keep driving the same box.
    assert _resolve(monkeypatch, ["sandbox-demo", "devbox-demo"]) == "devbox-demo"
    assert "sandbox-demo also exists" in capsys.readouterr().err


def test_a_destroyed_old_box_comes_back_on_its_old_volume(monkeypatch):
    found = _resolve(monkeypatch, volumes={"devbox-demo", "other"})
    assert found == "devbox-demo"


def test_a_new_volume_beside_an_old_one_keeps_the_new_name(monkeypatch):
    found = _resolve(monkeypatch, volumes={"devbox-demo", "sandbox-demo"})
    assert found == "sandbox-demo"


def test_an_unknown_volume_list_means_a_new_name(monkeypatch):
    assert _resolve(monkeypatch, volumes=None) == "sandbox-demo"


def test_volume_names_is_none_when_the_server_cannot_list(monkeypatch):
    client = MagicMock()
    client._create_rest_client.return_value = MagicMock(base_url="http://x")
    monkeypatch.setattr(
        box_module.httpx, "get", lambda *a, **k: MagicMock(status_code=404)
    )
    assert box_module.volume_names(client) is None
    monkeypatch.setattr(
        box_module.httpx,
        "get",
        lambda *a, **k: MagicMock(
            status_code=200, json=lambda: [{"name": "devbox-a"}, {"name": "b"}]
        ),
    )
    assert box_module.volume_names(client) == {"devbox-a", "b"}


def test_a_box_resolves_once_and_names_its_volumes_like_its_app(monkeypatch):
    calls = []
    monkeypatch.setattr(
        box_module, "resolve_app", lambda client, name: calls.append(name) or "devbox-x"
    )
    box = Box("x", account=Account("me", True))
    assert (box.app, box.app) == ("devbox-x", "devbox-x")
    assert calls == ["x"]
    assert box.volume == "devbox-x"
    assert box.work_volume == "devwrk-x"
    new = Box("x", account=Account("me", True), app="sandbox-x")
    assert (new.volume, new.work_volume) == ("sandbox-x", "sandboxwork-x")


def test_the_old_work_volume_name_is_unchanged():
    # Before the rename: volume_name(name).replace("devbox-", "devwrk-", 1).
    for name in ("demo", "a" * 40, "ab-" + "c" * 37):
        old = config.volume_name(name, config.LEGACY_APP_PREFIX)
        expected = old.replace("devbox-", "devwrk-", 1)
        assert config.work_volume_name(name, config.LEGACY_APP_PREFIX) == expected


def test_box_names_come_from_either_prefix():
    assert config.box_name_of("sandbox-a") == "a"
    assert config.box_name_of("devbox-a") == "a"
    assert config.box_name_of("sandbox-") is None
    assert config.box_name_of("api") is None


def test_list_shows_old_and_new_boxes_and_team_counts_neither():
    client = MagicMock()
    apps = [
        MagicMock(alias=a, min_concurrency=0, active_runners=0, machine_types=[])
        for a in ("sandbox-b", "api", "devbox-a")
    ]
    client.apps.list.return_value = apps
    rows = inventory.list_boxes(client, Account("me", True), None)
    assert [(r.name, r.app, r.volume) for r in rows] == [
        ("a", "devbox-a", "devbox-a"),
        ("b", "sandbox-b", "sandbox-b"),
    ]
    assert team.production_apps(client) == ["api"]


def test_the_box_learns_its_app_name_at_deploy(monkeypatch):
    monkeypatch.setenv(config.ENV_NAME, "demo")
    monkeypatch.setenv(config.ENV_APP, "devbox-demo")
    assert runpy.run_path(str(BOX_APP))["APP_NAME"] == "devbox-demo"
    monkeypatch.delenv(config.ENV_APP)
    assert runpy.run_path(str(BOX_APP))["APP_NAME"] == "sandbox-demo"


def test_deploy_passes_the_app_name_to_the_box(monkeypatch):
    box = make_box(min_concurrency=0)
    box.app = "devbox-demo"
    box.client.apps.list.return_value[0].alias = "devbox-demo"
    box.stop = MagicMock(return_value=True)
    seen = {}

    def deploy(*args, **kwargs):
        seen["env"] = os.environ.get(config.ENV_APP)
        seen["app_name"] = kwargs["app_name"]

    box.client.deploy = deploy
    box.deploy(machine_type="M")
    assert seen == {"env": "devbox-demo", "app_name": "devbox-demo"}


# --- remembered state ----------------------------------------------------------


def test_state_of_an_old_box_is_read_and_forgotten_under_either_name():
    state.update_box("devbox-demo", None, project={"app": "x"}, team="old")
    state.update_box("sandbox-demo", None, team="new")
    assert state.load_box("sandbox-demo", None)["project"] == {"app": "x"}
    assert state.load_box("sandbox-demo", None)["team"] == "new"
    assert state.load_box("devbox-demo", None)["team"] == "old"
    state.forget_box("devbox-demo", None)
    assert state.load_box("sandbox-demo", None) == {}


# --- ssh ---------------------------------------------------------------------


def test_ssh_config_keeps_the_devbox_host_for_an_old_box(monkeypatch, tmp_path):
    monkeypatch.setattr(box_cli.Path, "home", lambda: tmp_path)
    monkeypatch.setattr(box_cli, "_proxy_fal", lambda: ("fal", None))
    monkeypatch.setattr(
        box_cli, "get_box", lambda *a, **k: SimpleNamespace(app="devbox-demo")
    )
    args = SimpleNamespace(name="demo", host=None, team=None, install=False)
    out = []
    monkeypatch.setattr("builtins.print", out.append)
    box_cli.cmd_ssh_config(args)
    assert out[0].startswith("Host devbox-demo\n    HostName devbox-demo")


def test_ssh_config_offline_keeps_the_installed_host(monkeypatch, tmp_path):
    path = tmp_path / ".ssh" / "config"
    install_ssh_config(path, "demo", ssh_config("demo", "fal", alias="devbox-demo"))

    def offline(*a, **k):
        raise box_module.DevError("not logged in")

    monkeypatch.setattr(box_cli, "get_box", offline)
    args = SimpleNamespace(name="demo", host=None, team=None)
    assert box_cli._ssh_alias(args, "demo", path) == "devbox-demo"
    assert box_cli._ssh_alias(args, "other", path) == "sandbox-other"


# --- the watchdog's key ---------------------------------------------------------


def _box_app(monkeypatch, **env):
    for name in config.ADMIN_KEY_SECRETS:
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    return runpy.run_path(str(BOX_APP))


def test_the_box_reads_the_old_admin_key_when_the_new_one_is_unset(monkeypatch):
    module = _box_app(monkeypatch, DEVBOX_ADMIN_KEY="old")
    seen = []
    module["_admin_client"].__globals__["SyncServerlessClient"] = (
        lambda api_key: seen.append(api_key)
    )
    module["_admin_client"]()
    assert seen == ["old"]
    assert module["_admin_key_name"]() == "DEVBOX_ADMIN_KEY"


def test_the_new_admin_key_wins(monkeypatch):
    module = _box_app(monkeypatch, DEVBOX_ADMIN_KEY="old", FAL_SANDBOX_ADMIN_KEY="new")
    seen = []
    module["_admin_client"].__globals__["SyncServerlessClient"] = (
        lambda api_key: seen.append(api_key)
    )
    module["_admin_client"]()
    assert seen == ["new"]


def test_neither_admin_key_reaches_your_code(monkeypatch):
    module = _box_app(monkeypatch, DEVBOX_ADMIN_KEY="old", FAL_SANDBOX_ADMIN_KEY="new")
    env = module["_user_env"]()
    assert not set(config.ADMIN_KEY_SECRETS) & set(env)
    wrapped, _ = execute.wrap(["true"])
    assert "unset FAL_SANDBOX_ADMIN_KEY DEVBOX_ADMIN_KEY" in wrapped[2]
    for name in config.ADMIN_KEY_SECRETS:
        with pytest.raises(ValueError, match="watchdog"):
            config.check_env_name(name, "--set-env")


def test_ssh_sessions_get_neither_admin_key(monkeypatch, tmp_path):
    from fal.dev.remote import ssh_setup

    monkeypatch.setenv("DEVBOX_ADMIN_KEY", "old")
    monkeypatch.setenv("FAL_SANDBOX_ADMIN_KEY", "new")
    monkeypatch.setenv("KEPT_VAR", "yes")
    text = ssh_setup.config_text("$ENV", tmp_path / "k", config.ADMIN_KEY_SECRETS)
    assert "KEPT_VAR=yes" in text and "ADMIN_KEY" not in text


@pytest.mark.parametrize("name", config.ADMIN_KEY_SECRETS)
def test_the_laptop_accepts_either_admin_key_secret(name):
    box = make_box()
    box._say = MagicMock()
    box.client.secrets.list.return_value = [
        SimpleNamespace(name=name, default_exposed=False)
    ]
    box.check_admin_key()
    box._say.assert_not_called()


def test_a_missing_admin_key_asks_for_the_new_name():
    box = make_box()
    box._say = MagicMock()
    box.client.secrets.list.return_value = []
    box.check_admin_key()
    assert "FAL_SANDBOX_ADMIN_KEY secret is not set" in box._say.call_args.args[0]


# --- what the box prints --------------------------------------------------------


def test_the_dashboard_strips_the_old_and_new_log_prefix(monkeypatch):
    # As installed on the box: probe.py beside a flat config.py and signals.py.
    monkeypatch.syspath_prepend(str(Path(config.__file__).parent))
    monkeypatch.syspath_prepend(str(REMOTE))
    probe = runpy.run_path(str(REMOTE / "probe.py"), run_name="probe")
    assert probe["_unprefixed"]("devbox: key missing") == "key missing"
    assert probe["_unprefixed"]("sandbox: key missing") == "key missing"
    assert probe["_unprefixed"]("other") == "other"


def test_a_cleared_warning_goes_under_either_prefix(monkeypatch, tmp_path):
    module = runpy.run_path(str(BOX_APP))
    warning = tmp_path / "warning"
    warning.write_text("devbox: gpu gone\nsandbox: gpu gone\nsandbox: keep\n")
    module["_clear_warning"].__globals__["WARNING_FILE"] = warning
    module["_clear_warning"]("gpu")
    assert warning.read_text() == "sandbox: keep\n"


def test_save_reports_read_either_script_name():
    for name in ("sandbox-save", "devbox-save"):
        assert box_cli._save_report(f"{name}: saved /work (4.0K) in 1s") == (
            "/work saved (4.0K)"
        )


def test_sandbox_save_is_installed_with_devbox_save_beside_it(monkeypatch, tmp_path):
    module = runpy.run_path(str(BOX_APP))
    new, old = tmp_path / "sandbox-save", tmp_path / "devbox-save"
    monkeypatch.setattr(config, "SAVE_COMMANDS", (str(new), str(old)))
    module["_install_save_script"]()
    module["_install_save_script"]()  # a restart reinstalls it
    assert "sandbox-save: saved" in new.read_text()
    assert old.readlink() == new


def test_claude_keeps_the_old_folder_on_a_box_that_has_it(monkeypatch, tmp_path):
    module = runpy.run_path(str(BOX_APP))
    old, new = tmp_path / "fal-devbox", tmp_path / "fal-sandbox"
    monkeypatch.setattr(config, "LEGACY_CLAUDE_WORKDIR", str(old))
    monkeypatch.setattr(config, "CLAUDE_WORKDIR", str(new))
    assert module["_claude_workdir"]() == str(new)
    old.mkdir()
    assert module["_claude_workdir"]() == str(old)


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


def test_old_boxes_and_new_names_need_no_stamp(monkeypatch):
    box = _foreign(monkeypatch)
    box.stored_owner = MagicMock(side_effect=AssertionError("looked"))
    box.app = "devbox-demo"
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


def test_destroy_refuses_an_unstamped_sandbox_app(monkeypatch):
    box = _foreign(monkeypatch)
    box.destroy = MagicMock()
    monkeypatch.setattr(box_cli, "get_box", lambda *a, **k: box)
    args = SimpleNamespace(name="demo", yes=True, host=None, json=False)
    with pytest.raises(box_module.DevError, match="did not deploy"):
        box_cli.cmd_destroy(args)
    box.destroy.assert_not_called()


def test_list_never_reads_a_hold_on_an_unstamped_sandbox_app(monkeypatch):
    box = _foreign(monkeypatch)
    box.hold_until = MagicMock()
    assert inventory._hold(box) == (None, False)
    box.hold_until.assert_not_called()


# --- an older box's /data is never swapped for an empty one ---------------------


def test_a_new_box_is_not_created_when_volumes_cannot_be_listed(monkeypatch):
    monkeypatch.setattr(box_module.time, "sleep", lambda s: None)
    box = make_box(deployed=False)
    box.volume_names = lambda: None
    with pytest.raises(box_module.DevError, match="older devbox-demo volume"):
        box.deploy(machine_type="M")
    box.client.volumes.create.assert_not_called()


def test_a_late_volume_list_finds_the_old_volume_before_the_deploy(monkeypatch):
    box = make_box(deployed=False)
    box.volume_names = lambda: {"devbox-demo"}
    box.client.volumes.create.return_value = "devbox-demo"
    names = []
    box.client.deploy = lambda *a, **k: names.append(k["app_name"])
    box.stop = MagicMock(return_value=True)
    box.deploy(machine_type="M")
    assert box.app == "devbox-demo" and names == ["devbox-demo"]
    assert box.volume == "devbox-demo"


def test_a_project_deploy_checks_for_an_old_volume_first(monkeypatch):
    from fal.dev import project_box

    box = make_box(deployed=False)
    box.check_no_older_volume = MagicMock(side_effect=box_module.DevError("stop"))
    monkeypatch.setattr(
        project_box, "check_owner", MagicMock(side_effect=AssertionError("late"))
    )
    with pytest.raises(box_module.DevError, match="stop"):
        project_box.deploy_project(box, MagicMock(), SimpleNamespace(take_over=False))


def test_the_name_lookup_rides_out_a_blip(monkeypatch):
    monkeypatch.setattr(box_module.time, "sleep", lambda s: None)
    monkeypatch.setattr(box_module, "volume_names", lambda c: set())
    client = MagicMock()
    client.apps.list.side_effect = [RuntimeError("503"), [MagicMock(alias="devbox-x")]]
    assert resolve_app(client, "x") == "devbox-x"


# --- details the first tests did not pin ------------------------------------------


def test_the_laptop_runs_the_save_by_the_name_every_box_has():
    assert config.SAVE_COMMAND == "/usr/local/bin/devbox-save"
    assert config.SAVE_COMMANDS == (
        "/usr/local/bin/sandbox-save",
        "/usr/local/bin/devbox-save",
    )


def test_shells_and_ssh_on_the_box_unset_both_admin_keys(monkeypatch, tmp_path):
    module, home = _home(monkeypatch, tmp_path)
    module["_prepare_home"]()
    assert (
        "unset FAL_SANDBOX_ADMIN_KEY DEVBOX_ADMIN_KEY" in (home / ".bashrc").read_text()
    )
    monkeypatch.setenv("DEVBOX_ADMIN_KEY", "old")
    monkeypatch.setenv("FAL_SANDBOX_ADMIN_KEY", "new")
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
    monkeypatch.setitem(glb, "STARSHIP_TOML", None)
    return module, home


@pytest.mark.parametrize("name", ["sandbox-save", "devbox-save"])
def test_save_reports_keep_their_meaning_under_either_name(name):
    assert box_cli._save_report(f"{name}: nothing to save") == "/work: nothing to save"
    restored = f"{name}: saved /work (1K) to x; y could not be restored, so it is kept"
    assert box_cli._save_report(restored).startswith("/work: saved /work")


def test_both_exposed_admin_keys_are_warned_about():
    box = make_box()
    box._say = MagicMock()
    box.client.secrets.list.return_value = [
        SimpleNamespace(name=n, default_exposed=True) for n in config.ADMIN_KEY_SECRETS
    ]
    box.check_admin_key()
    said = " ".join(c.args[0] for c in box._say.call_args_list)
    assert all(n in said for n in config.ADMIN_KEY_SECRETS)


def test_project_sandbox_ssh_sessions_get_neither_admin_key(monkeypatch, tmp_path):
    from fal.dev import project_box

    seen = []
    box = MagicMock()
    box.run = lambda runner, command: seen.append(command) or (0, "")
    monkeypatch.setattr(project_box, "runtime_command", lambda project, c: c)
    project_box.prepare_ssh(box, "r1", {})
    (command,) = seen
    excluded = command[-1].split(",")
    assert set(excluded) == set(config.ADMIN_KEY_SECRETS)
    # The script really passes that argument to config_text as the excluded names.
    assert 'config_text(sys.argv[2], key, sys.argv[3].split(","))' in command[2]

"""Regressions: delete re-checks ownership, up waits for /work, down finds the kind."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from dev.fakes import make_box, make_runner
from fal.dev import box as box_module
from fal.dev import config, state
from fal.dev.account import Account
from fal.dev.cli import box as cli
from fal.dev.errors import DevError


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    monkeypatch.setattr(state, "STATE_DIR", tmp_path / "state")
    monkeypatch.setattr(box_module.time, "sleep", lambda s: None)


# --- delete re-verifies ownership against the live app ---------------------------


def test_delete_ignores_a_cached_stamp_when_the_alias_was_reused(monkeypatch):
    box = make_box()
    # A past pass cached "ours"; the alias has since been taken by an unstamped app.
    state.update_box(box.app, box.host, stamped=f"{box.account.team}/{box.app}")
    box.stored_owner = lambda attempts=3: None
    deleted = MagicMock()
    monkeypatch.setattr(box_module, "_delete_app", deleted)
    with pytest.raises(DevError, match="did not deploy"):
        box.delete()
    deleted.assert_not_called()


def test_delete_goes_ahead_when_the_live_app_is_still_ours(monkeypatch):
    box = make_box()
    state.update_box(box.app, box.host, stamped=f"{box.account.team}/{box.app}")
    deleted = MagicMock(return_value=([], True))
    monkeypatch.setattr(box_module, "_delete_app", deleted)
    box.stored_owner = MagicMock(return_value="me")
    box.delete()
    box.stored_owner.assert_called_once()
    deleted.assert_called_once()


# --- up waits for /work ----------------------------------------------------------


def _up_box(statuses):
    box = make_box()
    box.start = MagicMock(return_value=make_runner("r1"))
    box.check_admin_key = MagicMock()
    box._stored_annotations = MagicMock(return_value={})
    box.runners = MagicMock(return_value=[])
    box.run = MagicMock(side_effect=[(0, s + "\n") for s in statuses])
    box._say = MagicMock()
    return box


def test_up_does_not_return_until_work_is_restored():
    box = _up_box(["pending", "pending", "restored"])
    box.up(60)
    assert box.run.call_count == 3


def test_up_says_when_work_could_not_be_restored():
    box = _up_box(["pending", "blocked"])
    box.up(60)
    said = " ".join(c.args[0] for c in box._say.call_args_list)
    assert "could not be restored" in said


def test_up_fails_loudly_when_the_restore_never_finishes(monkeypatch):
    clock = iter(range(0, 10_000, 30))
    monkeypatch.setattr(box_module.time, "time", lambda: next(clock))
    box = _up_box(["pending"] * 50)
    with pytest.raises(DevError, match="billing"):
        box.up(60)


# --- down finds a project sandbox from the server --------------------------------


class _Down:
    name = "demo"
    app = "sandbox-demo"
    account = SimpleNamespace(team="my-team")
    host = None

    def __init__(self, kind=None, error=None):
        self.kind, self.error = kind, error
        self.calls = []

    def stored_kind(self):
        if self.error:
            raise self.error
        return self.kind

    def down(self, no_save):
        self.calls.append(no_save)


def _down(monkeypatch, box):
    monkeypatch.setattr(cli, "get_box", lambda args: box)
    monkeypatch.setattr(cli, "_confirm_down", lambda b, a: None)
    console = MagicMock()
    args = SimpleNamespace(
        no_save=False, yes=True, name="demo", console=console, host=None, json=False
    )
    return cli.cmd_down(args)


def test_down_stops_a_project_sandbox_with_no_local_state(monkeypatch):
    box = _Down(kind=config.KIND_PROJECT)
    _down(monkeypatch, box)
    # Stopped as a project box: no /work save, which a project box cannot run.
    assert box.calls == [True]


def test_down_refuses_when_it_cannot_tell_the_kind(monkeypatch):
    box = _Down(error=DevError("endpoint down"))
    with pytest.raises(DevError, match="may still be billing"):
        _down(monkeypatch, box)
    assert box.calls == []


def test_down_still_saves_a_classic_sandbox(monkeypatch):
    box = _Down(kind=None)
    _down(monkeypatch, box)
    assert box.calls == [False]


def test_down_no_save_never_waits_on_the_kind_lookup(monkeypatch):
    box = _Down(error=DevError("endpoint down"))
    monkeypatch.setattr(cli, "get_box", lambda args: box)
    monkeypatch.setattr(cli, "_confirm_down", lambda b, a: None)
    args = SimpleNamespace(
        no_save=True, yes=True, name="demo", console=MagicMock(), host=None, json=False
    )
    cli.cmd_down(args)
    assert box.calls == [True]


def test_up_fails_fast_when_the_runner_disappears_during_the_restore():
    box = _up_box([])
    box.run = MagicMock(side_effect=DevError("gone"))
    box.runners = MagicMock(return_value=[])
    with pytest.raises(DevError, match="runner stopped"):
        box.up(60)


# --- an account with no name cannot prove an app is a sandbox --------------------


def _unnamed_box(deployed=True):
    box = make_box(deployed=deployed)
    box.account = Account(None, False, via_key=True)
    box.stored_owner = lambda attempts=3: None
    return box


def test_delete_refuses_an_existing_app_when_the_account_has_no_name(monkeypatch):
    box = _unnamed_box()
    deleted = MagicMock()
    monkeypatch.setattr(box_module, "_delete_app", deleted)
    with pytest.raises(DevError, match="cannot confirm"):
        box.delete()
    deleted.assert_not_called()


def test_ensure_sandbox_refuses_an_existing_app_when_the_account_has_no_name():
    with pytest.raises(DevError, match="cannot confirm"):
        _unnamed_box().ensure_sandbox()


def test_update_refuses_an_existing_app_when_the_account_has_no_name():
    box = _unnamed_box()
    box.stop = MagicMock()
    with pytest.raises(DevError, match="account has no name"):
        box.deploy(take_over=True)
    box.stop.assert_not_called()
    box.client.deploy.assert_not_called()


def test_a_new_sandbox_can_still_be_made_when_the_account_has_no_name():
    _unnamed_box(deployed=False).ensure_sandbox()


# --- ssh-proxy, update and project deploys without local state ---------------------


def _ssh_box(monkeypatch, kind=None):
    monkeypatch.setattr(box_module, "_is_windows", lambda: False)
    monkeypatch.setattr(
        box_module,
        "shell_session",
        lambda *a, **k: k["stdout"].write(box_module.SSH_READY_MARKER) or 0,
    )
    monkeypatch.setattr(box_module.sys, "stdout", MagicMock())
    box = make_box([])
    box.stored_kind = lambda: kind
    box.start = MagicMock(return_value=make_runner("r1"))
    box.wait_work_restored = MagicMock(return_value=True)
    return box


def test_a_cold_ssh_connection_waits_for_work_to_be_restored(monkeypatch):
    box = _ssh_box(monkeypatch)
    box.ssh_proxy(timeout=5)
    box.wait_work_restored.assert_called_once_with("r1", 5)


def test_a_slow_start_leaves_the_restore_wait_only_what_is_left(monkeypatch):
    box = _ssh_box(monkeypatch)
    clock = iter([1000.0, 1050.0, 1800.0])
    monkeypatch.setattr(box_module.time, "monotonic", lambda: next(clock))
    box.ssh_proxy(timeout=900)
    box.start.assert_called_once_with(850)
    box.wait_work_restored.assert_called_once_with("r1", 100)


def test_ssh_proxy_refuses_a_project_sandbox_before_waking_it(monkeypatch):
    box = _ssh_box(monkeypatch, kind=config.KIND_PROJECT)
    with pytest.raises(DevError, match="project sandbox"):
        box.ssh_proxy(timeout=5)
    box.start.assert_not_called()


def test_classic_update_will_not_replace_a_project_sandbox_with_no_local_state(
    monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    box = make_box()
    box.stored_kind = lambda: config.KIND_PROJECT
    box.deploy = MagicMock()
    monkeypatch.setattr(cli, "get_box", lambda *a, **k: box)
    monkeypatch.setattr(cli, "_confirm_deploy", lambda b, a: None)
    from fal.cli.main import parse_args

    args = parse_args(["sandbox", "update", "--name", "demo"])
    with pytest.raises(DevError, match="Project sandbox"):
        cli.cmd_update(args)
    box.deploy.assert_not_called()


def _project_box(monkeypatch, tmp_path, deployed=True):
    from fal.dev import project_box

    (tmp_path / "fal.sandbox.toml").write_text('[sandbox]\napp = "api"\n')
    (tmp_path / "pyproject.toml").write_text(
        '[tool.fal.apps.api]\nauth = "public"\nexposed_port = 8000\n'
        '[tool.fal.apps.api.image]\ndockerfile = "Dockerfile"\n'
    )
    (tmp_path / "Dockerfile").write_text("FROM python:3.11-slim\n")
    monkeypatch.chdir(tmp_path)
    box = make_box(deployed=deployed)
    box.ensure_volume = MagicMock(return_value="sandbox-demo")
    box.stop = MagicMock(return_value=True)
    box.check_secrets_exist = MagicMock()
    deploy = MagicMock()
    monkeypatch.setattr(project_box, "execute_prepared_deployment", deploy)
    return box, deploy


def test_a_project_deploy_ignores_secret_names_saved_for_another_account(
    monkeypatch, tmp_path
):
    from fal.cli.main import parse_args
    from fal.dev import project_box

    box, deploy = _project_box(monkeypatch, tmp_path)
    state.update_box(
        box.app,
        box.host,
        project={"team": box.account.team},
        secrets=["OTHER_TEAM_SECRET"],
        account="other-team",
    )
    args = parse_args(["sandbox", "update", "--name", "demo"])
    project_box.deploy_project(box, project_box.selection(args), args)

    host = deploy.call_args.args[0].loaded.function.options.host
    assert "OTHER_TEAM_SECRET" not in host.get("secrets", [])
    assert state.load_box(box.app, box.host)["account"] == box.account.team


def test_up_does_not_crash_after_the_runner_started_when_state_cannot_be_saved(
    monkeypatch, tmp_path
):
    from fal.cli.main import parse_args

    box, _ = _project_box(monkeypatch, tmp_path, deployed=False)
    box.start = MagicMock(return_value=make_runner("r1"))
    box._say = MagicMock()
    monkeypatch.setattr(cli, "get_box", lambda *a, **k: box)

    def read_only(*a, **k):
        raise OSError("read-only home")

    monkeypatch.setattr(state, "update_box", read_only)
    cli.cmd_up(parse_args(["sandbox", "up", "--name", "demo"]))
    box.start.assert_called_once()


def test_a_warm_ssh_connection_also_waits_for_work_to_be_restored(monkeypatch):
    # Editors open several connections; only the first one starts the runner.
    box = _ssh_box(monkeypatch)
    box.state = lambda: SimpleNamespace(runner=make_runner("r9"), code="ok")
    box.ssh_proxy(timeout=5)
    box.start.assert_not_called()
    box.wait_work_restored.assert_called_once_with("r9", 5)

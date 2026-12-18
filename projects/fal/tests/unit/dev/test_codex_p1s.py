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
    box.stored_annotations = MagicMock(return_value={})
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

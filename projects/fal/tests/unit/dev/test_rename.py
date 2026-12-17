"""`fal dev` became `fal sandbox`: the old command, config file and env still work."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from fal.cli.main import parse_args
from fal.cli.parser import FalParserExit
from fal.dev import envvars, guard, loading, state, transport
from fal.dev.cli.common import default_name
from fal.dev.cli.parser import LEGACY_NOTE
from fal.dev.errors import DevError
from fal.dev.media import preview, term_media
from fal.dev.project import resolve_project


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    monkeypatch.setattr(state, "STATE_DIR", tmp_path / "dev-state")
    monkeypatch.chdir(tmp_path)


def _run(monkeypatch, handler, argv):
    seen = []
    monkeypatch.setattr(f"fal.dev.cli.box.cmd_{handler}", seen.append)
    args = parse_args(argv)
    args.func(args)
    return seen[0]


# --- the command -------------------------------------------------------------


def test_fal_dev_runs_the_same_command_and_points_at_fal_sandbox(monkeypatch, capsys):
    new = _run(monkeypatch, "list", ["sandbox", "list", "--all"])
    assert LEGACY_NOTE not in capsys.readouterr().err

    old = _run(monkeypatch, "list", ["dev", "list", "--all"])
    out, err = capsys.readouterr()

    assert old.all and new.all
    assert err.count(LEGACY_NOTE) == 1
    # stdout stays clean for --json and scripts.
    assert LEGACY_NOTE not in out


def test_fal_dev_ssh_proxy_stays_quiet_for_entries_written_before_the_rename(
    monkeypatch, capsys
):
    _run(monkeypatch, "ssh_proxy", ["dev", "ssh-proxy", "--name", "demo"])

    assert LEGACY_NOTE not in capsys.readouterr().err


def test_fal_help_lists_sandbox_and_hides_dev(capsys):
    with pytest.raises(FalParserExit):
        parse_args(["--help"])
    listed = capsys.readouterr().out.split("Commands:")[1]
    names = {line.split()[0] for line in listed.splitlines() if line.strip()}

    assert "sandbox" in names
    assert "dev" not in names


def test_fal_dev_help_says_it_is_the_old_name(capsys):
    with pytest.raises(FalParserExit):
        parse_args(["dev", "--help"])

    assert "is now `fal sandbox`" in capsys.readouterr().out


# --- the config file ---------------------------------------------------------


def _project(tmp_path: Path) -> None:
    (tmp_path / ".git").mkdir()
    (tmp_path / "app.py").write_text("class Model: pass")


def test_fal_devbox_toml_is_still_read_with_a_rename_hint(tmp_path, capsys):
    _project(tmp_path)
    (tmp_path / "fal.devbox.toml").write_text('[devbox]\napp = "app.py::Model"\n')

    project = resolve_project(tmp_path)

    assert project and project.app == "app.py::Model"
    assert "rename it to fal.sandbox.toml" in capsys.readouterr().err


def test_fal_sandbox_toml_wins_over_fal_devbox_toml_beside_it(tmp_path, capsys):
    _project(tmp_path)
    (tmp_path / "fal.sandbox.toml").write_text('[sandbox]\napp = "new"\n')
    (tmp_path / "fal.devbox.toml").write_text('[devbox]\napp = "old"\n')

    project = resolve_project(tmp_path)

    assert project and project.app == "new"
    assert "fal.devbox.toml is ignored" in capsys.readouterr().err


def test_a_renamed_file_may_keep_its_devbox_table(tmp_path, capsys):
    _project(tmp_path)
    (tmp_path / "fal.sandbox.toml").write_text('[devbox]\napp = "app.py::Model"\n')

    project = resolve_project(tmp_path)

    assert project and project.app == "app.py::Model"
    assert capsys.readouterr().err == ""


def test_both_tables_in_one_file_is_an_error(tmp_path):
    _project(tmp_path)
    (tmp_path / "fal.sandbox.toml").write_text(
        '[sandbox]\napp = "a"\n[devbox]\napp = "b"\n'
    )

    with pytest.raises(DevError, match=r"both \[sandbox\] and \[devbox\]"):
        resolve_project(tmp_path)


# --- environment variables ---------------------------------------------------


def test_the_old_env_name_still_works(monkeypatch):
    monkeypatch.setenv("FAL_DEV_NAME", "old-name")

    assert default_name() == "old-name"


def test_the_new_env_name_wins_over_the_old_one(monkeypatch):
    monkeypatch.setenv("FAL_DEV_NAME", "old-name")
    monkeypatch.setenv("FAL_SANDBOX_NAME", "new-name")

    assert default_name() == "new-name"


def test_an_empty_new_name_keeps_an_old_guardrail():
    # Empty always meant unset, so it must not switch off an old limit.
    env = {"FAL_SANDBOX_MAX_GPUS": "", "FAL_DEV_MAX_GPUS": "1"}

    assert envvars.get("FAL_SANDBOX_MAX_GPUS", env) == "1"


class _Tty:
    encoding = "utf-8"

    def isatty(self):
        return True


def _limits(machine_type, num_gpus):
    try:
        guard.check_limits(machine_type, num_gpus)
    except DevError:
        return "refused"
    return "allowed"


# Each reader goes through envvars.get, so each still honors its FAL_DEV_* name.
@pytest.mark.parametrize(
    "name, value, read, expected",
    [
        ("OWNER", "ci-bot", guard.identity, "ci-bot"),
        ("MAX_GPUS", "1", lambda: _limits("GPU-H100", 2), "refused"),
        ("ALLOWED_MACHINES", "M", lambda: _limits("GPU-H100", 1), "refused"),
        ("CONNECT_TIMEOUT", "12.5", transport._connect_timeout, 12.5),
        ("NO_ANIMATION", "1", lambda: loading.animation_enabled(_Tty()), False),
        ("PREVIEW_MAX_MB", "1", preview.max_bytes, 1024 * 1024),
        (
            "PREVIEW_ROWS",
            "12",
            lambda: term_media.max_rows_for(term_media.detect(isatty=False)),
            11,
        ),
        (
            "PREVIEW",
            "blocks",
            lambda: term_media.detect(isatty=False).protocol,
            "blocks",
        ),
    ],
)
def test_each_setting_still_reads_its_old_name(
    monkeypatch, name, value, read, expected
):
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setenv(f"FAL_DEV_{name}", value)

    assert read() == expected


def test_the_preview_flag_wins_over_the_old_preview_off(monkeypatch):
    monkeypatch.setenv("TERM_PROGRAM", "iTerm.app")
    monkeypatch.setenv("FAL_DEV_PREVIEW", "off")

    term = term_media.terminal_for(SimpleNamespace(preview=True))

    assert term.protocol != term_media.OFF

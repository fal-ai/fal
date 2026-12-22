import json
import os
import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from dev.fakes import make_box, make_runner
from fal.cli.main import parse_args
from fal.cli.parser import FalParserExit
from fal.dev import state
from fal.dev.cli import box as cli
from fal.dev.errors import DevError


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(state, "STATE_DIR", tmp_path / ".state")
    (tmp_path / "fal.sandbox.toml").write_text(
        '[sandbox]\napp = "api"\nmachine_type = "M"\n'
    )
    (tmp_path / "pyproject.toml").write_text(
        '[tool.fal.apps.api]\nauth = "public"\nexposed_port = 8000\n'
        '[tool.fal.apps.api.image]\ndockerfile = "Dockerfile"\n'
    )
    (tmp_path / "Dockerfile").write_text("FROM python:3.11-slim\n")


@pytest.mark.parametrize(
    "fields, expected",
    [
        ([{"id": "t", "name": "_fal-type:sandbox"}], True),
        ([{"id": "t", "name": "type:sandbox"}], False),
        ([], False),
        ({"detail": "nope"}, None),
    ],
)
def test_status_reads_the_server_sandbox_tag(monkeypatch, fields, expected):
    import httpx

    box = make_box()
    rest = box.client._create_rest_client.return_value
    rest.base_url = "https://rest.example"
    rest.get_headers.return_value = {}
    response = httpx.Response(200, json=fields)
    request = MagicMock(return_value=response)
    monkeypatch.setattr(httpx, "get", request)
    assert box.is_sandbox() is expected
    assert request.call_args.kwargs["params"] == {
        "entity_type": "app",
        "entity_id": "sandbox-demo",
    }
    assert request.call_args.args[0].endswith("/tags/assignments/")


def test_preview_does_not_authenticate(monkeypatch, capsys):
    monkeypatch.setattr(cli, "get_box", lambda *a, **kw: pytest.fail("authenticated"))
    cli.cmd_up(parse_args(["sandbox", "up", "--dry-run", "--json"]))
    plan = json.loads(capsys.readouterr().out)
    assert plan["source"] == "api"
    assert plan["mode"] == "workspace"
    assert plan["machine_type"] == "M"
    assert plan["auth"] == "private"


def test_project_lifecycle(monkeypatch, tmp_path, capsys):
    from fal.dev import project_box

    box = make_box(deployed=False)
    monkeypatch.setattr(cli, "get_box", lambda *a, **kw: box)
    box.account = type(box.account)("me", True)
    box.ensure_volume = MagicMock(return_value="sandbox-demo")
    box.start = MagicMock(return_value=make_runner("cpu", machine="M"))
    box.stop = MagicMock(return_value=True)
    deploy = MagicMock()
    monkeypatch.setattr(project_box, "execute_prepared_deployment", deploy)
    args = ["sandbox", "up", "--name", "demo", "--json"]
    parsed = parse_args(args)
    parsed.func(parsed)
    result = json.loads(capsys.readouterr().out)
    assert result["runner_id"] == "cpu"
    assert result["mode"] == "workspace"
    prepared = deploy.call_args.args[0]
    assert prepared.loaded.app_name == "sandbox-demo"
    assert prepared.loaded.app_auth == "private"
    assert prepared.loaded.function.options.environment["image"]["use_isolate"] is False
    assert not box.client.deploy.called
    box.client.apps.list.return_value = [MagicMock(alias=box.app, min_concurrency=1)]
    cli.cmd_up(parse_args(args))
    deploy.assert_called_once()
    assert box.start.call_count == 2
    box.save_work = MagicMock(side_effect=AssertionError("no snapshot script"))
    cli.cmd_down(parse_args(["sandbox", "down", "--yes"]))
    assert box.stop.call_count == 2


def test_no_project_no_implicit_gpu_preview(tmp_path, monkeypatch, capsys):
    (tmp_path / "fal.sandbox.toml").unlink()
    (tmp_path / "pyproject.toml").unlink()
    monkeypatch.setattr(cli, "get_box", lambda *a, **kw: pytest.fail("authenticated"))
    cli.cmd_up(parse_args(["sandbox", "up", "--dry-run", "--json"]))
    assert json.loads(capsys.readouterr().out)["mode"] == "classic"


@pytest.mark.parametrize("command", ["up", "update"])
def test_explicit_sandbox_overrides_configured_app(command, tmp_path, capsys):
    (tmp_path / "fal.sandbox.toml").write_text(
        '[sandbox]\napp = "api"\nmachine_type = "S"\n'
    )
    argv = ["sandbox", command, "--dockerfile", "Dockerfile", "--dry-run", "--json"]
    args = parse_args(argv)
    args.func(args)
    plan = json.loads(capsys.readouterr().out)
    assert plan["mode"] == "workspace"
    assert plan["machine_type"] == "S"


def test_standalone_sandbox_preview(capsys):
    args = parse_args(
        ["sandbox", "up", "--dockerfile", "Dockerfile", "--dry-run", "--json"]
    )
    args.func(args)
    result = json.loads(capsys.readouterr().out)
    assert Path(result["source"]).name == "Dockerfile"
    assert result["mode"] == "workspace"


def test_explicit_classic_skips_config(tmp_path, capsys):
    (tmp_path / "fal.sandbox.toml").write_text("this isn't toml")
    args = parse_args(["sandbox", "up", "--classic", "--dry-run", "--json"])
    args.func(args)
    assert json.loads(capsys.readouterr().out)["mode"] == "classic"


@pytest.mark.parametrize(
    "command, flag, value",
    [
        ("up", "--secret", "DEVBOX_WORK"),
        ("update", "--set-env", "CLAUDE_CONFIG_DIR=private-value"),
    ],
)
def test_classic_preview_rejects_path_overrides(capsys, command, flag, value):
    args = parse_args(["sandbox", command, "--classic", "--dry-run", flag, value])
    assert args.func(args) == 2
    output = capsys.readouterr()
    assert "is set by the sandbox" in output.err
    assert "private-value" not in output.out + output.err


@pytest.mark.parametrize(
    "persistent,secret", [(True, None), (False, None), (True, "DEVBOX_WORK")]
)
def test_project_box_isolated_storage_and_secrets(
    tmp_path, monkeypatch, persistent, secret
):
    from fal.dev import project_box

    (tmp_path / "fal.sandbox.toml").write_text(
        f'[sandbox]\napp = "api"\npersistent = {str(persistent).lower()}\n'
    )
    box = make_box(deployed=False)
    box.ensure_volume = MagicMock(side_effect=["sandbox-demo", "work-demo"])
    box.stop = MagicMock(return_value=True)
    box.check_secrets_exist = MagicMock()
    deploy = MagicMock()
    monkeypatch.setattr(project_box, "execute_prepared_deployment", deploy)
    # A project can use a secret whose name belongs to a classic sandbox path.
    flags = ["--secret", secret] if secret else []
    args = parse_args(["sandbox", "update", "--name", "demo", *flags])
    project_box.deploy_project(box, project_box.selection(args), args)
    host = deploy.call_args.args[0].loaded.function.options.host
    assert host["secrets"] == ([secret] if secret else [])
    assert host["volumes"]["/data"].name == "sandbox-demo"
    assert ("/work" in host["volumes"]) == persistent
    if persistent:
        assert host["volumes"]["/work"].name == "work-demo"


def test_redeploy_rejects_bad_source_before_stopping(monkeypatch, tmp_path):
    from fal.dev import project_box

    box = make_box()
    box.stop = MagicMock()
    state.update_box(
        box.app, None, project={"team": box.account.team, "mode": "workspace"}
    )
    args = parse_args(["sandbox", "update", "missing"])
    with pytest.raises(DevError, match="missing"):
        project_box.deploy_project(box, project_box.selection(args), args)
    box.stop.assert_not_called()
    box.client.apps.scale.assert_not_called()


def test_resume_ignores_serve_fields_saved_by_older_boxes(monkeypatch):
    from fal.dev import project_box

    box = make_box()
    box.start = MagicMock(return_value=make_runner("cpu"))
    monkeypatch.setattr(cli, "get_box", lambda *a, **kw: box)
    project = project_box.selection(parse_args(["sandbox", "up"]))
    state.update_box(
        box.app,
        None,
        project={
            "team": box.account.team,
            "fingerprint": project.fingerprint(),
            **project_box.describe(project),
            "mode": "serve",
            "serve_override": True,
            "idle_shutdown": True,
            "idle_minutes": 45,
        },
    )
    box.client.apps.scale.reset_mock()
    cli.cmd_up(parse_args(["sandbox", "up"]))
    box.start.assert_called_once()
    box.client.apps.scale.assert_not_called()


def test_serve_flags_are_gone():
    for flag in ("--serve", "--workspace"):
        with pytest.raises(FalParserExit):
            parse_args(["sandbox", "up", flag])


@pytest.mark.skipif(os.name == "nt", reason="runner script needs sh")
def test_workspace_commands_use_only_installed_app_environment(tmp_path):
    from fal.dev.project_box import runtime_command

    env = tmp_path / "cache" / "one"
    (env / "bin").mkdir(parents=True)
    # A script, not a /bin/echo symlink: multi-call coreutils dispatch on argv[0].
    fake_python = env / "bin" / "python"
    fake_python.write_text('#!/bin/sh\necho "$@"\n')
    fake_python.chmod(0o755)
    cmd = runtime_command(
        {"environment": "virtualenv"}, ["python", "hello world", "$USER"]
    )
    cmd[2] = cmd[2].replace("/root/.cache/isolate/virtualenv", str(tmp_path / "cache"))
    assert subprocess.check_output(cmd, text=True) == "hello world $USER\n"
    (tmp_path / "cache" / "two").symlink_to(env)
    assert subprocess.run(cmd, capture_output=True, check=False).returncode != 0
    assert runtime_command({"environment": "container"}, ["python"]) == ["python"]


@pytest.mark.skipif(os.name == "nt", reason="runner script needs sh")
@pytest.mark.parametrize("environment", ["container", "virtualenv"])
def test_project_exec_preserves_image_environment(monkeypatch, tmp_path, environment):
    from fal.dev import config, execute
    from fal.dev.project_box import runtime_command

    monkeypatch.setattr(config, "USER_ENV_FILE", str(tmp_path / "absent"))
    monkeypatch.setattr(execute, "LINGER_SECONDS", 0)
    probe = ["sh", "-c", 'echo "$CLAUDE_CONFIG_DIR:$DEVBOX_WORK"']
    cmd = runtime_command({"environment": environment}, probe)
    if environment == "virtualenv":
        bin_dir = tmp_path / "app" / "bin"
        bin_dir.mkdir(parents=True)
        (bin_dir / "python").symlink_to("/bin/sh")
        cmd[2] = cmd[2].replace("/root/.cache/isolate/virtualenv", str(tmp_path))
    wrapped, marker = execute.wrap(cmd)
    env = {"PATH": os.environ["PATH"], "CLAUDE_CONFIG_DIR": "/custom"}
    out = subprocess.check_output(wrapped, text=True, env=env)
    assert out.splitlines() == ["/custom:", marker.decode() + "0"]


def test_project_ssh_off_never_wakes_box(monkeypatch):
    box = make_box(min_concurrency=0)
    state.update_box(
        box.app, box.host, project={"team": box.account.team, "ssh": False}
    )
    box.start = MagicMock(side_effect=AssertionError("woke disabled box"))
    with pytest.raises(DevError, match="ssh"):
        box.ssh_proxy(timeout=5)


def test_project_ssh_enabled_uses_project_python(tmp_path):
    from fal.dev.project_box import selection

    (tmp_path / "fal.sandbox.toml").write_text(
        '[sandbox]\napp = "api"\n[features]\nssh = true\n'
    )
    assert selection(parse_args(["sandbox", "up"])).ssh


def test_project_ssh_configuration_is_sent_only_to_the_runner():
    from fal.dev.project_box import prepare_ssh

    box = make_box()
    box.run = MagicMock(return_value=(0, ""))
    prepare_ssh(box, "cpu", {"environment": "container"})
    runner, command = box.run.call_args.args
    assert runner == "cpu"
    assert command[:2] == ["python3", "-c"]
    compile(command[2], "ssh_setup", "exec")
    assert "PasswordAuthentication no" in command[4]


def test_up_remembers_choice_in_multi_app_folder(tmp_path, monkeypatch):
    from fal.dev import project_box

    (tmp_path / "fal.sandbox.toml").unlink()
    with (tmp_path / "pyproject.toml").open("a") as config:
        config.write("\n[tool.fal.apps.other]\nref = 'other.py::App'\n")
    box = make_box(deployed=False)
    box.ensure_volume = MagicMock(return_value="sandbox-demo")
    box.stop = MagicMock(return_value=True)
    monkeypatch.setattr(project_box, "execute_prepared_deployment", MagicMock())
    args = parse_args(["sandbox", "update", "api", "--name", "demo"])
    box.host = args.host
    project_box.deploy_project(box, project_box.selection(args), args)
    resume = parse_args(["sandbox", "up", "--name", "demo"])
    assert project_box.selection(resume).app == "api"
    with pytest.raises(DevError, match="multiple"):
        project_box.selection(parse_args(["sandbox", "up", "--name", "other"]))


def test_dockerfile_selects_the_same_mode_on_up_and_update():
    from fal.dev import project_box

    up = parse_args(["sandbox", "up", "--dockerfile", "Dockerfile"])
    update = parse_args(["sandbox", "update", "--dockerfile", "Dockerfile"])
    assert project_box.selection(up).dockerfile.name == "Dockerfile"
    assert project_box.selection(update).dockerfile.name == "Dockerfile"


def test_agent_dockerfile_is_a_classic_sandbox_and_conflicts_with_a_source():
    from fal.dev import project_box

    update = parse_args(["sandbox", "update", "--agent-dockerfile", "Dockerfile"])
    assert project_box.selection(update) is None
    assert update.agent_dockerfile == "Dockerfile"
    both = parse_args(
        ["sandbox", "update", "--agent-dockerfile", "A", "--dockerfile", "B"]
    )
    with pytest.raises(DevError, match="not both"):
        project_box.selection(both)


def test_sandbox_flag_is_gone():
    with pytest.raises(FalParserExit):
        parse_args(["sandbox", "up", "--sandbox", "Dockerfile"])


def test_agent_dockerfile_is_update_only():
    with pytest.raises(FalParserExit):
        parse_args(["sandbox", "up", "--agent-dockerfile", "Dockerfile"])


@pytest.mark.parametrize("command", ["deploy", "destroy", "dash", "view"])
def test_renamed_and_removed_commands_are_gone(command):
    with pytest.raises(FalParserExit):
        parse_args(["sandbox", command])


def test_explicit_serve_false_still_loads(tmp_path):
    from fal.dev.project import resolve_project

    (tmp_path / "fal.sandbox.toml").write_text(
        '[sandbox]\ndockerfile = "Dockerfile"\nserve = false\n'
    )
    (tmp_path / "Dockerfile").write_text("FROM python:3.12\n")
    explicit = resolve_project(tmp_path)
    (tmp_path / "fal.sandbox.toml").write_text('[sandbox]\ndockerfile = "Dockerfile"\n')
    assert explicit.fingerprint() == resolve_project(tmp_path).fingerprint()


def test_serve_true_is_rejected(tmp_path):
    from fal.dev.project import resolve_project

    (tmp_path / "fal.sandbox.toml").write_text(
        '[sandbox]\ndockerfile = "Dockerfile"\nserve = true\n'
    )
    (tmp_path / "Dockerfile").write_text("FROM python:3.12\n")
    with pytest.raises(DevError, match="serve is no longer supported"):
        resolve_project(tmp_path)


def test_up_rejection_does_not_echo_set_env_values():
    box = make_box()
    args = parse_args(["sandbox", "up", "--set-env", "TOKEN=s3cret"])
    with pytest.raises(DevError) as exc:
        cli._reject_create_only(args, box)
    shown = str(exc.value) + repr(exc.value.fixes)
    assert "s3cret" not in shown
    assert "--set-env TOKEN=" in shown


def test_reject_source_alias_collision(monkeypatch):
    from fal.dev import project_box

    box = make_box(deployed=False)
    box.app = "api"
    box.stop = MagicMock(return_value=True)
    deploy = MagicMock()
    monkeypatch.setattr(project_box, "execute_prepared_deployment", deploy)
    args = parse_args(["sandbox", "update", "--name", "demo"])
    with pytest.raises(DevError, match="source"):
        project_box.deploy_project(box, project_box.selection(args), args)
    deploy.assert_not_called()
    box.client.volumes.create.assert_not_called()


def test_delete_project_mentions_both_volumes():
    box = make_box()
    state.update_box(
        box.app, box.host, project={"team": box.account.team, "persistent": True}
    )
    summary = " ".join(cli._delete_summary(box, 1))
    assert "sandbox-demo" in summary and "sandboxwork-demo" in summary
    assert "snapshot" not in summary


@pytest.mark.parametrize("command", ["up", "update"])
def test_the_app_is_positional_like_fal_deploy(command):
    from fal.dev import project_box

    args = parse_args(["sandbox", command, "registry/video/app.py::MyApp"])
    assert args.app == "registry/video/app.py::MyApp"
    assert project_box.selection(args).app == "registry/video/app.py::MyApp"


def test_a_dot_means_this_folders_app():
    from fal.dev import project_box

    dot = project_box.selection(parse_args(["sandbox", "up", "."]))
    assert dot.app == project_box.selection(parse_args(["sandbox", "up"])).app == "api"


@pytest.mark.parametrize("app", ["api", "."])
def test_an_app_is_not_allowed_with_classic(app):
    with pytest.raises(FalParserExit):
        parse_args(["sandbox", "up", app, "--classic"])


def test_project_deploy_survives_an_unwritable_state_file(monkeypatch):
    from fal.dev import project_box

    box = make_box(deployed=False)
    box.ensure_volume = MagicMock(side_effect=["sandbox-demo", "work-demo"])
    box.stop = MagicMock(return_value=True)
    box._say = MagicMock()
    monkeypatch.setattr(project_box, "execute_prepared_deployment", MagicMock())

    def read_only(*args, **kwargs):
        raise OSError("read-only home")

    monkeypatch.setattr(state, "update_box", read_only)
    args = parse_args(["sandbox", "update", "--name", "demo"])
    project_box.deploy_project(box, project_box.selection(args), args)

    # The check runner is stopped after the write failed, and the user is told.
    box.stop.assert_called()
    said = [call.args[0] for call in box._say.call_args_list]
    assert any("could not save local state (read-only home)" in m for m in said)

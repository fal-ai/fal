import json
import os
import subprocess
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
    cli.cmd_up(parse_args(["sandbox", "up", "--dry-run", "--json", "--serve"]))
    plan = json.loads(capsys.readouterr().out)
    assert plan["source"] == "api"
    assert plan["mode"] == "serve"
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
    with pytest.raises(DevError, match="deploy"):
        cli.cmd_up(parse_args([*args, "--serve"]))
    assert box.start.call_count == 2
    box.save_work = MagicMock(side_effect=AssertionError("no snapshot script"))
    cli.cmd_down(parse_args(["sandbox", "down", "--yes"]))
    assert box.stop.call_count == 2


def test_served_project_idle_timeout_uses_platform_request_idle(monkeypatch, tmp_path):
    from fal.dev import project_box

    (tmp_path / "fal.sandbox.toml").write_text(
        '[sandbox]\napp = "api"\nserve = true\nidle_timeout = 45\n'
    )
    box = make_box(deployed=False)
    box.ensure_volume = MagicMock(return_value="sandbox-demo")
    box.start = MagicMock(return_value=make_runner("cpu", machine="M"))
    box.stop = MagicMock(return_value=True)
    monkeypatch.setattr(cli, "get_box", lambda *a, **kw: box)
    monkeypatch.setattr(project_box, "execute_prepared_deployment", MagicMock())

    cli.cmd_up(parse_args(["sandbox", "up", "--name", "demo"]))

    box.client.apps.scale.assert_called_once_with(
        box.app, min_concurrency=0, machine_types=None
    )


def test_live_idle_redeploy_waits_for_replacement(monkeypatch, tmp_path):
    from fal.dev import project_box

    (tmp_path / "fal.sandbox.toml").write_text(
        '[sandbox]\napp = "api"\nserve = true\nidle_timeout = 5\n'
    )
    box = make_box([make_runner("cpu", machine="M")], min_concurrency=0)
    box.ensure_volume = MagicMock(return_value="sandbox-demo")
    box.stop = MagicMock(return_value=True)
    box.start = MagicMock(return_value=make_runner("new", machine="M"))
    monkeypatch.setattr(project_box, "execute_prepared_deployment", MagicMock())
    monkeypatch.setattr(project_box, "saved_project", lambda _: {"idle_shutdown": True})
    args = parse_args(["sandbox", "deploy", "--name", "demo"])
    project_box.deploy_project(box, project_box.selection(args), args)
    box.start.assert_called_once()
    box.client.apps.scale.assert_called_once_with(
        box.app, min_concurrency=0, machine_types=None
    )


def test_workspace_project_rejects_idle_timeout_before_lookup(monkeypatch, tmp_path):
    (tmp_path / "fal.sandbox.toml").write_text(
        '[sandbox]\napp = "api"\nidle_timeout = 45\n'
    )
    monkeypatch.setattr(cli, "get_box", lambda *a, **kw: pytest.fail("authenticated"))

    with pytest.raises(DevError, match="served project apps"):
        cli.cmd_up(parse_args(["sandbox", "up"]))


def test_no_project_no_implicit_gpu_preview(tmp_path, monkeypatch, capsys):
    (tmp_path / "fal.sandbox.toml").unlink()
    (tmp_path / "pyproject.toml").unlink()
    monkeypatch.setattr(cli, "get_box", lambda *a, **kw: pytest.fail("authenticated"))
    cli.cmd_up(parse_args(["sandbox", "up", "--dry-run", "--json"]))
    assert json.loads(capsys.readouterr().out)["mode"] == "classic"


@pytest.mark.parametrize("command", ["up", "deploy"])
def test_explicit_sandbox_overrides_serving_app(command, tmp_path, capsys):
    (tmp_path / "fal.sandbox.toml").write_text(
        '[sandbox]\napp = "api"\nserve = true\nmachine_type = "S"\n'
    )
    argv = ["sandbox", command, "--sandbox", "Dockerfile", "--dry-run", "--json"]
    args = parse_args(argv)
    args.func(args)
    plan = json.loads(capsys.readouterr().out)
    assert plan["mode"] == "workspace"
    assert plan["machine_type"] == "S"
    with pytest.raises(DevError, match="cannot enable serve"):
        cli.cmd_up(parse_args(["sandbox", "up", "--sandbox", "Dockerfile", "--serve"]))


def test_standalone_sandbox_preview(capsys):
    args = parse_args(
        ["sandbox", "up", "--sandbox", "Dockerfile", "--dry-run", "--json"]
    )
    args.func(args)
    result = json.loads(capsys.readouterr().out)
    assert result["source"].endswith("/Dockerfile")
    assert result["mode"] == "workspace"


def test_explicit_classic_skips_config(tmp_path, capsys):
    (tmp_path / "fal.sandbox.toml").write_text("this isn't toml")
    args = parse_args(["sandbox", "up", "--classic", "--dry-run", "--json"])
    args.func(args)
    assert json.loads(capsys.readouterr().out)["mode"] == "classic"


@pytest.mark.parametrize("persistent", [True, False])
def test_project_box_isolated_storage_and_secrets(tmp_path, monkeypatch, persistent):
    from fal.dev import project_box

    (tmp_path / "fal.sandbox.toml").write_text(
        f'[sandbox]\napp = "api"\npersistent = {str(persistent).lower()}\n'
    )
    box = make_box(deployed=False)
    box.ensure_volume = MagicMock(side_effect=["sandbox-demo", "work-demo"])
    box.stop = MagicMock(return_value=True)
    deploy = MagicMock()
    monkeypatch.setattr(project_box, "execute_prepared_deployment", deploy)
    args = parse_args(["sandbox", "deploy", "--name", "demo"])
    project_box.deploy_project(box, project_box.selection(args), args)
    host = deploy.call_args.args[0].loaded.function.options.host
    assert host["secrets"] == []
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
    args = parse_args(["sandbox", "deploy", "missing"])
    with pytest.raises(DevError, match="missing"):
        project_box.deploy_project(box, project_box.selection(args), args)
    box.stop.assert_not_called()
    box.client.apps.scale.assert_not_called()


def test_resume_does_not_switch_to_workspace_after_explicit_serve(monkeypatch):
    from fal.dev import project_box

    box = make_box()
    box.start = MagicMock(return_value=make_runner("already-serving"))
    monkeypatch.setattr(cli, "get_box", lambda *a, **kw: box)
    args = parse_args(["sandbox", "up", "--serve"])
    project = project_box.selection(args)
    state.update_box(
        box.app,
        None,
        project={
            "team": box.account.team,
            "fingerprint": project.fingerprint(),
            **project_box.describe(project),
            "serve_override": True,
        },
    )
    cli.cmd_up(parse_args(["sandbox", "up"]))
    box.start.assert_called_once()


@pytest.mark.skipif(os.name == "nt", reason="runner script needs sh")
def test_workspace_commands_use_only_installed_app_environment(tmp_path):
    from fal.dev.project_box import runtime_command

    env = tmp_path / "cache" / "one"
    (env / "bin").mkdir(parents=True)
    (env / "bin" / "python").symlink_to("/bin/echo")
    cmd = runtime_command(
        {"environment": "virtualenv"}, ["python", "hello world", "$USER"]
    )
    cmd[2] = cmd[2].replace("/root/.cache/isolate/virtualenv", str(tmp_path / "cache"))
    assert subprocess.check_output(cmd, text=True) == "hello world $USER\n"
    (tmp_path / "cache" / "two").symlink_to(env)
    assert subprocess.run(cmd, capture_output=True, check=False).returncode != 0
    assert runtime_command({"environment": "container"}, ["python"]) == ["python"]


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
    args = parse_args(["sandbox", "deploy", "api", "--name", "demo"])
    box.host = args.host
    project_box.deploy_project(box, project_box.selection(args), args)
    resume = parse_args(["sandbox", "up", "--name", "demo"])
    assert project_box.selection(resume).app == "api"
    with pytest.raises(DevError, match="multiple"):
        project_box.selection(parse_args(["sandbox", "up", "--name", "other"]))


def test_dockerfile_alias_is_only_for_up():
    from fal.dev import project_box

    up = parse_args(["sandbox", "up", "--dockerfile", "Dockerfile"])
    assert project_box.selection(up).dockerfile.name == "Dockerfile"
    deploy = parse_args(["sandbox", "deploy", "--dockerfile", "Dockerfile"])
    assert project_box.selection(deploy) is None


def test_reject_source_alias_collision(monkeypatch):
    from fal.dev import project_box

    box = make_box(deployed=False)
    box.app = "api"
    box.stop = MagicMock(return_value=True)
    deploy = MagicMock()
    monkeypatch.setattr(project_box, "execute_prepared_deployment", deploy)
    args = parse_args(["sandbox", "deploy", "--name", "demo"])
    with pytest.raises(DevError, match="source"):
        project_box.deploy_project(box, project_box.selection(args), args)
    deploy.assert_not_called()
    box.client.volumes.create.assert_not_called()


def test_destroy_project_mentions_both_volumes():
    box = make_box()
    state.update_box(
        box.app, box.host, project={"team": box.account.team, "persistent": True}
    )
    summary = " ".join(cli._destroy_summary(box, 1))
    assert "sandbox-demo" in summary and "sandboxwork-demo" in summary
    assert "snapshot" not in summary


@pytest.mark.parametrize("command", ["up", "deploy"])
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

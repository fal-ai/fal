import os
import re
import runpy

import pytest

from fal.dev import config
from fal.dev.box import BOX_APP, REMOTE

# These run the Linux sandbox's own scripts and paths (bash, fcntl, /tmp, POSIX
# links); the rest of the file is portable.
linux_only = pytest.mark.skipif(os.name == "nt", reason="Linux sandbox code")


def test_box_app_loads_like_a_deploy(monkeypatch):
    """The deploy runs box_app.py as a file; its settings come from the environment."""
    monkeypatch.setenv(config.ENV_NAME, "demo")
    monkeypatch.setenv(config.ENV_MACHINE_TYPE, "GPU-B200")
    monkeypatch.setenv(config.ENV_PYTHON_VERSION, "3.12")
    monkeypatch.setenv(config.ENV_FAL_SPEC, "fal==1.84.0")
    module = runpy.run_path(str(BOX_APP))

    app = module["Sandbox"]
    assert module["APP_NAME"] == "sandbox-demo"
    assert app.machine_type == "GPU-B200"
    assert app.min_concurrency == 0
    assert app.image.build_args == {"PYTHON_VERSION": "3.12", "FAL_SPEC": "fal==1.84.0"}
    assert "nvidia/cuda" in app.image.dockerfile_str
    assert "devbox-save" in module["SAVE_SCRIPT"]
    assert sorted(module["PROBE_FILES"]) == ["config.py", "probe.py", "signals.py"]


def test_cpu_box_builds_the_lean_image_unless_you_bring_a_dockerfile(
    monkeypatch, tmp_path
):
    monkeypatch.setenv(config.ENV_NAME, "demo")
    monkeypatch.setenv(config.ENV_MACHINE_TYPE, "XS")
    args = runpy.run_path(str(BOX_APP))["Sandbox"].image.build_args
    assert args["BASE_IMAGE"] == "ubuntu:22.04"
    assert args["ML_STACK"] == "0"
    dockerfile = BOX_APP.with_name("Dockerfile").read_text()
    assert "ARG BASE_IMAGE=" in dockerfile and "ARG ML_STACK=" in dockerfile

    own = tmp_path / "Dockerfile"
    own.write_text("FROM scratch")
    monkeypatch.setenv(config.ENV_DOCKERFILE, str(own))
    args = runpy.run_path(str(BOX_APP))["Sandbox"].image.build_args
    assert "BASE_IMAGE" not in args and "ML_STACK" not in args


@pytest.mark.skipif(os.name == "nt", reason="runs bash scripts of the Linux sandbox")
@pytest.mark.parametrize("script", ["sandbox-save.sh", "bashrc.sh"])
def test_box_scripts_are_valid_bash_once_filled_in(script, tmp_path):
    import subprocess

    module = runpy.run_path(str(BOX_APP))
    text = module["_fill"](
        (REMOTE / "scripts" / script).read_text(),
        WORK="/work",
        WORK_PARENT="/",
        WORK_NAME="work",
        SNAPSHOT="/data/w.tar.zst",
        LEASE="/data/w.lease",
        STAMP="/tmp/stamp",
        INTERVAL=15,
        WORKSPACE="/data/devboxes/demo",
        WARNING_FILE="/tmp/w",
        WORK_PENDING="/tmp/p",
        PENDING_EXIT=75,
        SAVES_BLOCKED="/tmp/b",
    )
    path = tmp_path / script
    path.write_text(text)

    done = subprocess.run(
        ["bash", "-n", str(path)], capture_output=True, text=True, check=False
    )

    assert done.returncode == 0, done.stderr
    # Bash's own variables survive; the placeholders do not.
    assert ("$stamp" in text) == (script == "sandbox-save.sh")
    assert "$WORK" not in text


def test_sshd_config_carries_the_hosts_environment(monkeypatch, tmp_path):
    module = runpy.run_path(str(BOX_APP))
    monkeypatch.setattr(os, "environ", {})
    monkeypatch.setenv("CUDA_HOME", "/usr/local/cuda")
    monkeypatch.setenv(config.ADMIN_KEY_SECRET, "secret")

    text = module["_sshd_config"](tmp_path / "host_key")

    assert f"HostKey {tmp_path / 'host_key'}" in text
    assert '"CUDA_HOME=/usr/local/cuda"' in text
    assert "secret" not in text
    assert "$" not in text


def test_sshd_config_quotes_values_without_injecting_directives(monkeypatch, tmp_path):
    from fal.dev.remote import ssh_setup

    monkeypatch.setattr(
        os,
        "environ",
        {"JSON": r'{"path":"a\\b"}', "MULTI": "a\nPermitRootLogin yes"},
    )
    text = ssh_setup.config_text("SetEnv $ENV", tmp_path / "host_key", [])
    assert text == r'SetEnv "JSON={\"path\":\"a\\\\b\"}"'


def test_hold_script_never_shortens_a_longer_hold(tmp_path):
    import subprocess

    script = (REMOTE / "scripts" / "hold.sh").read_text()
    hold = tmp_path / "a hold file"

    def run(until):
        return subprocess.run(
            [
                "sh",
                "-c",
                script,
                "sh",
                str(hold),
                str(until),
                str(config.HOLD_KEPT_EXIT),
            ],
            capture_output=True,
            check=False,
        ).returncode

    assert run(100) == 0
    assert hold.read_text().strip() == "100"
    assert run(50) == config.HOLD_KEPT_EXIT
    assert hold.read_text().strip() == "100"
    assert run(200) == 0
    assert hold.read_text().strip() == "200"


def test_box_app_mounts_its_volume_at_data(monkeypatch):
    monkeypatch.setenv(config.ENV_VOLUME, "sandbox-demo")
    app = runpy.run_path(str(BOX_APP))["Sandbox"]
    assert app.host_kwargs["volumes"] == {"/data": "sandbox-demo"}

    monkeypatch.setenv(config.ENV_VOLUME, "")
    app = runpy.run_path(str(BOX_APP))["Sandbox"]
    assert "volumes" not in app.host_kwargs


def test_a_failed_gpu_query_never_lets_a_busy_box_look_idle():
    from fal.dev.remote import signals

    module = runpy.run_path(str(BOX_APP))
    gpu_activity = module["_gpu_activity"]
    busy = {"util_pct": 90}
    idle = {"util_pct": 0}
    patches = {
        "busy": ([busy], None),
        "idle": ([idle], None),
        "failed": ([], "nvidia-smi timed out"),
        # A CPU machine: no GPUs and no error, so idle shutdown runs on input.
        "cpu": ([], None),
    }
    original = signals.gpus
    try:
        results = {}
        for name, answer in patches.items():
            signals.gpus = lambda answer=answer: answer
            results[name] = gpu_activity()
    finally:
        signals.gpus = original

    assert results == {
        "busy": "GPU busy",
        "idle": None,
        "failed": "GPU status unknown",
        "cpu": None,
    }


def test_a_gpu_that_cannot_be_read_is_warned_about_once_then_cleared(tmp_path):
    from fal.dev.remote import signals

    module = runpy.run_path(str(BOX_APP))
    warning = tmp_path / "warning"
    module["_warn"].__globals__["WARNING_FILE"] = warning
    original = signals.gpus
    try:
        signals.gpus = lambda: ([], "timed out")
        for _ in range(5):
            assert module["_gpu_activity"]() == "GPU status unknown"
        assert warning.read_text().count("GPU status is unknown") == 1
        signals.gpus = lambda: ([{"util_pct": 0}], None)
        assert module["_gpu_activity"]() is None
    finally:
        signals.gpus = original

    assert warning.read_text() == ""


def test_persisted_dotfile_links_do_not_dangle(monkeypatch, tmp_path):
    from pathlib import Path

    module = runpy.run_path(str(BOX_APP))
    home, workspace = tmp_path / "home", tmp_path / "workspace"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: home)
    prepare = module["_prepare_home"]
    # The function's own globals, not the copy runpy returns.
    monkeypatch.setitem(prepare.__globals__, "WORKSPACE", workspace)
    monkeypatch.setitem(
        prepare.__globals__, "CLAUDE_CONFIG_DIR", workspace / ".home" / ".claude"
    )
    monkeypatch.setitem(
        prepare.__globals__, "BASHRC_BLOCK", "# >>> devbox >>>\n# <<< devbox <<<\n"
    )

    prepare()

    link = home / ".gitconfig"
    assert link.is_symlink() and link.resolve().exists()


def _env_block(**values):
    module = runpy.run_path(str(BOX_APP))
    return module["_fill"](
        (REMOTE / "scripts" / "bashrc_env.sh").read_text(),
        WORKSPACE="/data/devboxes/demo",
        **values,
    )


def _bashrc(**values):
    module = runpy.run_path(str(BOX_APP))
    return module["_fill"](
        (REMOTE / "scripts" / "bashrc.sh").read_text(),
        WORKSPACE="/data/devboxes/demo",
        WORK="/work",
        WARNING_FILE="/tmp/w",
        WORK_PENDING="/tmp/no-such-pending-file",
        BOX_NAME="demo",
        **values,
    )


@pytest.mark.skipif(os.name == "nt", reason="runs bash scripts of the Linux sandbox")
def test_bashrc_default_prompt_shows_box_gpu_path_and_branch(tmp_path):
    import subprocess

    text = _bashrc()
    assert "PS1=" in text
    # The prompt is set before .sandboxrc, so a user's PS1 there wins.
    assert text.index("PS1=") < text.index('.sandboxrc"')

    nvidia = tmp_path / "nvidia-smi"
    nvidia.write_text(
        "#!/bin/sh\necho 'NVIDIA RTX PRO 6000 Blackwell Server Edition'\n"
    )
    nvidia.chmod(0o755)
    repo = tmp_path / "repo"
    repo.mkdir()
    rc = tmp_path / "rc"
    rc.write_text(
        text.replace("/tmp/devbox-gpu-short", str(tmp_path / "gpu"))
        .replace('cd "/work"', "")
        .replace('cd "$WORK"', "")
    )
    script = (
        f'export PATH="{tmp_path}:$PATH" HOME={tmp_path}; PS1="x"; . {rc}; '
        f"cd {repo}; git init -q -b main . ; "
        'printf "%s\\n" "$(PROMPT_COMMAND= ; echo "${PS1@P}")"'
    )
    done = subprocess.run(
        ["bash", "-c", script], capture_output=True, text=True, check=False
    )
    plain = re.sub(r"\x1b\[[0-9;]*m", "", done.stdout)
    assert "demo RTXPRO6000" in plain, done.stderr
    assert "(main)" in plain


@pytest.mark.skipif(os.name == "nt", reason="runs bash scripts of the Linux sandbox")
def test_bashrc_prompt_skips_gpu_without_nvidia_smi(tmp_path):
    import subprocess

    rc = tmp_path / "rc"
    rc.write_text(_bashrc().replace("/tmp/devbox-gpu-short", str(tmp_path / "gpu")))
    done = subprocess.run(
        ["bash", "-c", f'PATH=/usr/bin:/bin; PS1=x; . {rc}; echo "${{PS1@P}}"'],
        capture_output=True,
        text=True,
        check=False,
    )
    # The login notice comes first; the prompt is the last line.
    plain = re.sub(r"\x1b\[[0-9;]*m", "", done.stdout).splitlines()[-1]
    assert plain.startswith("demo ")
    assert "RTX" not in plain and "H100" not in plain


def _uv_notes(tmp_path, cases):
    """Run each `(cwd, command)` with fake uv and python; the stderr notes it got."""
    import subprocess

    for tool in ("uv", "python3", "python"):
        fake = tmp_path / tool
        fake.write_text(f'#!/bin/sh\necho "ran {tool} $*"\nexit 3\n')
        fake.chmod(0o755)
    rc = tmp_path / "rc"
    rc.write_text(_env_block())
    results = []
    for cwd, command in cases:
        done = subprocess.run(
            [
                "bash",
                "-c",
                f'PATH="{tmp_path}:/usr/bin:/bin"; unset VIRTUAL_ENV; '
                f". {rc}; PWD={cwd}; {command}",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        results.append(
            (done.returncode, done.stdout.strip(), "network volume" in done.stderr)
        )
    return results


@pytest.mark.skipif(os.name == "nt", reason="runs bash scripts of the Linux sandbox")
def test_bashrc_warns_about_environments_on_the_data_volume(tmp_path):
    cases = [
        ("/data/voice", "uv venv"),
        ("/data/voice", "uv run x"),
        ("/data/voice", "uv sync"),
        ("/data/voice", "uv pip install x"),
        ("/work/voice", "uv venv"),
        ("/work/voice", "uv venv /data/x"),
        ("/data/voice", "uv venv /work/x"),
        ("/data/voice", "uv venv --python 3.12"),
        ("/work", "UV_PROJECT_ENVIRONMENT=/data/e uv sync"),
        ("/work", "uv venv /data/x --python 3.12"),
        ("/work", "uv venv -p 3.12 /data/x"),
        ("/work", "python3 -m venv /data/x"),
        ("/data/voice", "python -m venv v"),
        ("/work", "python3 -m venv /work/x"),
    ]
    noted = [r[2] for r in _uv_notes(tmp_path, cases)]
    assert noted == [
        True,
        True,
        True,
        True,
        False,
        True,
        False,
        True,
        True,
        True,
        True,
        True,
        True,
        False,
    ]


@linux_only
def test_bashrc_data_warning_skips_read_only_and_help_commands(tmp_path):
    cases = [
        ("/data/v", "uv pip list"),
        ("/data/v", "uv pip show x"),
        ("/data/v", "uv pip freeze"),
        ("/data/v", "uv sync --help"),
        ("/data/v", "uv venv -h"),
        ("/data/v", "python3 -m venv --help"),
        ("/data/v", "python3 script.py"),
    ]
    results = _uv_notes(tmp_path, cases)
    assert [r[2] for r in results] == [False] * 7
    # The real command still runs and its exit status comes back.
    assert results[0][:2] == (3, "ran uv pip list")


@linux_only
def test_sandbox_paths_reach_exec_shell_ssh_and_agent(monkeypatch, tmp_path):
    import json
    import subprocess

    from fal.dev import execute

    home = tmp_path / "home"
    home.mkdir()
    (home / ".bashrc").write_text('[ -z "$PS1" ] && return\n')
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv(config.ENV_NAME, "demo")
    monkeypatch.setattr(config, "WORKSPACE_ROOT", str(tmp_path))
    monkeypatch.setenv("DEVBOX_WORK", "/wrong")
    module = _user_env_module(monkeypatch, tmp_path, secrets="HF_TOKEN,DEVBOX_WORK")
    module["USER_ENV"].update(TOOL_HOME="/work/tool files", CLAUDE_CONFIG_DIR="/wrong")
    module["_prepare_user_env"]()
    module["_prepare_home"]()

    names = json.loads((tmp_path / "names.json").read_text())
    assert names == {"secrets": ["HF_TOKEN"], "env": ["FOO", "TOOL_HOME"]}
    workspace = tmp_path / "demo"
    expected = {
        "DEVBOX_WORKSPACE": str(workspace),
        "DEVBOX_WORK": "/work",
        "CLAUDE_CONFIG_DIR": str(workspace / ".home" / ".claude"),
        "TOOL_HOME": "/work/tool files",
    }
    # Runner commands start outside the app process. Inheriting the test
    # process's environment here would hide a missing export.
    env = {"HOME": str(home), "PATH": os.environ["PATH"]}
    probe = 'printf "%s\\n" ' + " ".join(f'"${name}"' for name in expected)
    monkeypatch.setattr(execute, "LINGER_SECONDS", 0)
    command, marker = execute.wrap(["sh", "-c", probe])
    output = subprocess.check_output(command, env=env, text=True)
    assert output.splitlines() == [*expected.values(), marker.decode() + "0"]

    script = f'. "$HOME/.bashrc"; {probe}; echo "$HISTFILE"; type -t uv'
    shell = subprocess.run(
        ["bash", "-c", script], env=env, capture_output=True, text=True, check=True
    )
    assert shell.stdout.splitlines() == [
        *expected.values(),
        str(workspace / ".bash_history"),
        "function",
    ]
    assert shell.stderr == ""

    agent = module["_user_env"]()
    ssh = module["_sshd_config"](tmp_path / "host_key")
    for name, value in expected.items():
        assert agent[name] == value
        assert f'"{name}={value}"' in ssh


def test_login_notice_points_at_sandboxrc_and_warns_about_cold_data():
    text = _bashrc()
    assert "~/.sandboxrc" in text
    assert "cold after a restart" in text


def _home_module(monkeypatch, tmp_path):
    module = runpy.run_path(str(BOX_APP))
    glb = module["_prepare_home"].__globals__
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(module["Path"], "home", staticmethod(lambda: home))
    for name, value in (
        ("WORKSPACE", tmp_path / "ws"),
        ("CLAUDE_CONFIG_DIR", tmp_path / "ws" / "c"),
    ):
        monkeypatch.setitem(glb, name, value)
    return module, home


@linux_only
def test_prepare_home_links_only_sandboxrc_on_a_new_box(monkeypatch, tmp_path):
    module, home = _home_module(monkeypatch, tmp_path)

    module["_prepare_home"]()

    assert (home / ".sandboxrc").readlink() == tmp_path / "ws" / ".sandboxrc"
    assert not (home / ".devboxrc").exists()
    assert not (tmp_path / "ws" / ".devboxrc").exists()


@linux_only
def test_prepare_home_links_sandboxrc_and_puts_env_first(monkeypatch, tmp_path):
    module = runpy.run_path(str(BOX_APP))
    glb = module["_prepare_home"].__globals__
    home = tmp_path / "home"
    home.mkdir()
    (home / ".bashrc").write_text('# stock\n[ -z "$PS1" ] && return\n')
    monkeypatch.setattr(module["Path"], "home", staticmethod(lambda: home))
    for name, value in (
        ("WORKSPACE", tmp_path / "ws"),
        ("CLAUDE_CONFIG_DIR", tmp_path / "ws" / "c"),
    ):
        monkeypatch.setitem(glb, name, value)

    module["_prepare_home"]()
    module["_prepare_home"]()

    text = (home / ".bashrc").read_text()
    assert text.count("# >>> devbox-env >>>") == 1
    assert text.count("# >>> devbox >>>") == 1
    # The early return of a stock .bashrc must not hide the env from ssh commands.
    assert text.index("# >>> devbox-env >>>") < text.index("return")
    assert (home / ".sandboxrc").readlink() == tmp_path / "ws" / ".sandboxrc"
    assert (home / ".sandboxrc").exists()


def _user_env_module(monkeypatch, tmp_path, secrets="HF_TOKEN,FAL_SANDBOX_ADMIN_KEY"):
    """box_app loaded with secrets and variables, writing its files under tmp_path."""
    import os

    monkeypatch.setenv(config.ENV_SECRETS, secrets)
    monkeypatch.setenv(config.ENV_USER_ENV, '{"FOO": "it\'s \\"bar\\"\\nbaz"}')
    monkeypatch.setattr(config, "USER_ENV_FILE", str(tmp_path / "env"))
    monkeypatch.setattr(config, "USER_ENV_NAMES_FILE", str(tmp_path / "names.json"))
    # What the runtime gives the app: every listed secret, and the admin key.
    monkeypatch.setattr(
        os,
        "environ",
        {**os.environ, "HF_TOKEN": "hf-value", config.ADMIN_KEY_SECRET: "admin-value"},
    )
    return runpy.run_path(str(BOX_APP))


def test_box_app_lists_the_secrets_you_chose_after_the_admin_key(monkeypatch, tmp_path):
    module = _user_env_module(monkeypatch, tmp_path)

    # The admin key is listed once, whatever --secret said.
    assert module["Sandbox"].secrets == [config.ADMIN_KEY_SECRET, "HF_TOKEN"]
    assert module["USER_ENV"] == {"FOO": 'it\'s "bar"\nbaz'}


def test_box_app_without_user_env_keeps_only_the_admin_key(monkeypatch):
    monkeypatch.delenv(config.ENV_SECRETS, raising=False)
    monkeypatch.delenv(config.ENV_USER_ENV, raising=False)

    secrets = runpy.run_path(str(BOX_APP))["Sandbox"].secrets
    assert secrets == [config.ADMIN_KEY_SECRET]


@linux_only
def test_user_processes_get_your_secrets_but_never_the_admin_key(monkeypatch, tmp_path):
    module = _user_env_module(monkeypatch, tmp_path)

    module["_prepare_user_env"]()
    env = module["_user_env"]()

    assert env["HF_TOKEN"] == "hf-value"
    assert env["FOO"] == 'it\'s "bar"\nbaz'
    assert config.ADMIN_KEY_SECRET not in env
    # The file that shells, exec and ssh read has no admin key either, even
    # though the runtime gave it to this process.
    text = (tmp_path / "env").read_text()
    assert "admin-value" not in text and config.ADMIN_KEY_SECRET not in text
    assert "hf-value" in text
    assert (tmp_path / "env").stat().st_mode & 0o777 == 0o600


@linux_only
def test_setup_requires_env_before_restoring_work(monkeypatch, tmp_path):
    from unittest.mock import MagicMock

    module = _user_env_module(monkeypatch, tmp_path)
    g = module["_prepare_user_env"].__globals__
    g["WORKSPACE"] = tmp_path / "workspace"
    g["WORK_PENDING"] = tmp_path / "pending"
    g["WARNING_FILE"] = tmp_path / "warning"
    g["_install_save_script"] = MagicMock()
    g["threading"] = MagicMock()
    g["_prepare_home"] = MagicMock(side_effect=AssertionError("setup continued"))
    (tmp_path / "env").mkdir()

    with pytest.raises(IsADirectoryError):
        module["Sandbox"].setup(MagicMock())
    g["threading"].Thread.assert_not_called()


@linux_only
def test_status_write_failure_keeps_the_runtime_environment(monkeypatch, tmp_path):
    module = _user_env_module(monkeypatch, tmp_path)
    module["_prepare_user_env"].__globals__["WARNING_FILE"] = tmp_path / "warning"
    (tmp_path / "names.json").mkdir()

    module["_prepare_user_env"]()

    assert "CLAUDE_CONFIG_DIR=" in (tmp_path / "env").read_text()
    assert "environment names for status" in (tmp_path / "warning").read_text()


@linux_only
def test_the_names_file_has_names_and_no_values(monkeypatch, tmp_path):
    import json

    module = _user_env_module(monkeypatch, tmp_path)

    module["_prepare_user_env"]()

    text = (tmp_path / "names.json").read_text()
    assert json.loads(text) == {"secrets": ["HF_TOKEN"], "env": ["FOO"]}
    assert "hf-value" not in text and "baz" not in text
    assert (tmp_path / "names.json").stat().st_mode & 0o777 == 0o600


@linux_only
def test_a_secret_missing_from_the_environment_is_not_reported(monkeypatch, tmp_path):
    import json

    module = _user_env_module(monkeypatch, tmp_path, secrets="HF_TOKEN,NOPE")

    module["_prepare_user_env"]()

    assert json.loads((tmp_path / "names.json").read_text())["secrets"] == ["HF_TOKEN"]


@linux_only
def test_sshd_config_never_carries_the_admin_key_with_user_env(monkeypatch, tmp_path):
    module = _user_env_module(monkeypatch, tmp_path)
    module["_prepare_user_env"]()

    text = module["_sshd_config"](tmp_path / "host_key")

    assert '"HF_TOKEN=hf-value"' in text
    assert "admin-value" not in text
    assert f'"{config.ADMIN_KEY_SECRET}=' not in text


def _filled_env_block(monkeypatch, tmp_path):
    module = _user_env_module(monkeypatch, tmp_path)
    module["_prepare_user_env"]()
    text = module["_fill"](
        (REMOTE / "scripts" / "bashrc_env.sh").read_text(),
        WORKSPACE="/data/devboxes/demo",
        USER_ENV_FILE=config.USER_ENV_FILE,
        ADMIN_KEY=config.ADMIN_KEY_SECRET,
    )
    block = tmp_path / "bashrc"
    block.write_text(text)
    return block


@linux_only
def test_new_shells_have_your_environment_and_not_the_admin_key(monkeypatch, tmp_path):
    import os
    import subprocess

    block = _filled_env_block(monkeypatch, tmp_path)
    # A runner shell may carry the admin key from the app's environment.
    env = {"PATH": os.environ["PATH"], config.ADMIN_KEY_SECRET: "admin-value"}

    done = subprocess.run(
        [
            "bash",
            "-c",
            f". {block}; "
            f'printf "%s|%s|%s" "$HF_TOKEN" "$FOO" "${config.ADMIN_KEY_SECRET}"',
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )

    assert done.stdout == 'hf-value|it\'s "bar"\nbaz|'
    assert done.stderr == ""


@linux_only
def test_exec_runs_with_your_environment_and_without_the_admin_key(
    monkeypatch, tmp_path
):
    import os
    import subprocess

    from fal.dev import execute

    _filled_env_block(monkeypatch, tmp_path)
    monkeypatch.setattr(execute, "LINGER_SECONDS", 0)
    command, marker = execute.wrap(
        [
            "bash",
            "-c",
            f'echo "$FOO"; test -n "$HF_TOKEN" && echo has-secret; '
            f'test -z "${config.ADMIN_KEY_SECRET}" && echo admin-hidden',
        ]
    )
    env = {"PATH": os.environ["PATH"], config.ADMIN_KEY_SECRET: "admin-value"}

    done = subprocess.run(command, env=env, capture_output=True, text=True, check=True)

    assert done.stdout.split(marker.decode())[0] == (
        'it\'s "bar"\nbaz\nhas-secret\nadmin-hidden\n'
    )


def _lease_module(monkeypatch, tmp_path):
    """box_app with its lease, snapshot and /work under tmp_path, and no real sleeps."""
    from pathlib import Path

    module = runpy.run_path(str(BOX_APP))
    g = module["_claim_lease"].__globals__
    g["LEASE"] = tmp_path / "work.lease"
    g["SNAPSHOT"] = tmp_path / "work.tar.zst"
    g["LOCAL_WORK"] = tmp_path / "local" / "work"
    g["SAVES_BLOCKED"] = tmp_path / "saves-blocked"
    g["WARNING_FILE"] = tmp_path / "warning"
    g["_lease_owner"] = lambda: "new-runner"
    monkeypatch.setattr(config, "LEASE_CONFIRM_SECONDS", 0, raising=False)
    monkeypatch.setattr(config, "RESTORE_RETRY_SECONDS", 0, raising=False)
    monkeypatch.setattr(config, "SAVE_COMMAND", str(tmp_path / "devbox-save"))
    Path(g["LOCAL_WORK"]).parent.mkdir(parents=True)
    return module, g


def test_a_new_runner_waits_for_a_heartbeating_one_however_long(monkeypatch, tmp_path):
    """A replace-before-stop keeps the old runner alive; taking over early lost work."""
    import time

    module, g = _lease_module(monkeypatch, tmp_path)
    lease = g["LEASE"]
    clock = [time.time()]
    monkeypatch.setattr(time, "time", lambda: clock[0])
    lease.write_text(f"old-runner active {time.time():.0f}\n")
    sleeps = []
    released = []

    def fake_sleep(seconds):
        clock[0] += seconds
        if released:
            return
        sleeps.append(seconds)
        # The old runner keeps heartbeating well past the old 360 s limit...
        assert lease.read_text().startswith("old-runner"), "took over a live runner"
        if sum(sleeps) < 1000:
            lease.write_text(f"old-runner active {time.time():.0f}\n")
        else:  # ...then stops and releases.
            lease.write_text(f"old-runner released {time.time():.0f}\n")
            released.append(True)

    monkeypatch.setattr(time, "sleep", fake_sleep)
    module["_claim_lease"]()

    assert lease.read_text().startswith("new-runner active")
    assert sum(sleeps) >= 1000


def test_an_unreadable_lease_is_not_free(monkeypatch, tmp_path):
    import time

    module, g = _lease_module(monkeypatch, tmp_path)
    monkeypatch.setattr(time, "sleep", lambda _: None)
    g["LEASE"].write_text("half-written")
    assert module["_lease_is_free"]() is False

    g["LEASE"].unlink()
    assert module["_lease_is_free"]() is True


def test_an_unreadable_snapshot_is_kept_and_saves_are_blocked(monkeypatch, tmp_path):
    import shutil

    if not shutil.which("zstd"):
        pytest.skip("zstd is not installed")
    module, g = _lease_module(monkeypatch, tmp_path)
    g["SNAPSHOT"].write_bytes(b"not a snapshot")

    module["_restore_work"]()

    assert g["SNAPSHOT"].read_bytes() == b"not a snapshot"
    assert not list(tmp_path.glob("work.tar.zst.*"))
    assert g["SAVES_BLOCKED"].exists()
    assert g["LOCAL_WORK"].is_dir()


@linux_only
def test_restore_keeps_files_written_to_work_before_it_finished(monkeypatch, tmp_path):
    import shutil
    import subprocess

    if not shutil.which("zstd"):
        pytest.skip("zstd is not installed")
    module, g = _lease_module(monkeypatch, tmp_path)
    src = tmp_path / "src"
    (src / "work").mkdir(parents=True)
    (src / "work" / "MARKER").write_text("saved")
    subprocess.run(
        f"tar -C {src} -cf - work | zstd -q -o {g['SNAPSHOT']}",
        shell=True,
        check=True,
    )
    work = g["LOCAL_WORK"]
    work.mkdir()
    (work / "early.txt").write_text("written while waiting")

    module["_restore_work"]()

    assert (work / "MARKER").read_text() == "saved"
    (aside,) = work.parent.glob("work.before-restore-*")
    assert (aside / "early.txt").read_text() == "written while waiting"
    assert not g["SAVES_BLOCKED"].exists()


def _save_script(tmp_path):
    """devbox-save filled in under tmp_path, with stand-ins for flock and hostname."""
    import os
    import shutil
    import subprocess

    if not shutil.which("zstd"):
        pytest.skip("zstd not installed")
    module = runpy.run_path(str(BOX_APP))
    work = tmp_path / "work"
    work.mkdir()
    (work / "notes").write_text("new")
    (tmp_path / "w.lease").write_text("me active 1\n")
    tools = tmp_path / "bin"
    tools.mkdir()
    for name, body in (
        ("flock", "exit 0"),
        ("hostname", "echo me"),
        ("sleep", "exit 0"),
    ):
        (tools / name).write_text(f"#!/bin/sh\n{body}\n")
        (tools / name).chmod(0o755)
    script = tmp_path / "devbox-save"
    script.write_text(
        module["_fill"](
            (REMOTE / "scripts" / "sandbox-save.sh").read_text(),
            WORK=work,
            WORK_PARENT=tmp_path,
            WORK_NAME="work",
            SNAPSHOT=tmp_path / "w.tar.zst",
            LEASE=tmp_path / "w.lease",
            STAMP=tmp_path / "stamp",
            INTERVAL=15,
            WORK_PENDING=tmp_path / "pending",
            PENDING_EXIT=config.SAVE_PENDING_EXIT,
            SAVES_BLOCKED=tmp_path / "blocked",
        )
    )
    env = {**os.environ, "PATH": f"{tools}:{os.environ['PATH']}"}
    return lambda *args: subprocess.run(
        ["bash", str(script), *args],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


@linux_only
def test_a_save_before_the_restore_says_so_and_writes_nothing(tmp_path):
    save = _save_script(tmp_path)
    (tmp_path / "pending").touch()

    result = save()

    assert result.returncode == config.SAVE_PENDING_EXIT, result.stderr
    assert not (tmp_path / "w.tar.zst").exists()


@linux_only
def test_saves_after_a_failed_restore_go_beside_the_snapshot_until_overwrite(
    tmp_path,
):
    save = _save_script(tmp_path)
    snapshot = tmp_path / "w.tar.zst"
    snapshot.write_bytes(b"unreadable but precious")
    (tmp_path / "blocked").touch()

    result = save()

    assert result.returncode == 0, result.stderr
    assert snapshot.read_bytes() == b"unreadable but precious"
    assert (tmp_path / "w.tar.zst.unrestored-me").exists()
    assert (tmp_path / "blocked").exists()

    result = save("--overwrite")

    assert result.returncode == 0, result.stderr
    assert snapshot.read_bytes() != b"unreadable but precious"
    assert not (tmp_path / "blocked").exists()


@linux_only
@pytest.mark.parametrize("lease", ["new-runner active 1\n", None])
def test_a_save_without_a_positive_lease_match_is_kept_aside(tmp_path, lease):
    save = _save_script(tmp_path)
    snapshot = tmp_path / "w.tar.zst"
    snapshot.write_bytes(b"canonical")
    if lease is None:
        (tmp_path / "w.lease").unlink()
    else:
        (tmp_path / "w.lease").write_text(lease)

    result = save()

    assert result.returncode == 1, result.stderr
    assert snapshot.read_bytes() == b"canonical"
    if lease is None:
        # One fixed name, so an unreadable lease does not pile up copies.
        assert (tmp_path / "w.tar.zst.unverified-me").exists()
        assert save().returncode == 1
        assert list(tmp_path.glob("w.tar.zst.unverified-*")) == [
            tmp_path / "w.tar.zst.unverified-me"
        ]
    else:
        assert (tmp_path / "w.tar.zst.orphan-me").exists()


@linux_only
def test_a_final_save_fails_when_files_keep_changing(tmp_path):
    save = _save_script(tmp_path)
    tar = tmp_path / "bin" / "tar"
    tar.write_text("#!/bin/sh\necho x\nexit 1\n")
    tar.chmod(0o755)
    snapshot = tmp_path / "w.tar.zst"
    snapshot.write_bytes(b"canonical")

    assert save("--final").returncode == 1
    assert snapshot.read_bytes() == b"canonical"
    # A periodic save accepts it; the next one picks the changes up.
    assert save().returncode == 0
    assert snapshot.read_bytes() != b"canonical"


@pytest.mark.parametrize("final", [True, False])
def test_pending_save_cannot_authorize_idle_shutdown(monkeypatch, final):
    import subprocess

    module = runpy.run_path(str(BOX_APP))
    pending = subprocess.CompletedProcess([], config.SAVE_PENDING_EXIT, "pending", "")
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pending)
    assert not module["_save_work"](final=final)


def test_teardown_saves_only_a_restored_work_and_always_releases(tmp_path):
    from unittest.mock import MagicMock

    module = runpy.run_path(str(BOX_APP))
    g = module["_bring_up_work"].__globals__
    g["_save_work"] = MagicMock()
    g["_release_lease"] = MagicMock()

    module["Sandbox"].teardown(MagicMock())

    g["_save_work"].assert_not_called()
    g["_release_lease"].assert_called_once()

    g["WORK_READY"].set()
    module["Sandbox"].teardown(MagicMock())

    g["_save_work"].assert_called_once()


def test_a_restore_that_crashes_still_brings_up_work_with_saves_beside_it(
    monkeypatch, tmp_path
):
    module, g = _lease_module(monkeypatch, tmp_path)
    g["WORK_PENDING"] = tmp_path / "pending"
    g["WORK_PENDING"].touch()
    g["SAVE_STAMP"] = tmp_path / "stamp"
    g["_claim_lease"] = lambda: None
    g["_lease_heartbeat"] = lambda: None
    g["_save_loop"] = lambda: None

    def crash():
        raise OSError("volume hiccup")

    g["_restore_work"] = crash

    module["_bring_up_work"]()

    assert g["WORK_READY"].is_set()
    assert not g["WORK_PENDING"].exists()
    assert g["SAVES_BLOCKED"].exists()
    assert g["LOCAL_WORK"].is_dir()


@linux_only
def test_the_heartbeat_keeps_going_through_an_unreadable_lease(monkeypatch, tmp_path):
    import time

    module, g = _lease_module(monkeypatch, tmp_path)
    g["LEASE_LOCK"] = tmp_path / "lease.lock"
    lease = g["LEASE"]
    lease.write_text("garbage\n")
    beats = []

    def fake_sleep(seconds):
        beats.append(seconds)
        if len(beats) == 2:
            lease.write_text(f"new-runner active {time.time():.0f}\n")
        if len(beats) == 4:
            lease.write_text(f"new-runner released {time.time():.0f}\n")

    monkeypatch.setattr(time, "sleep", fake_sleep)

    module["_lease_heartbeat"]()

    assert len(beats) == 4
    assert not g["WARNING_FILE"].exists()


@linux_only
def test_the_heartbeat_claims_a_deleted_lease_again(monkeypatch, tmp_path):
    import time

    module, g = _lease_module(monkeypatch, tmp_path)
    g["LEASE_LOCK"] = tmp_path / "lease.lock"
    lease = g["LEASE"]
    lease.unlink(missing_ok=True)
    owners = []

    def fake_sleep(seconds):
        if lease.exists():
            owners.append(lease.read_text().split()[:2])
            lease.write_text(f"other released {time.time():.0f}\n")

    monkeypatch.setattr(time, "sleep", fake_sleep)

    module["_lease_heartbeat"]()

    assert owners == [[g["_lease_owner"](), "active"]]


def _admin_module(monkeypatch, nickname):
    import os

    import fal.auth
    from fal.api import client as fal_client

    scaled = []

    class FakeClient:
        def __init__(self, api_key=None):
            self.apps = self

        def list(self):
            return [type("App", (), {"alias": "sandbox-demo"})()]

        def scale(self, app, min_concurrency):
            scaled.append(app)

    monkeypatch.setattr(fal_client, "SyncServerlessClient", FakeClient)
    monkeypatch.setattr(fal.auth, "current_user_info", lambda headers: nickname)
    monkeypatch.setattr(
        os, "environ", {**os.environ, config.ADMIN_KEY_SECRET: "id:secret"}
    )
    monkeypatch.setenv(config.ENV_NAME, "demo")
    monkeypatch.setenv(config.ENV_ACCOUNT, "my-team")
    return runpy.run_path(str(BOX_APP)), scaled


def test_a_watchdog_key_from_another_account_never_scales_the_box(
    monkeypatch, tmp_path
):
    module, scaled = _admin_module(monkeypatch, {"nickname": "other-team"})
    monkeypatch.setattr(config, "WARNING_FILE", str(tmp_path / "warnings"))
    module = runpy.run_path(str(BOX_APP))

    module["_check_admin_key"]()

    assert "another account" in module["_scale_self"](0)
    assert scaled == []


def test_a_watchdog_key_from_the_boxs_account_still_scales_it(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "WARNING_FILE", str(tmp_path / "warnings"))
    module, scaled = _admin_module(monkeypatch, {"nickname": "my-team"})

    module["_check_admin_key"]()

    assert module["_scale_self"](0) is None
    assert scaled == ["sandbox-demo"]


def test_a_watchdog_key_whose_team_cannot_be_read_never_scales(monkeypatch, tmp_path):
    warnings = tmp_path / "warnings"
    monkeypatch.setattr(config, "WARNING_FILE", str(warnings))
    module, scaled = _admin_module(monkeypatch, {})

    module["_check_admin_key"]()

    assert "could not verify" in module["_scale_self"](0)
    assert scaled == []
    assert "could not verify" in warnings.read_text()


def test_a_watchdog_key_team_matches_without_regard_to_case(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "WARNING_FILE", str(tmp_path / "warnings"))
    module, scaled = _admin_module(monkeypatch, {"nickname": "My-Team"})

    module["_check_admin_key"]()

    assert module["_scale_self"](0) is None
    assert scaled == ["sandbox-demo"]


def test_a_watchdog_key_unreadable_at_boot_is_rechecked_before_scaling(
    monkeypatch, tmp_path
):
    import fal.auth

    monkeypatch.setattr(config, "WARNING_FILE", str(tmp_path / "warnings"))
    module, scaled = _admin_module(monkeypatch, {})
    module["_check_admin_key"]()

    monkeypatch.setattr(
        fal.auth, "current_user_info", lambda headers: {"nickname": "other-team"}
    )
    assert "another account" in module["_scale_self"](0)
    assert scaled == []

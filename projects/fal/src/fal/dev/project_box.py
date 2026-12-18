"""Project-backed boxes share the normal deploy pipeline and box lifecycle."""

from __future__ import annotations

import contextlib
import os
import sys
from dataclasses import replace
from pathlib import Path

from fal.api.api import FAL_SERVERLESS_DEFAULT_MACHINE_TYPE
from fal.api.deploy import execute_prepared_deployment
from fal.dev import config, state
from fal.dev.box import newest_live
from fal.dev.errors import DevError
from fal.dev.guard import check_limits, check_owner
from fal.dev.project import Project, resolve_project
from fal.volumes import Volume


def saved_project(box) -> dict:
    name = getattr(box, "name", None)
    if not isinstance(name, str):
        return {}
    record = state.load_box(
        getattr(box, "app", None) or config.app_name(name), getattr(box, "host", None)
    )
    data = record.get("project")
    if isinstance(data, dict) and data.get("team") == box.account.team:
        return data
    return {}


def selection(args) -> Project | None:
    if getattr(args, "dockerfile", None) or getattr(args, "classic", False):
        if (
            getattr(args, "serve", None) is not None
            or getattr(args, "app", None)
            or getattr(args, "sandbox", None)
        ):
            raise DevError("choose a project app or a classic sandbox, not both")
        return None
    host = getattr(args, "host", None)
    name = getattr(args, "name", None) or state.load(Path.cwd(), host).get("name")
    previous: dict = {}
    if name:
        previous = state.load_box(config.app_name(name), host).get("project") or {}
    last_app = None
    if previous.get("directory") == str(Path.cwd()):
        last_app = previous.get("app")
    app = getattr(args, "app", None)
    project = resolve_project(
        Path.cwd(),
        # `.` reads like `fal deploy .`: this folder's app, as if none was passed.
        app=None if app == "." else app,
        dockerfile=getattr(args, "sandbox", None),
        serve=getattr(args, "serve", None),
        previous_app=last_app,
    )
    if project is None:
        if getattr(args, "serve", None) is not None:
            raise DevError(
                "Selecting a mode needs a fal app. Pass it: fal sandbox up APP."
            )
        return None
    unsupported = [
        option
        for option, enabled in (
            (
                "idle_timeout (workspace mode)",
                project.idle_timeout is not None and not project.serve,
            ),
            ("--dash", getattr(args, "dash", False)),
            ("--claude", getattr(args, "claude", False)),
            ("--starship", getattr(args, "starship", False)),
            ("--team-data", getattr(args, "team_data", False)),
            ("--set-env", getattr(args, "set_env", None)),
            ("--unset-env", getattr(args, "unset_env", None)),
            ("--idle-minutes", getattr(args, "idle_minutes", None) is not None),
        )
        if enabled
    ]
    if unsupported:
        if project.idle_timeout is not None and not project.serve:
            raise DevError(
                "idle_timeout is available only for served project apps: it uses "
                "the platform's request-idle timer. Workspace activity cannot be "
                "observed safely; use fal sandbox down when finished."
            )
        raise DevError(
            f"Project sandboxes do not support {', '.join(unsupported)} yet. "
            "Remove those options or use --classic for the default sandbox image."
        )
    return project


def describe(project: Project) -> dict:
    return {
        "mode": "serve" if project.serve else "workspace",
        "source": project.app or str(project.dockerfile),
        "persistent": project.persistent,
        "ssh": project.ssh,
        "idle_shutdown": project.idle_timeout is not None,
        "idle_minutes": project.idle_timeout,
    }


def preview(project: Project | None, args, name: str) -> dict:
    machine = config.DEFAULT_GPU
    if project:
        inherited = "from app"
        if project.dockerfile:
            inherited = FAL_SERVERLESS_DEFAULT_MACHINE_TYPE
        machine = project.machine_type or inherited
    return {
        "app": config.app_name(name),
        "auth": "private",
        "machine_type": args.machine_type or machine,
        **(describe(project) if project else {"mode": "classic"}),
    }


def check_selection(box, project: Project | None, args) -> dict:
    saved = saved_project(box)
    if (
        project
        and getattr(args, "serve", None) is None
        and saved.get("serve_override") is not None
    ):
        project = replace(project, serve=saved["serve_override"])
    if project is not None and saved.get("fingerprint") != project.fingerprint():
        raise DevError(
            f"{box.name} already exists with different or unknown settings. "
            "Use a new --name or run fal sandbox deploy with the desired source and "
            "mode."
        )
    return saved


@contextlib.contextmanager
def _project_root(root):
    # The deployment loader and Docker build context both resolve relative to cwd.
    previous = Path.cwd()
    try:
        os.chdir(root)
        yield
    finally:
        os.chdir(previous)


def deploy_project(box, project: Project, args) -> None:
    from fal.dev.box import merge_user_env
    from fal.dev.deployment import prepare_box

    box.check_no_older_volume()
    check_owner(box, take_over=args.take_over)
    existing = box.app_info()
    if existing and not saved_project(box):
        raise DevError(
            f"{box.name} is not a known project sandbox on this account. "
            "Choose a new --name to keep the existing sandbox intact."
        )
    directory = str(Path.cwd())
    with _project_root(project.root):
        try:
            prepared = prepare_box(
                box.client,
                app=project.app,
                dockerfile=project.dockerfile,
                name=box.app,
                serve=project.serve,
                owner=box.owner_identity(),
                machine_type=args.machine_type or project.machine_type,
                num_gpus=getattr(args, "num_gpus", None),
                idle_timeout=project.idle_timeout,
            )
        except (ValueError, OSError, ImportError) as exc:
            source = project.app or project.dockerfile
            raise DevError(f"Could not prepare {source}: {exc}") from exc
        loaded = prepared.loaded
        if loaded.app_name != box.app or loaded.app_auth != "private":
            raise DevError("refusing to deploy outside the private sandbox")
        host = loaded.function.options.host
        remembered = state.load_box(box.app, box.host) if existing else {}
        secrets, _ = merge_user_env(
            remembered, args.secret, unset_secrets=getattr(args, "unset_secret", None)
        )
        if secrets:
            box.check_secrets_exist(secrets)
            host["secrets"] = secrets
        machines = host.get("machine_type") or FAL_SERVERLESS_DEFAULT_MACHINE_TYPE
        if isinstance(machines, str):
            machines = [machines]
        for machine in machines:
            check_limits(machine, host.get("num_gpus") or 1)
        box._say(f"{box.app} · {box.account} · {', '.join(machines)} · private")
        if project.serve:
            box._say(
                "The sandbox uses isolated storage and only explicitly selected "
                "secrets. Check required mounts and --secret before serving."
            )
        # With no volume mapping the platform can mount account-wide /data.
        volumes = {config.VOLUME_MOUNT: Volume(box.ensure_volume())}
        if project.persistent:
            volumes[config.LOCAL_WORK] = Volume(box.ensure_volume(workspace=True))
        host["volumes"] = volumes
        running = bool(existing and newest_live(box.runners()))
        if existing and not box.stop():
            raise DevError("Runner still stopping. Retry fal sandbox deploy.")
        box._begin("build")
        try:
            with contextlib.redirect_stdout(sys.stderr):
                execute_prepared_deployment(prepared, **box._deploy_handlers())
        except BaseException:
            if running:
                box._say(
                    "Old sandbox stopped. Check fal sandbox status before restarting."
                )
            raise
        state.update_box(
            box.app,
            box.host,
            project={
                "team": box.account.team,
                "directory": directory,
                "app": project.app,
                "environment": loaded.function.options.environment.get("kind"),
                "fingerprint": project.fingerprint(),
                "serve_override": getattr(args, "serve", None),
                **describe(project),
            },
            env=None,
            secrets=secrets,
            dockerfile=None,
        )
        if running:
            if project.idle_timeout is None:
                box.scale(1)
            else:
                from fal.dev.cli.parser import UP_TIMEOUT

                # Scaling down immediately can cancel the replacement before
                # it starts. Wait until the new service is ready first.
                box.start(UP_TIMEOUT)
                restore_idle(box)
        elif not box.stop():
            raise DevError(
                "Check runner still active. Run fal sandbox down to stop it."
            )


def restore_idle(box) -> None:
    try:
        box.scale(0)
    except Exception as exc:
        raise DevError(
            "Could not restore request-idle shutdown. The sandbox may still be "
            "billing. "
            f"Run fal sandbox down --name {box.name}."
        ) from exc


def runtime_command(project: dict, command: list[str] | None) -> list[str] | None:
    """Runner exec starts outside the SDK's mounted Python environment."""
    if project.get("environment") != "virtualenv":
        return command
    script = """
venv=
for candidate in /root/.cache/isolate/virtualenv/*/bin/python; do
    [ -x "$candidate" ] || continue
    if [ -n "$venv" ]; then
        echo 'Multiple app environments found. Cannot select Python.' >&2
        exit 1
    fi
    venv=${candidate%/bin/python}
done
if [ -z "$venv" ]; then
    echo 'The app Python environment is unavailable.' >&2
    exit 1
fi
export VIRTUAL_ENV="$venv" PATH="$venv/bin:$PATH"
if [ "$#" -gt 0 ]; then exec "$@"; fi
if [ -x /bin/bash ]; then exec /bin/bash --norc -i; fi
exec /bin/sh -i
"""
    return ["sh", "-c", script, "sh", *(command or [])]


def prepare_ssh(box, runner_id: str, project: dict) -> None:
    """Install the existing sshd configuration on demand, without an image rebuild."""
    remote = Path(__file__).parent / "remote"
    source = (remote / "ssh_setup.py").read_text()
    template = (remote / "scripts" / "sshd_config").read_text()
    source += """
import sys
if os.geteuid() != 0 or not Path("/usr/sbin/sshd").is_file():
    sys.exit("Project SSH requires root, openssh-server and ssh-keygen.")
key = Path("/data/.devbox/host_ed25519")
prepare(key, Path(sys.argv[1]), config_text(sys.argv[2], key, sys.argv[3].split(",")))
"""
    command = [
        "python3",
        "-c",
        source,
        config.SSHD_CONFIG,
        template,
        ",".join(config.ADMIN_KEY_SECRETS),
    ]
    code, output = box.run(runner_id, runtime_command(project, command))
    if code:
        detail = " ".join(output.split())
        detail = "".join(char if char.isprintable() else "?" for char in detail)[:300]
        reason = f" ({detail})" if detail else ""
        raise DevError(
            "SSH setup failed"
            f"{reason}. The image needs root, python3, ssh-keygen and /usr/sbin/sshd. "
            "Try fal sandbox shell."
        )

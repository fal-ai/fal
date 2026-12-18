"""Resolve the local source and settings for a project-backed sandbox."""

from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import tomli

from fal.cli._utils import is_app_name
from fal.cli.parser import RefAction
from fal.dev.errors import DevError

CONFIG_NAME = "fal.sandbox.toml"
# The name before the rename: still read, with a hint, when no fal.sandbox.toml
# is beside it. Its [devbox] table is accepted in either file.
LEGACY_CONFIG_NAME = "fal.devbox.toml"
TABLE = "sandbox"
LEGACY_TABLE = "devbox"


@dataclass(frozen=True)
class Project:
    root: Path
    app: str | None
    dockerfile: Path | None
    serve: bool
    machine_type: str | None
    idle_timeout: int | None
    persistent: bool
    ssh: bool

    def fingerprint(self) -> str:
        """Return a stable identifier for the resolved, non-secret plan."""
        data = {
            "root": str(self.root),
            "app": self.app,
            "dockerfile": str(self.dockerfile) if self.dockerfile else None,
            "serve": self.serve,
            "machine_type": self.machine_type,
            "idle_timeout": self.idle_timeout,
            "persistent": self.persistent,
            "ssh": self.ssh,
            # Hot reload is gone, but fingerprints saved by earlier CLIs include
            # this key (False by default); keep it so those boxes still match.
            "hot_reload": False,
        }
        encoded = json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(encoded).hexdigest()


def resolve_project(
    directory: Path,
    *,
    app: str | None = None,
    dockerfile: str | None = None,
    serve: bool | None = None,
    previous_app: str | None = None,
) -> Project | None:
    """Resolve a sandbox source without loading or executing the selected app."""
    directory = directory.expanduser().resolve()
    config_path = _find_config(directory)
    config_directory = config_path.parent if config_path else directory
    project_root = _find_project_root(config_directory)
    config = _read_config(config_path) if config_path else None

    if app is not None and dockerfile is not None:
        raise DevError("pass only one project source: app or dockerfile")
    if app is not None and not _is_nonempty_string(app):
        raise DevError("app must be a non-empty string")
    if dockerfile is not None and not _is_nonempty_string(dockerfile):
        raise DevError("dockerfile must be a non-empty string")
    if serve is not None and not isinstance(serve, bool):
        raise DevError("serve must be true or false")

    devbox = config[TABLE] if config else {}
    features = config["features"] if config else {}
    config_app = devbox.get("app")
    config_dockerfile = devbox.get("dockerfile")
    if config_app is not None and config_dockerfile is not None:
        raise DevError("Choose exactly one source: app or dockerfile")

    source_directory = directory if app or dockerfile else config_directory
    if app is not None:
        selected_app, selected_dockerfile = app, None
    elif dockerfile is not None:
        selected_app = None
        selected_dockerfile = _resolve_dockerfile(source_directory, dockerfile)
    elif config_app is not None:
        selected_app, selected_dockerfile = config_app, None
    elif config_dockerfile is not None:
        selected_app = None
        selected_dockerfile = _resolve_dockerfile(source_directory, config_dockerfile)
    else:
        if config is not None:
            name = config_path.name if config_path else CONFIG_NAME
            raise DevError(f"{name} must declare a source: app or dockerfile")
        selected_app = _discover_app(project_root, previous_app)
        selected_dockerfile = None

    if selected_app is None and selected_dockerfile is None:
        return None

    # An explicit sandbox replaces the app and its service startup mode.
    default_serve = False if dockerfile is not None else devbox.get("serve", False)
    resolved_serve = serve if serve is not None else default_serve
    if selected_dockerfile is not None and resolved_serve:
        raise DevError("dockerfile source cannot enable serve")

    # Only a named app takes its build context from pyproject.toml.
    root = source_directory
    if selected_app and is_app_name(RefAction.split_ref(selected_app)):
        root = project_root

    return Project(
        root=root,
        app=selected_app,
        dockerfile=selected_dockerfile,
        serve=resolved_serve,
        machine_type=_machine_type(devbox.get("machine_type")),
        idle_timeout=devbox.get("idle_timeout"),
        persistent=devbox.get("persistent", False),
        ssh=features.get("ssh", False),
    )


def _find_config(directory: Path) -> Path | None:
    for candidate in _ancestors_to_boundary(directory):
        path = candidate / CONFIG_NAME
        legacy = candidate / LEGACY_CONFIG_NAME
        if path.is_file():
            if legacy.is_file():
                _warn(f"{legacy} is ignored: {CONFIG_NAME} beside it is used")
            return path
        if legacy.is_file():
            _warn(f"{legacy}: rename it to {CONFIG_NAME}")
            return legacy
    return None


def _warn(message: str) -> None:
    print(f"warning: {message}", file=sys.stderr)


def _find_project_root(directory: Path) -> Path:
    for candidate in _ancestors_to_boundary(directory):
        if (candidate / "pyproject.toml").is_file():
            return candidate
        if (candidate / ".git").exists():
            return candidate
    return directory


def _ancestors_to_boundary(directory: Path):
    for candidate in (directory, *directory.parents):
        yield candidate
        if (candidate / ".git").exists():
            return


def _read_config(path: Path) -> dict[str, dict[str, Any]]:
    try:
        with path.open("rb") as file:
            data = tomli.load(file)
    except (OSError, tomli.TOMLDecodeError) as exc:
        raise DevError(f"could not read {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise DevError(f"{path} must contain TOML tables")
    unknown = set(data) - {TABLE, LEGACY_TABLE, "features"}
    if unknown:
        raise DevError(f"unknown table in {path.name}: {sorted(unknown)[0]}")
    if TABLE in data and LEGACY_TABLE in data:
        raise DevError(
            f"{path.name} has both [{TABLE}] and [{LEGACY_TABLE}]; keep [{TABLE}]"
        )
    table = LEGACY_TABLE if LEGACY_TABLE in data else TABLE
    devbox = _table(data, table, path)
    features = _table(data, "features", path)
    _validate_keys(
        devbox,
        {"app", "dockerfile", "serve", "machine_type", "idle_timeout", "persistent"},
        table,
    )
    _validate_keys(features, {"ssh", "hot_reload"}, "features")
    _validate_string(devbox, "app")
    _validate_string(devbox, "dockerfile")
    _validate_bool(devbox, "serve", table)
    _validate_string(devbox, "machine_type")
    _validate_int(devbox, "idle_timeout", minimum=1)
    _validate_bool(devbox, "persistent", table)
    _validate_bool(features, "ssh", "features")
    if "hot_reload" in features:
        # Files written for the old hot reload feature keep loading.
        _warn(f"{path.name}: features.hot_reload is no longer supported, ignored")
        features = {k: v for k, v in features.items() if k != "hot_reload"}
    return {TABLE: devbox, "features": features}


def _table(data: dict[str, Any], name: str, path: Path) -> dict[str, Any]:
    value = data.get(name, {})
    if not isinstance(value, dict):
        raise DevError(f"{path.name} {name} must be a table")
    return value


def _validate_keys(table: dict[str, Any], allowed: set[str], table_name: str) -> None:
    unknown = set(table) - allowed
    if unknown:
        raise DevError(f"unknown key in {table_name}: {sorted(unknown)[0]}")


def _is_nonempty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _validate_string(table: dict[str, Any], name: str) -> None:
    if name in table and not _is_nonempty_string(table[name]):
        raise DevError(f"{name} must be a non-empty string")


def _validate_bool(table: dict[str, Any], name: str, table_name: str) -> None:
    if name in table and not isinstance(table[name], bool):
        raise DevError(f"{table_name}.{name} must be true or false")


def _validate_int(table: dict[str, Any], name: str, *, minimum: int) -> None:
    value = table.get(name)
    if value is not None and (
        isinstance(value, bool) or not isinstance(value, int) or value < minimum
    ):
        raise DevError(f"{name} must be an integer of at least {minimum}")


def _machine_type(value: str | None) -> str | None:
    return value.upper() if value is not None else None


def _resolve_dockerfile(root: Path, value: str) -> Path:
    path = Path(value).expanduser()
    path = path.resolve() if path.is_absolute() else (root / path).resolve()
    if not path.is_file():
        raise DevError(f"no such Dockerfile: {path}")
    return path


def _discover_app(root: Path, previous: str | None) -> str | None:
    pyproject = root / "pyproject.toml"
    if not pyproject.is_file():
        return None
    try:
        with pyproject.open("rb") as file:
            data = tomli.load(file)
    except (OSError, tomli.TOMLDecodeError) as exc:
        raise DevError(f"could not read {pyproject}: {exc}") from exc
    tool = data.get("tool")
    fal = tool.get("fal") if isinstance(tool, dict) else None
    apps = fal.get("apps") if isinstance(fal, dict) else None
    if apps is None:
        return None
    if not isinstance(apps, dict):
        raise DevError("tool.fal.apps must be a table")
    if previous and previous in apps:
        return previous
    if len(apps) == 1:
        return next(iter(apps))
    if len(apps) > 1:
        raise DevError(
            "multiple fal apps found. Pass one (fal sandbox up APP) or set it in "
            f"{CONFIG_NAME}"
        )
    return None

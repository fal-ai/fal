"""Local state for `fal sandbox`.

A folder remembers the box it was last used with, so commands run there later
reattach to the same box without flags. A box remembers the team it runs as, and
the team whose production apps you have already accepted a deploy next to.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

STATE_DIR = Path.home() / ".fal" / "dev"


def _path(kind: str, subject: str, host: str | None) -> Path:
    digest = hashlib.sha256(f"{subject}\0{host or ''}".encode()).hexdigest()[:16]
    return STATE_DIR / kind / f"{digest}.json"


def _load(path: Path) -> dict:
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _update(path: Path, values: dict) -> None:
    current = _load(path)
    data = {
        key: value for key, value in {**current, **values}.items() if value is not None
    }
    if data == current:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    # Unique per process: editors may run several `fal sandbox ssh-proxy` at once.
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    # Owner only: a box's remembered variables may hold things like tokens.
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def _folder(project_dir: Path, host: str | None) -> Path:
    return _path("projects", str(project_dir.resolve()), host)


def load(project_dir: Path, host: str | None) -> dict:
    return _load(_folder(project_dir, host))


def update(project_dir: Path, host: str | None, **values) -> None:
    """Merge values into the folder's state; a value of None removes its key."""
    _update(
        _folder(project_dir, host),
        {**values, "project_dir": str(project_dir.resolve())},
    )


def load_box(app: str, host: str | None) -> dict:
    """What is remembered about box app `app`."""
    return _load(_path("boxes", app, host))


def update_box(app: str, host: str | None, **values) -> None:
    """Merge values into the state of box app `app`; None removes a key."""
    _update(_path("boxes", app, host), {**values, "app": app})


def forget_box(app: str, host: str | None) -> None:
    """Drop everything remembered about box app `app`."""
    _path("boxes", app, host).unlink(missing_ok=True)


def forget_name(project_dir: Path, name: str, host: str | None) -> None:
    """Make the folder forget box `name`, if it is the one it remembers."""
    if load(project_dir, host).get("name") == name:
        update(project_dir, host, name=None)

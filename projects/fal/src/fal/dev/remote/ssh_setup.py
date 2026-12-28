"""Shared OpenSSH bootstrap, also sent by value to project runners."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path
from string import Template
from typing import Iterable


def config_text(template: str, host_key: Path, excluded: Iterable[str]) -> str:
    # sshd starts sessions with a clean environment. Carry over the image's
    # paths and CUDA settings without forwarding the watchdog credential.
    skip = {*excluded, "HOME", "PWD", "OLDPWD", "SHLVL", "_", "TERM"}
    env = []
    for k, v in sorted(os.environ.items()):
        if k in skip or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", k):
            continue
        # SetEnv is line-oriented. Classic shells also source the private
        # user env file, which can carry multiline secrets.
        if "\n" in v or "\r" in v:
            continue
        escaped = v.replace("\\", "\\\\").replace('"', '\\"')
        env.append(f'"{k}={escaped}"')
    return Template(template).safe_substitute(HOST_KEY=host_key, ENV=" ".join(env))


def prepare(host_key: Path, target: Path, settings: str) -> None:
    Path("/run/sshd").mkdir(parents=True, exist_ok=True)
    host_key.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if not host_key.with_suffix(".pub").exists():
        host_key.unlink(missing_ok=True)
        subprocess.run(
            ["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(host_key)],
            check=True,
        )
    host_key.chmod(0o600)
    target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    target.touch(mode=0o600)
    target.chmod(0o600)
    target.write_text(settings)

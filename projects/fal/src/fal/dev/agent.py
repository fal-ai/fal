"""`fal sandbox login`: a thin client of the box's /agent routes, like the dashboard."""

from __future__ import annotations

import json
import re

from fal import flags
from fal.dev import config
from fal.dev.box import Box
from fal.dev.errors import DevError
from fal.dev.transport import post_json

AGENTS = ("claude",)
TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_-]{20,}")
TOKEN_END = "__fal_token_end__"


def plain_error(body: bytes | str) -> str:
    """A server answer as one line of plain text: its error field, never raw JSON."""
    text = body.decode(errors="replace") if isinstance(body, bytes) else body
    try:
        info = json.loads(text)
    except ValueError:
        return text.strip()[:500]
    if isinstance(info, dict):
        for key in ("error", "detail", "message"):
            if isinstance(info.get(key), (str, int)):
                return str(info[key])[:500]
    return str(info)[:500]


def _bare_host(host: str | None) -> str:
    """A host without scheme, default port or trailing slash, lowercased."""
    host = (host or "").strip().lower().split("://", 1)[-1].rstrip("/")
    return host.removesuffix(":443")


def _owner(box: Box) -> str:
    """The account the box's app belongs to, for its fal.run URL."""
    from fal.api.deploy import _get_user

    if box.account.team:
        return box.account.team
    return _get_user(box.client._create_rest_client()).username


def read_token(box: Box, runner_id: str) -> str:
    """This runner's box token, read over runner exec (admin only).

    Never persisted: a file cache would keep answering after the credential that
    passed the admin-only exec check changed.
    """
    # Runner exec can report the exit before the last output, so the command ends
    # with cat's status and a marker, and output is read up to the marker.
    command = f'cat {config.BOX_TOKEN_FILE}; rc=$?; echo; echo "$rc {TOKEN_END}"'
    _, out = box.run(runner_id, ["sh", "-c", command], until=TOKEN_END.encode())
    lines = [line.strip() for line in out.splitlines() if line.strip()]
    end = next((i for i, line in enumerate(lines) if TOKEN_END in line), -1)
    status = lines[end].split()[0] if end >= 0 else "unknown"
    token = lines[end - 1] if end >= 1 else ""
    if status != "0" and "No such file" not in out:
        # `out` may already hold the token; report only the exit status.
        raise DevError(f"could not read the sandbox's token (exit status {status})")
    if not TOKEN_PATTERN.fullmatch(token):
        raise DevError(
            "this sandbox has no token yet; "
            "restart it with: fal sandbox update --claude"
        )
    return token


class AgentBox:
    """Calls /agent/<agent>/<action> on the box through fal.run, signed in as you.

    A fal sign-in is enough. Under an API key the box wants its own token too,
    read over runner exec (admin only).
    """

    def __init__(self, box: Box, agent: str) -> None:
        self.box = box
        # An explicit --host picks its environment's fal.run, so the box token never
        # goes to another one. The parser fills in the default host, which must
        # keep the configured FAL_RUN_HOST.
        host = _bare_host(box.host)
        if host and host != _bare_host(flags.GRPC_HOST):
            run_host = flags.run_host_for(host)
        else:
            run_host = flags.FAL_RUN_HOST
        self.base = f"https://{run_host}/{_owner(box)}/{box.app}/agent/{agent}"
        self.token: str | None = None

    def call(
        self, action: str, payload: dict | None = None, timeout: int = 90
    ) -> tuple[int, dict]:
        status, info = self._post(action, payload, timeout)
        if status == 403 and self.token is None:
            # A box that requests woke at min_concurrency 0 still answers.
            self.token = read_token(self.box, self.box.require_runner(armed=False))
            status, info = self._post(action, payload, timeout)
        return status, info

    def _post(
        self, action: str, payload: dict | None, timeout: int
    ) -> tuple[int, dict]:
        headers = dict(self.box.auth_headers())
        if self.token:
            headers[config.BOX_TOKEN_HEADER] = self.token
        try:
            response = post_json(
                f"{self.base}/{action}", payload or {}, headers, timeout
            )
        except Exception as exc:
            return 0, {"error": str(exc) or repr(exc)}
        try:
            info = json.loads(response.content)
        except ValueError:
            info = {"error": plain_error(response.content)}
        return response.status_code, info if isinstance(info, dict) else {
            "error": str(info)
        }

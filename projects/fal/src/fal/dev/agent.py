"""`fal sandbox login`: a thin client of the box's /agent routes, like the dashboard."""

from __future__ import annotations

import contextlib
import json
import re

from fal import flags
from fal.dev import config, state
from fal.dev.box import Box
from fal.dev.errors import DevError
from fal.dev.transport import post_json

AGENTS = ("claude",)
TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_-]{20,}")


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


def _owner(box: Box) -> str:
    """The account the box's app belongs to, for its fal.run URL."""
    from fal.api.deploy import _get_user

    if box.account.team:
        return box.account.team
    return _get_user(box.client._create_rest_client()).username


def read_token(box: Box, runner_id: str) -> str:
    """This runner's box token, read once over runner exec (admin only) and cached."""
    cache = state.STATE_DIR / f"token-{box.app}.json"
    try:
        cached = json.loads(cache.read_text())
        if cached["runner_id"] == runner_id:
            return cached["token"]
    except (OSError, ValueError, KeyError):
        pass
    # The trailing sleep keeps runner exec from dropping the output at exit.
    command = f"cat {config.BOX_TOKEN_FILE}; sleep 1"
    code, out = box.run(runner_id, ["sh", "-c", command])
    token = out.strip().splitlines()[-1] if out.strip() else ""
    if code != 0 and "No such file" not in out:
        raise DevError(f"could not read the sandbox's token: {out.strip() or code}")
    if not TOKEN_PATTERN.fullmatch(token):
        raise DevError(
            "this sandbox has no token yet; restart it with: fal sandbox update --claude"
        )
    with contextlib.suppress(OSError):  # the cache is only a speedup
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.touch(mode=0o600)
        cache.chmod(0o600)
        cache.write_text(json.dumps({"runner_id": runner_id, "token": token}))
    return token


class AgentBox:
    """Calls /agent/<agent>/<action> on the box through fal.run, signed in as you.

    A fal sign-in is enough. Under an API key the box wants its own token too,
    read over runner exec (admin only).
    """

    def __init__(self, box: Box, agent: str) -> None:
        self.box = box
        self.base = (
            f"https://{flags.FAL_RUN_HOST}/{_owner(box)}/{box.app}/agent/{agent}"
        )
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

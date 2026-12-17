"""`fal dev login`: a thin client of the box's /agent routes, like the dashboard."""

from __future__ import annotations

import json

from fal import flags
from fal.dev import config
from fal.dev.box import Box
from fal.dev.hot import _owner, plain_error, read_token
from fal.dev.transport import post_json

AGENTS = ("claude",)


class AgentBox:
    """Calls /agent/<agent>/<action> on the box through fal.run, signed in as you.

    A fal sign-in is enough. Under an API key the box wants its own token too,
    read over runner exec (admin only), as for `fal dev hot`.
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
            headers[config.HOT_TOKEN_HEADER] = self.token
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

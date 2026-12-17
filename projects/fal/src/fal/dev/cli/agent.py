"""`fal dev login`: sign the box's coding agent in, the same way the dashboard does."""

from __future__ import annotations

import time

from rich.markup import escape

from fal.dev.agent import AgentBox
from fal.dev.cli.common import emit_json, err_console, get_box
from fal.dev.errors import DevError

POLL_SECONDS = 3
CONNECT_TIMEOUT = 120
# Steps on the way to connected: the code is being checked, or Remote Control is
# restarting.
WAITING_STATES = ("verifying", "signed_in")


def _check(status: int, info: dict) -> dict:
    if status != 200:
        raise DevError(info.get("error") or f"the box answered {status}")
    if info.get("state") == "error":
        raise DevError(info.get("message") or "sign-in failed")
    return info


def _wait_connected(agent: AgentBox, info: dict) -> dict:
    """Remote Control restarts after a login; wait until the box is listed."""
    deadline = time.time() + CONNECT_TIMEOUT
    while info.get("state") in WAITING_STATES and time.time() < deadline:
        time.sleep(POLL_SECONDS)
        info = _check(*agent.call("state"))
    return info


def cmd_login(args):
    err = err_console(args)
    agent = AgentBox(get_box(args), args.agent)
    info = _check(*agent.call("state"))
    if args.status:
        return emit_json(args, info) if args.json else err.print(_line(info))
    if info["state"] not in ("connected", "signed_in") or args.force:
        info = _check(*agent.call("start"))
        if info.get("state") != "waiting_for_code":
            raise DevError(f"no sign-in link from the box (state: {info.get('state')})")
        err.print("Open this link on any device and sign in:")
        # Plain print: the URL must not wrap or pick up markup.
        print(info["url"], flush=True)
        try:
            code = input("Paste the code it shows: ").strip()
        except (KeyboardInterrupt, EOFError):
            agent.call("cancel")
            raise
        info = _check(*agent.call("code", {"code": code}))
    info = _wait_connected(agent, info)
    if args.json:
        return emit_json(args, info)
    err.print(_line(info))


def _line(info: dict) -> str:
    state = info.get("state")
    if state == "connected":
        return (
            "Claude Code is signed in and listed in the Claude app: "
            f"{escape(info.get('link') or '')}"
        )
    message = f" ({info['message']})" if info.get("message") else ""
    return f"Claude Code: {escape(str(state))}{escape(message)}"

"""`fal sandbox login`: sign the box's coding agent in, as the dashboard does."""

from __future__ import annotations

import contextlib
import sys
import time

from rich.markup import escape

from fal.dev.agent import AgentBox
from fal.dev.cli.common import emit_json, err_console, get_box
from fal.dev.errors import DevError
from fal.dev.remote.agent_login import CODE_PATTERN

POLL_SECONDS = 3
CONNECT_TIMEOUT = 120
# Steps on the way to connected: the code is being checked, or Remote Control is
# restarting.
WAITING_STATES = ("verifying", "signed_in")
CODE_ATTEMPTS = 3
# Polls in a row that may fail (network, 5xx) before a wait gives up.
POLL_ATTEMPTS = 3


def _check(status: int, info: dict) -> dict:
    if status != 200:
        raise DevError(info.get("error") or f"the sandbox answered {status}")
    if info.get("state") == "error":
        raise DevError(info.get("message") or "sign-in failed")
    return info


def _poll(agent: AgentBox, deadline: float) -> dict:
    """Read the box's state; ride out a few transient failures, which would
    otherwise cancel a sign-in Claude is still finishing. Retries stop at the
    caller's deadline."""
    for attempt in range(POLL_ATTEMPTS):
        left = max(1, int(deadline - time.time()))
        status, info = agent.call("state", timeout=left)
        if status != 0 and status < 500:
            break
        if attempt == POLL_ATTEMPTS - 1 or time.time() + POLL_SECONDS >= deadline:
            break
        time.sleep(POLL_SECONDS)
    return _check(status, info)


def _wait_connected(agent: AgentBox, info: dict) -> dict:
    """Remote Control restarts after a login; wait until the box is listed."""
    deadline = time.time() + CONNECT_TIMEOUT
    while info.get("state") in WAITING_STATES and time.time() < deadline:
        time.sleep(POLL_SECONDS)
        info = _poll(agent, deadline)
    if info.get("state") != "connected":
        raise DevError(
            f"Claude Code is {info.get('state')} and not listed in the Claude app "
            "yet. Check `fal sandbox login claude --status`, or sign in again."
        )
    return info


def _cancel(agent: AgentBox) -> None:
    # Best effort: the next `start` also clears a leftover login session.
    with contextlib.suppress(DevError):
        agent.call("cancel")


def _start_login(agent: AgentBox) -> dict:
    """`start` returns `starting` when claude has not printed its URL within the
    box's short wait; keep reading state instead of failing a healthy sign-in."""
    deadline = time.time() + CONNECT_TIMEOUT
    try:
        status, info = agent.call("start")
    except KeyboardInterrupt:
        # The start may have gone through; a reply that never arrived can't say.
        _cancel(agent)
        raise
    # A failed start left nothing to cancel, and cancel would end another sign-in.
    info = _check(status, info)
    try:
        while info.get("state") == "starting" and time.time() < deadline:
            time.sleep(POLL_SECONDS)
            info = _poll(agent, deadline)
    except (KeyboardInterrupt, DevError):
        _cancel(agent)
        raise
    state = info.get("state")
    # --force on a box that is already signed in can finish without a link.
    if state in ("connected", "signed_in"):
        return info
    if state != "waiting_for_code" or not info.get("url"):
        _cancel(agent)
        raise DevError(f"no sign-in link from the sandbox (state: {state})")
    return info


def cmd_login(args):
    err = err_console(args)
    box = get_box(args)
    # A sign-in needs an armed box: one scaled to 0 is reaped keep_alive seconds
    # after the last request, and the browser sign-in sends none, so a late code
    # would cold-start a new runner. --status only reads.
    box.require_runner(armed=not args.status)
    agent = AgentBox(box, args.agent)
    status, info = agent.call("state")
    # The last sign-in's failure is kept until the next start; show it, don't stop.
    failed = status == 200 and info.get("state") == "error"
    if not failed:
        info = _check(status, info)
    if args.status:
        return emit_json(args, info) if args.json else err.print(_line(info))
    if failed:
        err.print(escape(info.get("message") or "The last sign-in failed."))
    if info["state"] not in ("connected", "signed_in") or args.force:
        info = _start_login(agent)
        if info.get("state") == "waiting_for_code":
            err.print("Open this link on any device and sign in:")
            # Plain print: the URL must not wrap or pick up markup.
            # In --json mode stdout holds only the final JSON object.
            out = sys.stderr if args.json else sys.stdout
            print(info["url"], file=out, flush=True)
            info = _ask_for_code(agent, err)
    info = _wait_connected(agent, info)
    if args.json:
        return emit_json(args, info)
    err.print(_line(info))


def _settle(agent: AgentBox, info: dict) -> dict:
    """`code` answers `verifying` after a few seconds; Claude can still reject
    the code later, and that must come back here, not after the prompt is gone."""
    deadline = time.time() + CONNECT_TIMEOUT
    while info.get("state") == "verifying" and time.time() < deadline:
        time.sleep(POLL_SECONDS)
        info = _poll(agent, deadline)
    return info


def _ask_for_code(agent: AgentBox, err) -> dict:
    """Claude asks again when a code is malformed, so ask again too."""
    try:
        for _ in range(CODE_ATTEMPTS):
            # Codes have no spaces; a pasted one can pick up wrapping.
            err.print("Paste the code it shows: ", end="")
            code = "".join(input().split())
            if not code:
                err.print("No code entered.")
                continue
            if not CODE_PATTERN.fullmatch(code):
                # The box refuses it too, but checking here sends nothing: a
                # refused send can leave a partial code typed into the sign-in.
                err.print("That code has characters a sign-in code never has.")
                continue
            info = _check(*agent.call("code", {"code": code}))
            info = _settle(agent, info)
            if info.get("state") != "waiting_for_code":
                return info
            err.print(escape(info.get("message") or "That code was not accepted."))
    except (KeyboardInterrupt, EOFError, DevError):
        _cancel(agent)
        raise
    _cancel(agent)
    raise DevError("no accepted code; run `fal sandbox login claude` again")


def _line(info: dict) -> str:
    state = info.get("state")
    if state == "connected":
        return (
            "Claude Code is signed in and listed in the Claude app: "
            f"{escape(info.get('link') or '')}"
        )
    message = f" ({info['message']})" if info.get("message") else ""
    return f"Claude Code: {escape(str(state))}{escape(message)}"

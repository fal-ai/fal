"""Sign the box's coding agent in, from the dashboard or `fal sandbox login`.

Claude Code's `claude auth login` prints a URL, then waits for the code that
the browser shows after sign-in. It runs in a tmux session on the box; this
module reads the URL from that pane and types the code into it, so a client
only needs to open the URL and send the code back. Remote Control needs this
full login: the long-lived token from `claude setup-token` is refused.

States, in order: signed_out, starting, waiting_for_code, verifying, signed_in
(Remote Control starting), connected; error from any step.
"""

from __future__ import annotations

import hmac
import json
import os
import re
import shlex
import signal
import subprocess
import threading
import time
from pathlib import Path
from typing import Callable

# Not "claude-...": tmux falls back to prefix matches, so `-t claude` would
# find it while Remote Control is down.
LOGIN_SESSION = "agent-login"
EXIT_MARKER = "__DEVBOX_LOGIN_EXIT__="
# Inference-only: Remote Control refuses it, and while it is set Claude Code
# reports it instead of the stored login.
TOKEN_ENV = "CLAUDE_CODE_OAUTH_TOKEN"
URL_PATTERN = re.compile(r"https://\S+/oauth/authorize\S*")
LINK_PATTERN = re.compile(r"https://claude\.ai/code\S*")
# The banner `claude remote-control` shows once the machine is registered.
READY_PATTERN = re.compile(r"\bReady \u00b7")
# The question `claude remote-control` asks on its first run.
CONSENT_PROMPT = "Enable Remote Control? (y/n)"
# The question with nothing typed after it (a box border may follow).
CONSENT_ASKING = re.compile(re.escape(CONSENT_PROMPT) + r"[\s\u2502|]*$")
# `claude auth login` asks again, rather than exiting, when a code is malformed.
CODE_PROMPT = "Paste code here if prompted"
# Printable, no spaces: what the sign-in page shows.
CODE_PATTERN = re.compile(r"[\x21-\x7e]{1,2048}")
DEFAULT_LINK = "https://claude.ai/code"
STATUS_CACHE_SECONDS = 15
# Short: the box serves one request at a time, and clients poll while a step
# is under way.
URL_WAIT_SECONDS = 8
VERIFY_WAIT_SECONDS = 6
# Remote Control counts as connected once it has stayed up this long.
CONNECTED_AFTER_SECONDS = 20
# Auth methods of a person signed in to fal (dashboard or `fal auth login`), as
# the gateway reports them to a private app. API keys are not among them: a key
# that can call the app must not be able to sign the box in to another account.
SESSION_METHOD = re.compile(r"(workos|auth0)=\S+")
# A code was typed but `claude auth login` never finished.
VERIFY_GIVE_UP_SECONDS = 90

Runner = Callable[..., "tuple[int, str]"]


def run(argv: list[str], timeout: float = 30, env: dict | None = None):
    """Run a command; (exit code, stdout and stderr). Never raises."""
    try:
        done = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 127, str(exc)
    return done.returncode, (done.stdout or "") + (done.stderr or "")


def caller_allowed(
    method: str, given_token: str, token: str, sessions: bool = True
) -> bool:
    """A fal sign-in, or the box's own token (read over admin-only runner exec).

    `sessions` is off on team boxes: any team member's sign-in reaches the
    app, but only team admins may run code on it, and Remote Control does.
    """
    # Bytes: compare_digest raises TypeError on a non-ASCII str header.
    if (
        token
        and given_token
        and hmac.compare_digest(given_token.encode(), token.encode())
    ):
        return True
    return sessions and SESSION_METHOD.fullmatch(method) is not None


def consent_pending(pane: str) -> bool:
    """Whether the first-run question is at the bottom of the screen.

    An answered question stays on the screen above the banner that follows it;
    a footer hint may sit under a waiting one, so the last few lines count.
    """
    lines = [line for line in pane.splitlines() if line.strip()]
    for index in range(len(lines) - 1, max(len(lines) - 4, -1), -1):
        # Only the unanswered question ends in "(y/n)": an answered one has
        # "y" after it, and must not count again when other output follows.
        if CONSENT_ASKING.search(lines[index]):
            after = "\n".join(lines[index + 1 :])
            return not (READY_PATTERN.search(after) or LINK_PATTERN.search(after))
    return False


def trust_folder(config_dir: Path, folder: str) -> None:
    """Pre-answer Claude Code's folder trust question for `folder`.

    Claude Code's own error text names this key as the way to trust a folder
    without a person present. Leaves a config it cannot parse alone.
    """
    path = config_dir / ".claude.json"
    try:
        data = json.loads(path.read_text()) if path.exists() else {}
    except (OSError, ValueError):
        return
    if not isinstance(data, dict):
        return
    projects = data.setdefault("projects", {})
    entry = projects.setdefault(folder, {})
    if entry.get("hasTrustDialogAccepted") is True:
        return
    entry["hasTrustDialogAccepted"] = True
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


class ClaudeLogin:
    """The sign-in state machine; one per box, shared by its routes and threads."""

    def __init__(
        self,
        config_dir: Path,
        workdir: str,
        server_session: str,
        runner: Runner = run,
        clock: Callable[[], float] = time.time,
        on_signed_in: Callable[[], None] = lambda: None,
        env: Callable[[], dict] | None = None,
    ) -> None:
        self.config_dir = config_dir
        self.workdir = workdir
        self.server_session = server_session
        self.run = runner
        self.clock = clock
        self.on_signed_in = on_signed_in
        # Keeps the runner's secrets out of a tmux server this login starts.
        self.env = env
        self.submitted_at: float | None = None
        self.prompts_at_submit = 0
        self.lock = threading.Lock()
        self.submitted = False
        # A failed sign-in's message, kept until the next start or cancel: the
        # supervisor polls too and must not clear it before the client reads it.
        self.last_error: str | None = None
        self.server_started: float | None = None
        # When a login last asked for a Remote Control restart: until the server
        # restarts after it, the old session's link is not the new login's.
        self.login_at: float | None = None
        self._status: tuple[float, bool] | None = None

    # -- the agent ---------------------------------------------------------
    def env_prefix(self) -> str:
        """Runs a command with the stored login rather than the token secret."""
        return (
            f"env -u {TOKEN_ENV} CLAUDE_CONFIG_DIR={shlex.quote(str(self.config_dir))}"
        )

    def signed_in(self, fresh: bool = False) -> bool:
        """Whether Claude Code holds a full login (not only the token secret)."""
        now = self.clock()
        if not fresh and self._status and now - self._status[0] < STATUS_CACHE_SECONDS:
            return self._status[1]
        env = {k: v for k, v in os.environ.items() if k != TOKEN_ENV}
        env["CLAUDE_CONFIG_DIR"] = str(self.config_dir)
        code, out = self.run(["claude", "auth", "status"], timeout=30, env=env)
        try:
            info = json.loads(out[out.index("{") :]) if code == 0 else {}
        except ValueError:
            info = {}
        result = bool(info.get("loggedIn")) and info.get("authMethod") != "oauth_token"
        self._status = (now, result)
        return result

    # -- tmux --------------------------------------------------------------
    # Targets are exact ("=name"): a bare name also matches a session it
    # prefixes, such as a user's own "claude-work".
    def has_session(self, name: str) -> bool:
        return self.run(["tmux", "has-session", "-t", f"={name}"], timeout=5)[0] == 0

    def pane(self, name: str) -> str:
        code, out = self.run(
            ["tmux", "capture-pane", "-p", "-J", "-t", f"={name}:"], timeout=5
        )
        return out if code == 0 else ""

    def keys(self, name: str, *keys: str, literal: bool = False) -> bool:
        # `--`: a code may start with "-".
        flag = ["-l", "--"] if literal else []
        code, _ = self.run(
            ["tmux", "send-keys", "-t", f"={name}:", *flag, *keys], timeout=5
        )
        return code == 0

    def kill(self, name: str) -> None:
        self.run(["tmux", "kill-session", "-t", f"={name}"], timeout=5)

    def kill_tree(self, name: str) -> None:
        """Kill the session and every process under its panes.

        Killing only the tmux session orphans claude, which would keep the box
        listed under the old account.
        """
        code, out = self.run(
            ["tmux", "list-panes", "-s", "-t", f"={name}:", "-F", "#{pane_pid}"],
            timeout=5,
        )
        roots = {int(p) for p in out.split() if p.isdigit()} if code == 0 else set()
        # Stop the tree before killing it: a stopped process cannot fork, and a
        # killed parent's children are reparented out of reach of the walk.
        stopped: set[int] = set()
        for _ in range(5):
            children: dict[int, list[int]] = {}
            for pid, ppid in self._parents().items():
                children.setdefault(ppid, []).append(pid)
            tree, queue = set(), list(roots | stopped)
            while queue:
                pid = queue.pop()
                if pid not in tree:
                    tree.add(pid)
                    queue.extend(children.get(pid, []))
            new = tree - stopped
            if not new:
                break
            for pid in new:
                self._signal(pid, signal.SIGSTOP)
            stopped |= new
        for pid in stopped:
            self._signal(pid, signal.SIGKILL)
        self.kill(name)

    @staticmethod
    def _parents() -> dict[int, int]:
        """Each process's parent, read from /proc: the box image need not have ps."""
        parents = {}
        for stat in Path("/proc").glob("[0-9]*/stat"):
            try:
                # The command name may hold spaces; the fields after its ")" do not.
                fields = stat.read_text().rpartition(")")[2].split()
                parents[int(stat.parent.name)] = int(fields[1])
            except (OSError, ValueError, IndexError):
                continue
        return parents

    @staticmethod
    def _signal(pid: int, sig: int) -> None:
        try:
            os.kill(pid, sig)
        except OSError:
            pass

    # -- Remote Control ----------------------------------------------------
    def answer_prompts(self) -> None:
        """Say yes to Remote Control's first-run question; the box opted in to it."""
        if consent_pending(self.pane(self.server_session)):
            self.keys(self.server_session, "y", "Enter")

    # -- client actions ----------------------------------------------------
    def state(self) -> dict:
        with self.lock:
            return self._state()

    def start(self) -> dict:
        """Start a fresh sign-in and wait for its URL."""
        with self.lock:
            self.kill(LOGIN_SESSION)
            self.submitted = False
            self.submitted_at = None
            self.last_error = None
            command = (
                f"{self.env_prefix()} claude auth login; "
                f"echo {EXIT_MARKER}$?; sleep 3600"
            )
            code, out = self.run(
                [
                    "tmux",
                    "new-session",
                    "-d",
                    "-s",
                    LOGIN_SESSION,
                    "-x",
                    "500",
                    "-y",
                    "50",
                    "-c",
                    self.workdir,
                    command,
                ],
                timeout=10,
                env=self.env() if self.env else None,
            )
            if code != 0:
                return self._error(f"could not start the sign-in: {out.strip()}")
            deadline = self.clock() + URL_WAIT_SECONDS
            while self.clock() < deadline:
                info = self._state()
                if info["state"] != "starting":
                    return info
                time.sleep(0.5)
            return self._state()

    def submit(self, code: str) -> dict:
        """Type the code from the sign-in page into the waiting `claude auth login`."""
        code = (code or "").strip()
        with self.lock:
            if not CODE_PATTERN.fullmatch(code):
                return self._error("that code is empty or has spaces; copy it again")
            if not self.has_session(LOGIN_SESSION):
                return self._error("no sign-in is waiting; start again")
            # Counted before typing: Claude can ask again before the next look.
            self.prompts_at_submit = self.pane(LOGIN_SESSION).count(CODE_PROMPT)
            if not (
                self.keys(LOGIN_SESSION, code, literal=True)
                and self.keys(LOGIN_SESSION, "Enter")
            ):
                return self._error("could not type the code into the sign-in")
            self.submitted = True
            self.submitted_at = self.clock()
            deadline = self.clock() + VERIFY_WAIT_SECONDS
            while self.clock() < deadline:
                info = self._state()
                if info["state"] != "verifying":
                    return info
                time.sleep(1)
            return self._state()

    def cancel(self) -> dict:
        with self.lock:
            self.kill(LOGIN_SESSION)
            self.submitted = False
            self.last_error = None
            return self._state()

    # -- internals ---------------------------------------------------------
    def _error(self, message: str) -> dict:
        return {**self._base(), "state": "error", "message": message}

    def _fail(self, message: str) -> dict:
        self.last_error = message
        return self._error(message)

    def _base(self) -> dict:
        return {"agent": "claude", "url": None, "link": None, "message": None}

    def _state(self) -> dict:
        info = self._base()
        if self.has_session(LOGIN_SESSION):
            pane = self.pane(LOGIN_SESSION)
            marker = re.search(re.escape(EXIT_MARKER) + r"(\d+)", pane)
            if marker is None:
                url = URL_PATTERN.search(pane)
                if self.submitted:
                    if self.clock() - (self.submitted_at or 0) > VERIFY_GIVE_UP_SECONDS:
                        self.kill(LOGIN_SESSION)
                        self.submitted = False
                        return self._fail(
                            "Claude did not accept the code. Start again and "
                            "paste a fresh code."
                        )
                    if pane.count(CODE_PROMPT) > self.prompts_at_submit:
                        # Claude rejected the code and is waiting for another one.
                        self.submitted = False
                        # Prompt lines echo the code typed, so they are not a message.
                        said = [
                            line.strip()
                            for line in pane[: pane.rfind(CODE_PROMPT)].splitlines()
                            if line.strip() and CODE_PROMPT not in line
                        ]
                        return {
                            **info,
                            "state": "waiting_for_code",
                            "url": url.group(0) if url else None,
                            "message": said[-1] if said else None,
                        }
                    return {**info, "state": "verifying"}
                if url:
                    return {**info, "state": "waiting_for_code", "url": url.group(0)}
                return {**info, "state": "starting"}
            self.kill(LOGIN_SESSION)
            self.submitted = False
            if marker.group(1) != "0":
                tail = pane[: marker.start()].strip().splitlines()[-4:]
                return self._fail("sign-in failed: " + (" ".join(tail) or "no output"))
            if not self.signed_in(fresh=True):
                return self._fail(
                    "Sign-in finished, but Claude Code still is not signed in. "
                    "Try again."
                )
            self.login_at = self.clock()
            self.on_signed_in()
        if self.last_error:
            return self._error(self.last_error)
        if not self.signed_in():
            return {**info, "state": "signed_out"}
        if not self.has_session(self.server_session):
            return {**info, "state": "signed_in", "message": "starting Remote Control"}
        pane = self.pane(self.server_session)
        if consent_pending(pane):
            return {**info, "state": "signed_in", "message": "enabling Remote Control"}
        link = LINK_PATTERN.search(pane)
        registered = READY_PATTERN.search(pane) is not None
        up = self.server_started is not None and (
            self.clock() - self.server_started > CONNECTED_AFTER_SECONDS
        )
        restarting = self.login_at is not None and (
            self.server_started is None or self.server_started < self.login_at
        )
        if (link or registered or up) and not restarting:
            return {
                **info,
                "state": "connected",
                "link": link.group(0) if link else DEFAULT_LINK,
            }
        return {**info, "state": "signed_in", "message": "starting Remote Control"}

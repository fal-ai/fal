import asyncio
import json
import os
import runpy
from unittest.mock import MagicMock

import pytest

from fal.dev import config
from fal.dev.box import BOX_APP
from fal.dev.remote import agent_login
from fal.dev.remote.agent_login import EXIT_MARKER, LOGIN_SESSION, ClaudeLogin

URL = "https://claude.ai/oauth/authorize?code=true&client_id=abc&state=xyz"


class FakeBox:
    """tmux sessions as pane text, and what `claude auth status` reports."""

    def __init__(self):
        self.panes: dict[str, str] = {}
        self.auth = {"loggedIn": True, "authMethod": "oauth_token"}
        self.calls: list[list[str]] = []
        self.now = 1000.0

    def clock(self):
        return self.now

    def run(self, argv, timeout=30, env=None):
        self.calls.append(argv)
        if argv[:3] == ["claude", "auth", "status"]:
            assert agent_login.TOKEN_ENV not in (env or {})
            return 0, json.dumps(self.auth)
        verb, rest = argv[1], argv[2:]
        target = rest[rest.index("-t") + 1] if "-t" in rest else None
        name = None
        if target is not None:
            # Only exact targets ("=name" or "=name:") are accepted: a bare
            # name would also match a session it prefixes.
            assert target.startswith("="), target
            name = target[1:].removesuffix(":")
        if verb == "has-session":
            return (0 if name in self.panes else 1), ""
        if verb == "capture-pane":
            return (0, self.panes[name]) if name in self.panes else (1, "")
        if verb == "kill-session":
            self.panes.pop(name, None)
            return 0, ""
        if verb == "new-session":
            self.panes[rest[rest.index("-s") + 1]] = "Opening browser to sign in…\n"
            # The URL shows up while start() polls.
            self.panes[LOGIN_SESSION] += (
                f"If the browser didn't open, visit:\n{URL}\n"
                "Paste code here if prompted >"
            )
            return 0, ""
        if verb == "send-keys":
            return 0, ""
        raise AssertionError(argv)


@pytest.fixture
def box(tmp_path):
    return FakeBox()


def make(box, tmp_path, **kw):
    return ClaudeLogin(
        tmp_path, "/work/fal-devbox", "claude", runner=box.run, clock=box.clock, **kw
    )


def test_the_token_secret_alone_counts_as_signed_out(box, tmp_path):
    """Remote Control refuses the inference-only token, so it is not a sign-in."""
    assert make(box, tmp_path).state()["state"] == "signed_out"


def test_start_returns_the_url_and_runs_without_the_token(box, tmp_path):
    info = make(box, tmp_path).start()

    assert info == {**info, "state": "waiting_for_code", "url": URL}
    new = next(c for c in box.calls if c[1] == "new-session")
    assert f"env -u {agent_login.TOKEN_ENV}" in new[-1]
    assert "claude auth login" in new[-1]


def test_a_good_code_signs_in_and_restarts_remote_control(box, tmp_path):
    restarted = []
    login = make(box, tmp_path, on_signed_in=lambda: restarted.append(1))
    login.start()

    def run(argv, timeout=30, env=None):
        if argv[1] == "send-keys" and argv[-1] == "Enter":
            box.panes[LOGIN_SESSION] += f"\nLogin successful\n{EXIT_MARKER}0\n"
            box.auth = {"loggedIn": True, "authMethod": "claude.ai"}
        return FakeBox.run(box, argv, timeout, env)

    login.run = run
    info = login.submit("abc-123#state")

    assert [
        "tmux",
        "send-keys",
        "-t",
        f"={LOGIN_SESSION}:",
        "-l",
        "--",
        "abc-123#state",
    ] in box.calls
    assert info["state"] == "signed_in"
    assert restarted == [1]
    assert LOGIN_SESSION not in box.panes


def test_a_rejected_code_is_an_error_with_the_reason(box, tmp_path):
    login = make(box, tmp_path)
    login.start()
    box.panes[LOGIN_SESSION] += f"\nOAuth error: invalid code\n{EXIT_MARKER}1\n"

    info = login.state()

    assert info["state"] == "error"
    assert "invalid code" in info["message"]


def test_a_malformed_code_goes_back_to_waiting_with_claudes_message(box, tmp_path):
    login = make(box, tmp_path)
    login.start()

    def run(argv, timeout=30, env=None):
        if argv[1] == "send-keys" and argv[-1] == "Enter":
            box.panes[LOGIN_SESSION] += (
                " half-a-code\nThat doesn't look like the full code.\n"
                "Paste code here if prompted >"
            )
        return FakeBox.run(box, argv, timeout, env)

    login.run = run
    info = login.submit("half-a-code")

    assert info["state"] == "waiting_for_code"
    assert info["url"] == URL
    assert info["message"] == "That doesn't look like the full code."
    assert LOGIN_SESSION in box.panes  # the same sign-in still takes a code


def test_a_silent_re_prompt_never_reports_the_code_as_the_message(box, tmp_path):
    login = make(box, tmp_path)
    login.start()

    def run(argv, timeout=30, env=None):
        if argv[1] == "send-keys" and argv[-1] == "Enter":
            box.panes[LOGIN_SESSION] += " secret-ish\nPaste code here if prompted >"
        return FakeBox.run(box, argv, timeout, env)

    login.run = run
    info = login.submit("secret-ish")

    assert info["state"] == "waiting_for_code"
    assert "secret-ish" not in (info["message"] or "")


def test_a_failure_seen_first_by_the_supervisor_still_reaches_the_client(box, tmp_path):
    login = make(box, tmp_path)
    login.start()
    box.panes[LOGIN_SESSION] += f"\nOAuth error: invalid code\n{EXIT_MARKER}1\n"
    login.state()  # the supervisor's poll kills the finished login session

    assert "invalid code" in login.state()["message"]
    assert login.cancel()["state"] == "signed_out"


def test_a_failed_re_login_on_a_signed_in_box_is_still_reported(box, tmp_path):
    box.auth = {"loggedIn": True, "authMethod": "claude.ai"}
    login = make(box, tmp_path)
    login.start()
    box.panes[LOGIN_SESSION] += f"\nOAuth error: invalid code\n{EXIT_MARKER}1\n"
    login.state()  # the supervisor's poll

    assert login.state()["state"] == "error"
    assert login.cancel()["state"] == "signed_in"


@pytest.mark.parametrize("code", ["", "has space", "a\nb"])
def test_bad_codes_are_refused_before_typing(box, tmp_path, code):
    login = make(box, tmp_path)
    login.start()

    assert login.submit(code)["state"] == "error"
    assert not any(c[1] == "send-keys" for c in box.calls)


def test_connected_once_remote_control_is_up(box, tmp_path):
    box.auth = {"loggedIn": True, "authMethod": "claude.ai"}
    login = make(box, tmp_path)
    box.panes["claude"] = "Remote Control active\n"
    login.server_started = box.now

    assert login.state()["state"] == "signed_in"
    box.now += 60
    login._status = None
    info = login.state()
    assert info["state"] == "connected"
    assert info["link"] == agent_login.DEFAULT_LINK

    box.panes["claude"] = "Continue at https://claude.ai/code/session_123\n"
    assert login.state()["link"] == "https://claude.ai/code/session_123"


def _answered_consent_pane(tail):
    return "Enable Remote Control? (y/n) y\n" + tail


def test_an_answered_first_run_question_does_not_hide_a_connected_server(box, tmp_path):
    box.auth = {"loggedIn": True, "authMethod": "claude.ai"}
    login = make(box, tmp_path)
    link = "https://claude.ai/code?environment=env_01ABC"
    box.panes["claude"] = _answered_consent_pane(
        f"\n·✔︎· Ready · fal-sandbox\nCode anywhere at {link}\n"
    )
    login.server_started = box.now

    info = login.state()

    assert info["state"] == "connected"
    assert info["link"] == link


def test_ready_without_a_link_is_connected_at_once(box, tmp_path):
    box.auth = {"loggedIn": True, "authMethod": "claude.ai"}
    login = make(box, tmp_path)
    box.panes["claude"] = _answered_consent_pane("·✔︎· Ready · fal-sandbox\n")
    login.server_started = box.now

    info = login.state()

    assert info["state"] == "connected"
    assert info["link"] == agent_login.DEFAULT_LINK


def test_an_answered_question_followed_by_other_output_is_not_asked_again(
    box, tmp_path
):
    login = make(box, tmp_path)
    box.panes["claude"] = _answered_consent_pane("Starting Remote Control...\n")

    login.answer_prompts()

    assert not any(c[:2] == ["tmux", "send-keys"] for c in box.calls)


def test_a_footer_under_the_first_run_question_is_still_enabling(box, tmp_path):
    box.auth = {"loggedIn": True, "authMethod": "claude.ai"}
    login = make(box, tmp_path)
    box.panes["claude"] = "Enable Remote Control? (y/n) \nEnter to confirm\n"
    login.server_started = box.now

    assert login.state()["message"] == "enabling Remote Control"


def test_a_waiting_first_run_question_is_still_enabling(box, tmp_path):
    box.auth = {"loggedIn": True, "authMethod": "claude.ai"}
    login = make(box, tmp_path)
    box.panes["claude"] = "Some intro\nEnable Remote Control? (y/n) \n"
    login.server_started = box.now

    info = login.state()

    assert info["state"] == "signed_in"
    assert info["message"] == "enabling Remote Control"


def test_remote_controls_first_run_question_is_answered(box, tmp_path):
    login = make(box, tmp_path)
    box.panes["claude"] = "Some intro\nEnable Remote Control? (y/n) \n"

    login.answer_prompts()

    assert ["tmux", "send-keys", "-t", "=claude:", "y", "Enter"] in box.calls


@pytest.mark.parametrize(
    ("method", "given", "allowed"),
    [
        ("workos=user_123", "", True),
        ("auth0=abc", "", True),
        ("key_abc123", "", False),
        ("", "", False),
        ("key_abc123", "box-token", True),
        ("key_abc123", "wrong", False),
    ],
)
def test_only_people_or_the_box_token_may_sign_in(method, given, allowed):
    assert agent_login.caller_allowed(method, given, "box-token") is allowed


def test_team_boxes_refuse_a_session_method_at_the_endpoint(monkeypatch, tmp_path):
    monkeypatch.setenv(config.ENV_NAME, "demo")
    monkeypatch.setenv(config.ENV_CLAUDE, "1")
    monkeypatch.setenv(config.ENV_TEAM_BOX, "1")
    monkeypatch.setenv(config.ENV_MACHINE_TYPE, "GPU-B200")
    monkeypatch.setenv(config.ENV_PYTHON_VERSION, "3.12")
    monkeypatch.setenv(config.ENV_FAL_SPEC, "fal==1.84.0")
    module = runpy.run_path(str(BOX_APP))

    def call(method):
        request = MagicMock()
        request.headers = {"X-Fal-Authorization-Method": method}
        return asyncio.run(
            module["Sandbox"].agent(MagicMock(), "claude", "state", request)
        ).status_code

    assert call("workos=user_123") == 403
    assert call("key=abc") == 403


def test_team_boxes_take_only_the_box_token():
    """Any member's sign-in reaches a team app; only admins may run code on it."""
    allowed = agent_login.caller_allowed
    assert not allowed("workos=user_123", "", "box-token", sessions=False)
    assert allowed("workos=user_123", "box-token", "box-token", sessions=False)


@pytest.mark.parametrize(
    "method", ["workos=", "auth0=", "key=abc", "xworkos=u", "workos=a b"]
)
def test_forged_looking_methods_are_refused(method):
    assert not agent_login.caller_allowed(method, "", "box-token")


def _signed_in_box(box):
    box.auth = {"loggedIn": True, "authMethod": "claude.ai"}


def test_a_finished_login_that_left_no_sign_in_is_an_error(box, tmp_path):
    login = make(box, tmp_path)
    login.start()
    box.panes[LOGIN_SESSION] += f"\n{EXIT_MARKER}0\n"  # auth stays token-only

    info = login.state()

    assert info["state"] == "error"
    assert "still is not signed in" in info["message"]


def test_a_code_claude_never_acts_on_gives_up_with_a_fresh_start_hint(
    box, tmp_path, monkeypatch
):
    monkeypatch.setattr(
        agent_login.time, "sleep", lambda s: setattr(box, "now", box.now + s)
    )
    login = make(box, tmp_path)
    login.start()
    login.run = lambda argv, timeout=30, env=None: FakeBox.run(box, argv, timeout, env)
    login.submit("abc")
    assert login.state()["state"] == "verifying"

    box.now += agent_login.VERIFY_GIVE_UP_SECONDS + 1
    info = login.state()

    assert info["state"] == "error"
    assert "fresh code" in info["message"]
    assert LOGIN_SESSION not in box.panes


def test_login_tmux_gets_the_filtered_env_not_the_runners(box, tmp_path):
    seen = []
    login = make(box, tmp_path, env=lambda: {"ONLY": "this"})
    login.run = lambda argv, timeout=30, env=None: (
        seen.append((argv[1], env)),
        FakeBox.run(box, argv, timeout, env),
    )[1]

    login.start()

    assert ("new-session", {"ONLY": "this"}) in seen


def test_login_session_is_not_found_by_a_claude_prefix():
    """tmux matches name prefixes: `-t claude` must not find the login session."""
    assert not LOGIN_SESSION.startswith("claude")


def test_trust_folder_keeps_the_rest_of_the_config(tmp_path):
    (tmp_path / ".claude.json").write_text(json.dumps({"userID": "u"}))

    agent_login.trust_folder(tmp_path, "/work/fal-devbox")

    data = json.loads((tmp_path / ".claude.json").read_text())
    assert data["userID"] == "u"
    assert data["projects"]["/work/fal-devbox"]["hasTrustDialogAccepted"] is True


def test_trust_folder_leaves_a_broken_config_alone(tmp_path):
    (tmp_path / ".claude.json").write_text("{nope")

    agent_login.trust_folder(tmp_path, "/work/fal-devbox")

    assert (tmp_path / ".claude.json").read_text() == "{nope"


def test_a_non_ascii_token_header_is_refused_not_an_error():
    assert not agent_login.caller_allowed("key=abc", "tökén", "box-token")


def test_the_api_key_403_points_to_the_cli(monkeypatch):
    monkeypatch.setenv(config.ENV_NAME, "demo")
    monkeypatch.setenv(config.ENV_CLAUDE, "1")
    monkeypatch.setenv(config.ENV_TEAM_BOX, "1")
    monkeypatch.setenv(config.ENV_MACHINE_TYPE, "GPU-B200")
    monkeypatch.setenv(config.ENV_PYTHON_VERSION, "3.12")
    monkeypatch.setenv(config.ENV_FAL_SPEC, "fal==1.84.0")
    module = runpy.run_path(str(BOX_APP))
    request = MagicMock()
    request.headers = {"X-Fal-Authorization-Method": "workos=user_1"}

    response = asyncio.run(
        module["Sandbox"].agent(MagicMock(), "claude", "state", request)
    )

    assert "API key" in json.loads(response.body)["error"]


def test_a_forced_restart_is_not_connected_until_the_new_server_is_up(box, tmp_path):
    box.auth = {"loggedIn": True, "authMethod": "claude.ai"}
    login = make(box, tmp_path)
    box.panes["claude"] = "Continue at https://claude.ai/code/session_old\n"
    login.server_started = box.now - 600
    login.login_at = box.now  # a new login asked for a restart

    assert login.state()["state"] == "signed_in"
    login.server_started = box.now + 1  # the supervisor started the new one
    login._status = None
    assert login.state()["state"] == "connected"


@pytest.mark.skipif(
    os.name == "nt", reason="kills processes with POSIX signals on the Linux sandbox"
)
def test_killing_the_server_also_kills_claude_under_the_pane(
    box, tmp_path, monkeypatch
):
    signals = []
    monkeypatch.setattr(
        agent_login.os, "kill", lambda pid, sig: signals.append((pid, sig))
    )
    # 103 is forked under 102 between the first look and the stop.
    snapshots = [
        {100: 1, 101: 100, 102: 101, 200: 1},
        {100: 1, 101: 100, 102: 101, 103: 102, 200: 1},
    ]

    def run(argv, timeout=30, env=None):
        box.calls.append(argv)
        return 0, "100\n" if argv[1] == "list-panes" else ""

    login = make(box, tmp_path)
    login.run = run
    login._parents = lambda: snapshots[0] if len(snapshots) == 1 else snapshots.pop(0)
    login.kill_tree("claude")

    killed = sorted(pid for pid, sig in signals if sig == agent_login.signal.SIGKILL)
    assert killed == [100, 101, 102, 103]
    assert ["tmux", "kill-session", "-t", "=claude"] in box.calls


def test_parents_reads_proc_without_ps():
    parents = agent_login.ClaudeLogin._parents()

    if not agent_login.Path("/proc").is_dir():
        pytest.skip("no /proc here")
    assert parents.get(agent_login.os.getpid()) == agent_login.os.getppid()

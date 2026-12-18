from unittest.mock import MagicMock

import pytest

from fal.dev.cli import agent as cli_agent
from fal.dev.errors import DevError


class FakeAgent:
    def __init__(self, states):
        self.states = list(states)
        self.calls = []

    def call(self, action, payload=None, timeout=90):
        self.calls.append(action)
        state = self.states.pop(0) if self.states else "connected"
        return 200, {"state": state, "url": "https://example.test/authorize"}


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    monkeypatch.setattr(cli_agent.time, "sleep", lambda s: None)


def test_the_wait_keeps_polling_through_verifying_until_connected():
    agent = FakeAgent(["verifying", "signed_in", "connected"])

    info = cli_agent._wait_connected(agent, {"state": "verifying"})

    assert info["state"] == "connected"
    assert agent.calls == ["state"] * 3


def test_the_wait_fails_when_remote_control_never_connects(monkeypatch):
    clock = iter(range(0, 10_000, 40))
    stub = type(
        "T",
        (),
        {
            "time": staticmethod(lambda: next(clock)),
            "sleep": staticmethod(lambda s: None),
        },
    )
    monkeypatch.setattr(cli_agent, "time", stub)
    agent = FakeAgent(["signed_in"] * 100)

    with pytest.raises(DevError, match="signed_in and not listed"):
        cli_agent._wait_connected(agent, {"state": "signed_in"})


def test_the_wait_does_not_report_a_rejected_code_as_success():
    agent = FakeAgent(["waiting_for_code"])

    with pytest.raises(DevError, match="waiting_for_code"):
        cli_agent._wait_connected(agent, {"state": "verifying"})


def test_the_wait_stops_on_an_error():
    agent = FakeAgent(["error"])

    with pytest.raises(DevError):
        cli_agent._wait_connected(agent, {"state": "verifying"})


def test_interrupting_the_code_prompt_cancels_the_sign_in(monkeypatch):
    class Args:
        status = False
        force = True
        json = False
        agent = "claude"

    class Box:
        def require_runner(self, armed=True):
            return "runner-1"

    agent = FakeAgent(["signed_out", "waiting_for_code"])
    agent_cls = lambda box, name: agent  # noqa: E731
    monkeypatch.setattr(cli_agent, "AgentBox", agent_cls)
    monkeypatch.setattr(cli_agent, "get_box", lambda args: Box())
    monkeypatch.setattr(
        cli_agent,
        "err_console",
        lambda args: type("E", (), {"print": lambda *a, **k: None})(),
    )
    monkeypatch.setattr(
        "builtins.input", lambda *a: (_ for _ in ()).throw(KeyboardInterrupt)
    )
    monkeypatch.setattr("builtins.print", lambda *a, **k: None)

    with pytest.raises(KeyboardInterrupt):
        cli_agent.cmd_login(Args())

    assert agent.calls[-1] == "cancel"


def test_a_malformed_code_is_asked_for_again():
    agent = FakeAgent(["waiting_for_code", "verifying", "connected"])
    said = []
    err = type("E", (), {"print": lambda self, m, **k: said.append(m)})()
    codes = iter(["half-a-code", "full#code"])

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("builtins.input", lambda *a: next(codes))
        info = cli_agent._ask_for_code(agent, err)

    assert info["state"] == "connected"
    assert agent.calls == ["code", "code", "state"]
    assert [m for m in said if "Paste" not in m] == ["That code was not accepted."]


@pytest.mark.parametrize("status", [True, False])
def test_a_stopped_box_is_reported_without_waking_it(monkeypatch, status):
    class Args:
        force = False
        json = True
        agent = "claude"

    Args.status = status
    seen = []

    class Box:
        def require_runner(self, armed=True):
            seen.append(armed)
            raise DevError("box demo is stopped")

    agent = FakeAgent([])
    monkeypatch.setattr(cli_agent, "AgentBox", lambda box, name: agent)
    monkeypatch.setattr(cli_agent, "get_box", lambda args: Box())
    monkeypatch.setattr(cli_agent, "err_console", lambda args: None)

    with pytest.raises(DevError, match="stopped"):
        cli_agent.cmd_login(Args())

    assert agent.calls == []
    # A sign-in refuses an unarmed box, which would be reaped mid sign-in;
    # --status only reads, so it accepts one.
    assert seen == [not status]


def test_a_team_box_woken_at_min_concurrency_0_gets_its_token(monkeypatch):
    from fal.dev import agent as agent_module

    class Response:
        def __init__(self, status):
            self.status_code = status
            self.content = b'{"state": "signed_out"}'

    statuses = [403, 200]
    monkeypatch.setattr(agent_module, "post_json", lambda *a: Response(statuses.pop(0)))
    monkeypatch.setattr(agent_module, "read_token", lambda box, runner: "tok")
    monkeypatch.setattr(agent_module, "_owner", lambda box: "me")
    box = MagicMock(app="sandbox-demo")
    box.auth_headers.return_value = {}

    status, info = agent_module.AgentBox(box, "claude").call("state")

    assert (status, info["state"]) == (200, "signed_out")
    box.require_runner.assert_called_once_with(armed=False)


class ScriptedAgent:
    def __init__(self, answers):
        self.answers = list(answers)
        self.calls = []
        self.payloads = []

    def call(self, action, payload=None, timeout=90):
        self.calls.append(action)
        self.payloads.append(payload)
        return 200, self.answers.pop(0)


class LoginArgs:
    status = False
    force = False
    json = False
    agent = "claude"


def test_a_failed_last_sign_in_does_not_block_the_next(monkeypatch):
    said = []
    agent = ScriptedAgent(
        [
            {"state": "error", "message": "Claude did not accept the code."},
            {"state": "waiting_for_code", "url": "https://example.test/a"},
            {"state": "connected", "link": "https://claude.ai/code"},
        ]
    )
    monkeypatch.setattr(cli_agent, "AgentBox", lambda box, name: agent)
    monkeypatch.setattr(cli_agent, "get_box", lambda args: MagicMock())
    err = type("E", (), {"print": lambda self, m, **k: said.append(m)})()
    monkeypatch.setattr(cli_agent, "err_console", lambda args: err)
    monkeypatch.setattr("builtins.input", lambda *a: "code")
    monkeypatch.setattr("builtins.print", lambda *a, **k: None)

    cli_agent.cmd_login(LoginArgs())

    assert agent.calls == ["state", "start", "code"]
    assert any("did not accept" in m for m in said)


def test_an_empty_or_spaced_code_is_asked_for_again_not_sent_empty():
    agent = ScriptedAgent([{"state": "signed_in"}])
    err = type("E", (), {"print": lambda self, m, **k: None})()
    codes = iter(["", "ab cd\n"])

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("builtins.input", lambda *a: next(codes))
        info = cli_agent._ask_for_code(agent, err)

    assert info["state"] == "signed_in"
    assert agent.payloads == [{"code": "abcd"}]


def _login(monkeypatch, agent):
    monkeypatch.setattr(cli_agent, "AgentBox", lambda box, name: agent)
    monkeypatch.setattr(cli_agent, "get_box", lambda args: MagicMock())
    err = type("E", (), {"print": lambda self, m, **k: None})()
    monkeypatch.setattr(cli_agent, "err_console", lambda args: err)
    monkeypatch.setattr("builtins.input", lambda *a: "code")


def test_a_slow_start_is_polled_until_the_link_appears(monkeypatch, capsys):
    agent = ScriptedAgent(
        [
            {"state": "signed_out"},
            {"state": "starting", "url": None},
            {"state": "starting", "url": None},
            {"state": "waiting_for_code", "url": "https://example.test/a"},
            {"state": "connected", "link": "https://claude.ai/code"},
        ]
    )
    _login(monkeypatch, agent)

    cli_agent.cmd_login(LoginArgs())

    assert agent.calls == ["state", "start", "state", "state", "code"]
    assert "https://example.test/a" in capsys.readouterr().out


def test_a_sign_in_that_never_prints_a_link_fails_clearly(monkeypatch):
    clock = iter(range(0, 10_000, 40))
    stub = type(
        "T",
        (),
        {
            "time": staticmethod(lambda: next(clock)),
            "sleep": staticmethod(lambda s: None),
        },
    )
    monkeypatch.setattr(cli_agent, "time", stub)
    agent = ScriptedAgent([{"state": "signed_out"}] + [{"state": "starting"}] * 100)
    _login(monkeypatch, agent)

    with pytest.raises(DevError, match=r"no sign-in link.*starting"):
        cli_agent.cmd_login(LoginArgs())

    assert "code" not in agent.calls
    assert agent.calls[-1] == "cancel"


def test_ctrl_c_while_waiting_for_the_link_cancels_the_login(monkeypatch):
    class Interrupting(ScriptedAgent):
        def call(self, action, payload=None, timeout=90):
            if action == "state" and "start" in self.calls:
                self.calls.append(action)
                raise KeyboardInterrupt
            return super().call(action, payload, timeout)

    agent = Interrupting(
        [{"state": "signed_out"}, {"state": "starting"}, {"state": "signed_out"}]
    )
    _login(monkeypatch, agent)

    with pytest.raises(KeyboardInterrupt):
        cli_agent.cmd_login(LoginArgs())

    assert agent.calls == ["state", "start", "state", "cancel"]


def test_a_failed_start_does_not_cancel_the_box_wide_session(monkeypatch):
    class Failing(ScriptedAgent):
        def call(self, action, payload=None, timeout=90):
            if action == "start":
                self.calls.append(action)
                return 503, {"error": "bad gateway"}
            return super().call(action, payload, timeout)

    agent = Failing([{"state": "signed_out"}])
    _login(monkeypatch, agent)

    with pytest.raises(DevError, match="bad gateway"):
        cli_agent.cmd_login(LoginArgs())

    assert agent.calls == ["state", "start"]


def test_a_code_rejected_after_verifying_is_asked_for_again():
    agent = ScriptedAgent(
        [
            {"state": "verifying"},
            {"state": "waiting_for_code", "message": "Invalid code."},
            {"state": "signed_in"},
        ]
    )
    said = []
    err = type("E", (), {"print": lambda self, m, **k: said.append(m)})()
    codes = iter(["first", "second"])

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("builtins.input", lambda *a: next(codes))
        info = cli_agent._ask_for_code(agent, err)

    assert info["state"] == "signed_in"
    assert agent.calls == ["code", "state", "code"]
    assert "Invalid code." in said


def _agent_box(monkeypatch, host, run_host="fal.run"):
    from fal import flags
    from fal.dev import agent as agent_module

    monkeypatch.setattr(flags, "FAL_RUN_HOST", run_host)
    monkeypatch.setattr(agent_module, "_owner", lambda box: "me")
    box = MagicMock(app="sandbox-demo", host=host)
    return agent_module.AgentBox(box, "claude")


def test_the_run_host_follows_the_host_override(monkeypatch):
    agent = _agent_box(monkeypatch, "api.eu.fal.ai")

    assert agent.base.startswith("https://eu.fal.run/me/sandbox-demo/")
    assert _agent_box(monkeypatch, None).base.startswith("https://fal.run/me/")


def test_the_default_host_keeps_the_configured_run_host(monkeypatch):
    from fal import flags

    monkeypatch.setattr(flags, "GRPC_HOST", "api.fal.dev")
    agent = _agent_box(monkeypatch, "api.fal.dev", run_host="run.fal.dev")

    assert agent.base.startswith("https://run.fal.dev/me/")


def test_a_default_port_or_scheme_does_not_count_as_a_host_override(monkeypatch):
    from fal import flags

    monkeypatch.setattr(flags, "GRPC_HOST", "api.fal.dev")
    for host in ("api.fal.dev:443", "HTTPS://API.fal.dev/"):
        agent = _agent_box(monkeypatch, host, run_host="run.fal.dev")

        assert agent.base.startswith("https://run.fal.dev/me/")


def test_ctrl_c_while_the_code_is_verifying_cancels_the_login(monkeypatch):
    class Interrupting(ScriptedAgent):
        def call(self, action, payload=None, timeout=90):
            if action == "state":
                self.calls.append(action)
                raise KeyboardInterrupt
            return super().call(action, payload, timeout)

    agent = Interrupting([{"state": "verifying"}, {"state": "signed_out"}])
    err = type("E", (), {"print": lambda self, m, **k: None})()
    monkeypatch.setattr("builtins.input", lambda *a: "code")

    with pytest.raises(KeyboardInterrupt):
        cli_agent._ask_for_code(agent, err)

    assert agent.calls == ["code", "state", "cancel"]


def test_a_failed_code_call_cancels_the_login(monkeypatch):
    class Failing(ScriptedAgent):
        def call(self, action, payload=None, timeout=90):
            if action == "code":
                self.calls.append(action)
                return 500, {"error": "boom"}
            return super().call(action, payload, timeout)

    agent = Failing([{"state": "signed_out"}])
    err = type("E", (), {"print": lambda self, m, **k: None})()
    monkeypatch.setattr("builtins.input", lambda *a: "code")

    with pytest.raises(DevError, match="boom"):
        cli_agent._ask_for_code(agent, err)

    assert agent.calls == ["code", "cancel"]


def test_a_failed_token_read_does_not_echo_the_output():
    from fal.dev import agent as agent_module

    secret = "s3cretTokenValue1234567890"
    box = MagicMock()
    box.run.return_value = (1, secret + "\n")

    with pytest.raises(DevError) as exc:
        agent_module.read_token(box, "runner-1")

    assert secret not in str(exc.value)
    assert "exit status 1" in str(exc.value)


def test_the_box_token_is_not_kept_between_invocations():
    from fal.dev import agent as agent_module

    token = "t" * 24
    box = MagicMock()
    box.run.return_value = (0, token + "\n")
    box.app = "sandbox-demo"

    assert agent_module.read_token(box, "runner-1") == token
    box.run.return_value = (0, "\n")

    with pytest.raises(DevError, match="no token yet"):
        agent_module.read_token(box, "runner-1")

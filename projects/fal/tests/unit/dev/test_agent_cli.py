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
        pass

    agent = FakeAgent(["signed_out", "waiting_for_code"])
    agent_cls = lambda box, name: agent  # noqa: E731
    monkeypatch.setattr(cli_agent, "AgentBox", agent_cls)
    monkeypatch.setattr(cli_agent, "get_box", lambda args: Box())
    monkeypatch.setattr(
        cli_agent,
        "err_console",
        lambda args: type("E", (), {"print": lambda *a: None})(),
    )
    monkeypatch.setattr(
        "builtins.input", lambda prompt: (_ for _ in ()).throw(KeyboardInterrupt)
    )
    monkeypatch.setattr("builtins.print", lambda *a, **k: None)

    with pytest.raises(KeyboardInterrupt):
        cli_agent.cmd_login(Args())

    assert agent.calls[-1] == "cancel"


def test_a_malformed_code_is_asked_for_again():
    agent = FakeAgent(["waiting_for_code", "verifying"])
    said = []
    err = type("E", (), {"print": lambda self, m: said.append(m)})()
    codes = iter(["half-a-code", "full#code"])

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("builtins.input", lambda prompt: next(codes))
        info = cli_agent._ask_for_code(agent, err)

    assert info["state"] == "verifying"
    assert agent.calls == ["code", "code"]
    assert len(said) == 1

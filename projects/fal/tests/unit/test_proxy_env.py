from __future__ import annotations

import sys
import types
from urllib.error import HTTPError, URLError

import grpc
import httpx
import pytest

from fal import _proxy, auth, sdk
from fal.dev import transport
from fal.dev.cli import parser as dev_parser
from fal.exceptions import FalServerlessException

PROXY_VARS = (
    "HTTPS_PROXY",
    "https_proxy",
    "NO_PROXY",
    "no_proxy",
    "grpc_proxy",
    "FAL_SANDBOX_CONNECT_TIMEOUT",
)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in PROXY_VARS:
        monkeypatch.delenv(name, raising=False)
    # What `fal sandbox` turns on; other commands leave gRPC's own handling alone.
    monkeypatch.setattr(_proxy, "_grpc_env_proxy", True)


def test_grpc_ignores_the_proxy_env_outside_fal_sandbox(monkeypatch):
    monkeypatch.setattr(_proxy, "_grpc_env_proxy", False)
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:8898")
    monkeypatch.setenv("NO_PROXY", "localhost,.fal.ai")
    assert _proxy.grpc_proxy_options("api.alpha.fal.ai") == []


def test_running_a_fal_sandbox_command_turns_the_grpc_proxy_on(monkeypatch):
    import argparse

    monkeypatch.setattr(_proxy, "_grpc_env_proxy", False)
    run = dev_parser._command("box", "list", "list")
    monkeypatch.setattr("fal.dev.cli.box.cmd_list", lambda args: 0)
    assert run(argparse.Namespace()) == 0
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:8898")
    assert _proxy.grpc_proxy_options("api.alpha.fal.ai") == [
        ("grpc.http_proxy", "http://127.0.0.1:8898")
    ]


def test_grpc_gets_proxy_from_uppercase_var(monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:8898")
    assert _proxy.grpc_proxy_options("api.alpha.fal.ai") == [
        ("grpc.http_proxy", "http://127.0.0.1:8898")
    ]


def test_grpc_proxy_from_lowercase_var(monkeypatch):
    monkeypatch.setenv("https_proxy", "http://p:1")
    assert _proxy.grpc_proxy_options("api.alpha.fal.ai") == [
        ("grpc.http_proxy", "http://p:1")
    ]


def test_grpc_no_proxy_without_env():
    assert _proxy.grpc_proxy_options("api.alpha.fal.ai") == []


def test_grpc_honors_no_proxy(monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://p:1")
    monkeypatch.setenv("NO_PROXY", "localhost,.fal.ai")
    assert _proxy.grpc_proxy_options("api.alpha.fal.ai") == [
        ("grpc.enable_http_proxy", 0)
    ]


def test_grpc_no_proxy_disables_lowercase_proxy(monkeypatch):
    monkeypatch.setenv("https_proxy", "http://p:1")
    monkeypatch.setenv("NO_PROXY", ".fal.ai")
    assert _proxy.grpc_proxy_options("api.alpha.fal.ai:443") == [
        ("grpc.enable_http_proxy", 0)
    ]


def test_explicit_grpc_proxy_wins(monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://p:1")
    monkeypatch.setenv("grpc_proxy", "http://other:2")
    assert _proxy.grpc_proxy_options("api.alpha.fal.ai") == []


def test_redact_hides_credentials():
    assert _proxy.redact("http://u:pw@corp:3128") == "http://***@corp:3128"
    assert _proxy.redact("http://corp:3128") == "http://corp:3128"
    assert _proxy.redact("u:pw@corp:3128") == "***@corp:3128"
    assert _proxy.redact("corp:3128") == "corp:3128"
    assert _proxy.redact("u:p#w@corp:3128") == "***@corp:3128"
    assert _proxy.redact("http://u:p/w@corp:3128") == "http://***@corp:3128"
    assert _proxy.redact("http://u:pw@corp:abc") == "http://***@corp:abc"
    assert _proxy.redact("http://u:pw@[::1]:3128") == "http://***@[::1]:3128"
    assert _proxy.redact("u:s3cr://x@corp:80") == "***@corp:80"


def test_connect_failed_names_host_and_proxy(monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://u:pw@127.0.0.1:1")
    with pytest.raises(transport.ConnectFailed) as info:
        transport.retry_connect(
            lambda: (_ for _ in ()).throw(httpx.ConnectError("refused")),
            host="fal.run",
            step="probing",
            tries=1,
        )
    message = str(info.value)
    assert "fal.run" in message
    assert "http://***@127.0.0.1:1" in message
    assert "pw" not in message
    assert "hint:" in message


def test_connect_failed_without_proxy_has_no_hint():
    with pytest.raises(transport.ConnectFailed) as info:
        transport.retry_connect(
            lambda: (_ for _ in ()).throw(httpx.ConnectError("refused")),
            host="fal.run",
            step="probing",
            tries=1,
        )
    assert "proxy" not in str(info.value)


def test_connect_timeout_env(monkeypatch):
    assert transport._connect_timeout() == 3.0
    monkeypatch.setenv("FAL_SANDBOX_CONNECT_TIMEOUT", "12.5")
    assert transport._connect_timeout() == 12.5
    monkeypatch.setenv("FAL_SANDBOX_CONNECT_TIMEOUT", "inf")
    assert transport._connect_timeout() == 3.0
    monkeypatch.setenv("FAL_SANDBOX_CONNECT_TIMEOUT", "nope")
    assert transport._connect_timeout() == 3.0


def test_unreachable_ignores_other_errors():
    assert dev_parser._unreachable(ValueError("x")) is None


def test_unreachable_wraps_httpx_connect_error(monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:1")
    request = httpx.Request("GET", "https://rest.alpha.fal.ai/x")
    err = dev_parser._unreachable(httpx.ConnectError("refused", request=request))
    assert err is not None
    assert "rest.alpha.fal.ai through proxy http://127.0.0.1:1" in str(err)
    assert dev_parser._unreachable(httpx.ReadTimeout("slow", request=request)) is None


class _Unavailable(grpc.RpcError):
    def __init__(self, code=grpc.StatusCode.UNAVAILABLE):
        self._code = code

    def code(self):
        return self._code

    def details(self):
        return "failed to connect to all addresses"


def test_unreachable_names_the_proxy_for_grpc(monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:1")
    err = dev_parser._unreachable(_Unavailable())
    assert err is not None
    assert err.title == "the proxy is not reachable"
    assert "through proxy http://127.0.0.1:1" in str(err)
    assert dev_parser._unreachable(_Unavailable(grpc.StatusCode.INTERNAL)) is None


def test_unreachable_leaves_unproxied_grpc_to_fal():
    assert dev_parser._unreachable(_Unavailable()) is None


def _account_lookup_failure() -> URLError:
    # fal.auth lets a connect failure through unwrapped, as it does for `fal deploy`.
    return URLError(ConnectionRefusedError("refused"))


def test_unreachable_wraps_the_account_lookup(monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:1")
    err = dev_parser._unreachable(_account_lookup_failure())
    assert err is not None
    assert err.title == "the proxy is not reachable"
    assert "through proxy http://127.0.0.1:1" in str(err)
    assert dev_parser._unreachable(FalServerlessException("other")) is None


def test_unreachable_leaves_http_errors_from_the_account_lookup_alone():
    error = HTTPError("https://rest.alpha.fal.ai", 401, "nope", None, None)
    assert dev_parser._unreachable(error) is None


def test_the_account_lookup_does_not_rewrite_connect_errors(monkeypatch):
    # `fal deploy`, `fal run` and `--debug` keep the original URLError.
    def refuse(*args, **kwargs):
        raise URLError(ConnectionRefusedError("refused"))

    monkeypatch.setattr("urllib.request.urlopen", refuse)
    with pytest.raises(URLError):
        auth.current_user_info({})
    with pytest.raises(URLError):
        auth._fetch_teams("token")


def test_unreachable_errors_stay_off_stdout(monkeypatch, capsys):
    # `--json` callers read stdout, so the error panel must go to stderr.
    module = types.ModuleType("fal.dev.cli._fake")

    def cmd_fail(args):
        raise _account_lookup_failure()

    module.cmd_fail = cmd_fail
    monkeypatch.setitem(sys.modules, "fal.dev.cli._fake", module)
    assert dev_parser._command("_fake", "fail")(None) == 1
    out, err = capsys.readouterr()
    assert out == ""
    assert "could not reach" in err


def test_proxy_helpers_are_imported_at_module_level():
    # fal ships to dev boxes by value; an import inside a function would run
    # against the box's installed fal, which may predate fal._proxy.
    functions = [
        sdk.FalServerlessConnection.stub.fget,
    ]
    for function in functions:
        assert "fal._proxy" not in function.__code__.co_names, function.__name__


def test_explicit_grpc_proxy_wins_over_no_proxy(monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://p:1")
    monkeypatch.setenv("NO_PROXY", ".fal.ai")
    monkeypatch.setenv("grpc_proxy", "http://other:2")
    assert _proxy.grpc_proxy_options("api.alpha.fal.ai") == []


def test_unreachable_grpc_error_names_the_commands_host(monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("NO_PROXY", "api.alpha.fal.ai")
    err = dev_parser._unreachable(_Unavailable(), "api.custom.example:443")
    assert err is not None
    assert "could not reach api.custom.example through proxy" in str(err)

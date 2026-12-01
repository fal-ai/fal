import sys
from unittest.mock import MagicMock, patch

import pytest

import fal
from fal import App, endpoint
from fal.api import (
    FalServerlessError,
    IsolatedFunction,
    Options,
    UserFunctionException,
)
from fal.api.api import FalServerlessHost, _check_python_version_match
from fal.api.run import run as run_api


def _func():
    pass


def test_spawn_rejects_public_auth_before_starting_worker():
    host = FalServerlessHost(credentials=MagicMock())
    with pytest.raises(ValueError, match="require private or shared authentication"):
        host.spawn(_func, Options(), (), {}, application_auth_mode="public")


def test_spawn_preserves_app_shared_auth():
    class SharedApp(App):
        app_auth = "shared"

        @endpoint("/")
        def echo(self):
            return "ok"

    with patch("concurrent.futures.ThreadPoolExecutor.submit") as submit:
        SharedApp.spawn()

    assert submit.call_args.kwargs["application_auth_mode"] == "shared"


def test_check_python_version_match_exempts_entrypoint(monkeypatch):
    # No callable is serialized (entrypoint mode, no setup_function) -> no check.
    monkeypatch.setattr(
        "isolate.backends.common.active_python", lambda: "3.11", raising=True
    )
    _check_python_version_match([None], "3.12")  # must not raise


def test_check_python_version_match_noop_when_target_is_none(monkeypatch):
    # target resolved server-side -> nothing to compare against.
    monkeypatch.setattr(
        "isolate.backends.common.active_python", lambda: "3.11", raising=True
    )
    _check_python_version_match([_func], None)  # must not raise


def test_check_python_version_match_allows_same_minor(monkeypatch):
    monkeypatch.setattr(
        "isolate.backends.common.active_python", lambda: "3.11", raising=True
    )
    # patch-level differences don't change the bytecode magic.
    _check_python_version_match([_func], "3.11")  # must not raise


def test_check_python_version_match_raises_on_minor_mismatch(monkeypatch):
    monkeypatch.setattr(
        "isolate.backends.common.active_python", lambda: "3.11", raising=True
    )
    with pytest.raises(FalServerlessError) as exc_info:
        _check_python_version_match([_func], "3.12")

    msg = str(exc_info.value)
    assert "3.11" in msg
    assert "3.12" in msg


def test_check_python_version_match_checks_setup_function_in_entrypoint(monkeypatch):
    # Entrypoint mode (func is None) but a setup_function is still pickled
    # and shipped -> the mismatch must still be caught.
    monkeypatch.setattr(
        "isolate.backends.common.active_python", lambda: "3.11", raising=True
    )
    with pytest.raises(FalServerlessError):
        _check_python_version_match([None, _func], "3.12")


class _FakeHost:
    pass


def test_run_reraises_synthetic_remote_exception_for_deserialization_error():
    remote_error = type(
        "RemoteOnlyError",
        (Exception,),
        {"__module__": "builtins"},
    )("remote message")
    user_error = UserFunctionException("Uncaught user function exception")
    user_error.__cause__ = remote_error

    host = MagicMock()
    host.run.side_effect = user_error
    iso = IsolatedFunction(
        host=host,
        raw_func=lambda: None,
        options=Options(),
    )

    with pytest.raises(Exception) as exc_info:
        run_api(iso)

    assert type(exc_info.value).__name__ == "RemoteOnlyError"
    assert str(exc_info.value) == "remote message"
    assert not isinstance(exc_info.value, UserFunctionException)
    assert exc_info.value.__cause__ is None


def test_options_get_exposed_port_prefers_configured_port_for_serve_true():
    options = Options(gateway={"serve": True, "exposed_port": 3000})

    assert options.get_exposed_port() == 3000


def test_options_get_metrics_port_defaults_for_served_apps():
    assert Options().get_metrics_port() is None
    assert Options(gateway={"serve": True}).get_metrics_port() == 9090
    assert Options(gateway={"exposed_port": 8080}).get_metrics_port() == 9090
    assert (
        Options(
            environment={
                "kind": "container",
                "image": {"use_isolate": True},
            },
            gateway={"exposed_port": 8080},
        ).get_metrics_port()
        == 9090
    )
    assert (
        Options(
            environment={
                "kind": "container",
                "image": {"use_isolate": False},
            },
            gateway={"exposed_port": 8080},
        ).get_metrics_port()
        is None
    )
    assert (
        Options(host={"metrics_port": 3001}, gateway={"serve": True}).get_metrics_port()
        == 3001
    )
    assert (
        Options(
            environment={
                "kind": "container",
                "image": {"use_isolate": False},
            },
            host={"metrics_port": 3001},
            gateway={"exposed_port": 8080},
        ).get_metrics_port()
        == 3001
    )


def test_run_local_with_entrypoint_resolves_user_symbol(monkeypatch):
    sentinel = MagicMock(name="user_module.UserApp.run_local")
    sentinel.return_value = "ran"

    fake_module = MagicMock()
    fake_module.UserApp.run_local = sentinel

    import importlib

    def fake_import_module(name):
        assert name == "user_module"
        return fake_module

    monkeypatch.setattr(importlib, "import_module", fake_import_module)

    iso = IsolatedFunction(
        host=_FakeHost(),
        options=Options(),
        entrypoint="user_module:UserApp",
    )

    result = run_api(iso, args=("a",), kwargs={"k": 1}, local=True)

    assert result == "ran"
    sentinel.assert_called_once_with("a", k=1)


def test_run_local_without_entrypoint_uses_raw_func():
    iso = IsolatedFunction(
        host=_FakeHost(),
        raw_func=lambda *a, **k: ("local", a, k),
        options=Options(),
    )

    assert run_api(iso, args=(1,), kwargs={"x": 2}, local=True) == (
        "local",
        (1,),
        {"x": 2},
    )


def test_run_local_with_app_files_configures_runtime_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def run():
        return "local"

    iso = IsolatedFunction(
        host=_FakeHost(),
        raw_func=run,
        options=Options(
            host={"app_files": ["assets"], "app_files_context_dir": "."},
        ),
    )

    with patch("fal.api.api.include_app_files_path") as include_app_files_path:
        assert run_api(iso, local=True) == "local"

    include_app_files_path.assert_called_once_with(".")


def test_run_local_container_config_includes_cwd_on_sys_path(monkeypatch):
    monkeypatch.setattr(sys, "path", [path for path in sys.path if path != ""])

    iso = IsolatedFunction(
        host=_FakeHost(),
        raw_func=lambda: "local",
        options=Options(environment={"kind": "container"}),
    )

    assert run_api(iso, local=True) == "local"
    assert sys.path[0] == ""


def test_run_local_forwards_exposed_ports_to_entrypoint_app(monkeypatch):
    sentinel = MagicMock(name="user_module.UserApp.run_local")
    sentinel.return_value = "ran"

    class UserApp(App):
        @endpoint("/")
        def run(self):
            return "ok"

    UserApp.run_local = sentinel

    fake_module = MagicMock()
    fake_module.UserApp = UserApp

    import importlib

    def fake_import_module(name):
        assert name == "user_module"
        return fake_module

    monkeypatch.setattr(importlib, "import_module", fake_import_module)

    iso = IsolatedFunction(
        host=_FakeHost(),
        options=Options(),
        entrypoint="user_module:UserApp",
    )

    result = run_api(
        iso,
        args=("a",),
        kwargs={"k": 1},
        local=True,
        exposed_port=3000,
        exposed_metrics_port=3001,
    )

    assert result == "ran"
    sentinel.assert_called_once_with(
        "a",
        k=1,
        exposed_port=3000,
        exposed_metrics_port=3001,
    )


def test_run_local_entrypoint_app_uses_target_metrics_port(monkeypatch):
    sentinel = MagicMock(name="user_module.UserApp.run_local")
    sentinel.return_value = "ran"

    class UserApp(App):
        metrics_port = 9100

        @endpoint("/")
        def run(self):
            return "ok"

    UserApp.run_local = sentinel

    fake_module = MagicMock()
    fake_module.UserApp = UserApp

    import importlib

    def fake_import_module(name):
        assert name == "user_module"
        return fake_module

    monkeypatch.setattr(importlib, "import_module", fake_import_module)

    iso = IsolatedFunction(
        host=_FakeHost(),
        options=Options(gateway={"exposed_port": 8080}),
        entrypoint="user_module:UserApp",
    )

    result = run_api(iso, local=True)

    assert result == "ran"
    sentinel.assert_called_once_with()


def test_run_local_entrypoint_app_uses_target_metrics_port_with_outer_port(
    monkeypatch,
):
    sentinel = MagicMock(name="user_module.UserApp.run_local")
    sentinel.return_value = "ran"

    class UserApp(App):
        metrics_port = 9100

        @endpoint("/")
        def run(self):
            return "ok"

    UserApp.run_local = sentinel

    fake_module = MagicMock()
    fake_module.UserApp = UserApp

    import importlib

    def fake_import_module(name):
        assert name == "user_module"
        return fake_module

    monkeypatch.setattr(importlib, "import_module", fake_import_module)

    iso = IsolatedFunction(
        host=_FakeHost(),
        options=Options(gateway={"exposed_port": 8080}),
        entrypoint="user_module:UserApp",
    )

    result = run_api(iso, local=True)

    assert result == "ran"
    sentinel.assert_called_once_with()


def test_run_local_rejects_exposed_ports_for_plain_function():
    iso = IsolatedFunction(
        host=_FakeHost(),
        raw_func=lambda: "local",
        options=Options(),
    )

    with pytest.raises(FalServerlessError, match="Local exposed port options"):
        run_api(iso, local=True, exposed_port=3000)


def test_run_local_forwards_exposed_ports_to_served_function(monkeypatch):
    from fal.api.api import ServeWrapper

    called_port: int | None = None
    called_metrics_port: int | None = None

    async def fake_serve(
        self,
        *,
        port: int = 8080,
        metrics_port: int = 9090,
    ):
        nonlocal called_port, called_metrics_port
        called_port = port
        called_metrics_port = metrics_port

    monkeypatch.setattr(ServeWrapper, "serve", fake_serve)

    iso = IsolatedFunction(
        host=_FakeHost(),
        raw_func=lambda: "local",
        options=Options(gateway={"serve": True}),
    )

    run_api(iso, local=True, exposed_port=3000, exposed_metrics_port=3001)

    assert called_port == 3000
    assert called_metrics_port == 3001


def test_run_local_forwards_configured_metrics_port_to_served_function(monkeypatch):
    from fal.api.api import ServeWrapper

    called_metrics_port: int | None = None

    async def fake_serve(
        self,
        *,
        port: int = 8080,
        metrics_port: int = 9090,
    ):
        nonlocal called_metrics_port
        called_metrics_port = metrics_port

    monkeypatch.setattr(ServeWrapper, "serve", fake_serve)

    iso = IsolatedFunction(
        host=_FakeHost(),
        raw_func=lambda: "local",
        options=Options(host={"metrics_port": 3001}, gateway={"serve": True}),
    )

    run_api(iso, local=True)

    assert called_metrics_port == 3001


def test_run_local_forwards_exposed_ports_to_entrypoint_served_function(monkeypatch):
    from fal.api.api import ServeWrapper

    called_port: int | None = None
    called_metrics_port: int | None = None

    async def fake_serve(
        self,
        *,
        port: int = 8080,
        metrics_port: int = 9090,
    ):
        nonlocal called_port, called_metrics_port
        called_port = port
        called_metrics_port = metrics_port

    monkeypatch.setattr(ServeWrapper, "serve", fake_serve)

    served_function = IsolatedFunction(
        host=_FakeHost(),
        raw_func=lambda: "local",
        options=Options(gateway={"serve": True}),
    )
    fake_module = MagicMock()
    fake_module.served_function = served_function

    import importlib

    def fake_import_module(name):
        assert name == "user_module"
        return fake_module

    monkeypatch.setattr(importlib, "import_module", fake_import_module)

    iso = IsolatedFunction(
        host=_FakeHost(),
        options=Options(gateway={"exposed_port": 8080}),
        entrypoint="user_module:served_function",
    )

    run_api(iso, local=True, exposed_port=3000, exposed_metrics_port=3001)

    assert called_port == 3000
    assert called_metrics_port == 3001


def test_run_local_entrypoint_served_function_uses_target_port(monkeypatch):
    from fal.api.api import ServeWrapper

    called_ports: list[int] = []

    async def fake_serve(
        self,
        *,
        port: int = 8080,
        metrics_port: int = 9090,
    ):
        called_ports.append(port)

    monkeypatch.setattr(ServeWrapper, "serve", fake_serve)

    served_function = IsolatedFunction(
        host=_FakeHost(),
        raw_func=lambda: "local",
        options=Options(gateway={"serve": True, "exposed_port": 9000}),
    )
    fake_module = MagicMock()
    fake_module.served_function = served_function

    import importlib

    def fake_import_module(name):
        assert name == "user_module"
        return fake_module

    monkeypatch.setattr(importlib, "import_module", fake_import_module)

    iso = IsolatedFunction(
        host=_FakeHost(),
        options=Options(gateway={"exposed_port": 8080}),
        entrypoint="user_module:served_function",
    )

    run_api(iso, local=True)

    assert called_ports == [9000]


def test_run_local_entrypoint_served_function_uses_target_metrics_port_config(
    monkeypatch,
):
    from fal.api.api import ServeWrapper

    called_metrics_ports: list[int] = []

    async def fake_serve(
        self,
        *,
        port: int = 8080,
        metrics_port: int = 9090,
    ):
        called_metrics_ports.append(metrics_port)

    monkeypatch.setattr(ServeWrapper, "serve", fake_serve)

    served_function = IsolatedFunction(
        host=_FakeHost(),
        raw_func=lambda: "local",
        options=Options(host={"metrics_port": 9100}, gateway={"serve": True}),
    )
    fake_module = MagicMock()
    fake_module.served_function = served_function

    import importlib

    def fake_import_module(name):
        assert name == "user_module"
        return fake_module

    monkeypatch.setattr(importlib, "import_module", fake_import_module)

    iso = IsolatedFunction(
        host=_FakeHost(),
        options=Options(gateway={"exposed_port": 8080}),
        entrypoint="user_module:served_function",
    )

    run_api(iso, local=True)

    assert called_metrics_ports == [9100]


def test_run_local_entrypoint_served_function_uses_target_metrics_with_outer_port(
    monkeypatch,
):
    from fal.api.api import ServeWrapper

    called_ports: list[int] = []
    called_metrics_ports: list[int] = []

    async def fake_serve(
        self,
        *,
        port: int = 8080,
        metrics_port: int = 9090,
    ):
        called_ports.append(port)
        called_metrics_ports.append(metrics_port)

    monkeypatch.setattr(ServeWrapper, "serve", fake_serve)

    served_function = IsolatedFunction(
        host=_FakeHost(),
        raw_func=lambda: "local",
        options=Options(host={"metrics_port": 9100}, gateway={"serve": True}),
    )
    fake_module = MagicMock()
    fake_module.served_function = served_function

    import importlib

    def fake_import_module(name):
        assert name == "user_module"
        return fake_module

    monkeypatch.setattr(importlib, "import_module", fake_import_module)

    iso = IsolatedFunction(
        host=_FakeHost(),
        options=Options(gateway={"exposed_port": 8080}),
        entrypoint="user_module:served_function",
    )

    run_api(iso, local=True)

    assert called_ports == [8080]
    assert called_metrics_ports == [9100]


def test_run_local_entrypoint_served_function_uses_target_metrics_port(
    monkeypatch,
):
    from fal.api.api import ServeWrapper

    called_metrics_ports: list[int] = []

    async def fake_serve(
        self,
        *,
        port: int = 8080,
        metrics_port: int = 9090,
    ):
        called_metrics_ports.append(metrics_port)

    monkeypatch.setattr(ServeWrapper, "serve", fake_serve)

    served_function = IsolatedFunction(
        host=_FakeHost(),
        raw_func=lambda: "local",
        options=Options(host={"metrics_port": 9100}, gateway={"serve": True}),
    )
    fake_module = MagicMock()
    fake_module.served_function = served_function

    import importlib

    def fake_import_module(name):
        assert name == "user_module"
        return fake_module

    monkeypatch.setattr(importlib, "import_module", fake_import_module)

    iso = IsolatedFunction(
        host=_FakeHost(),
        options=Options(host={"metrics_port": 3001}, gateway={"exposed_port": 8080}),
        entrypoint="user_module:served_function",
    )

    run_api(iso, local=True)

    assert called_metrics_ports == [9100]


def test_run_local_entrypoint_served_function_uses_target_port_with_outer_port(
    monkeypatch,
):
    from fal.api.api import ServeWrapper

    called_ports: list[int] = []

    async def fake_serve(
        self,
        *,
        port: int = 8080,
        metrics_port: int = 9090,
    ):
        called_ports.append(port)

    monkeypatch.setattr(ServeWrapper, "serve", fake_serve)

    served_function = IsolatedFunction(
        host=_FakeHost(),
        raw_func=lambda: "local",
        options=Options(gateway={"serve": True, "exposed_port": 9000}),
    )
    fake_module = MagicMock()
    fake_module.served_function = served_function

    import importlib

    def fake_import_module(name):
        assert name == "user_module"
        return fake_module

    monkeypatch.setattr(importlib, "import_module", fake_import_module)

    iso = IsolatedFunction(
        host=_FakeHost(),
        options=Options(gateway={"exposed_port": 8080}),
        entrypoint="user_module:served_function",
    )

    run_api(iso, local=True)

    assert called_ports == [9000]


def test_run_local_exposed_port_override_does_not_mutate_options(monkeypatch):
    from fal.api.api import ServeWrapper

    called_ports: list[int] = []

    async def fake_serve(
        self,
        *,
        port: int = 8080,
        metrics_port: int = 9090,
    ):
        called_ports.append(port)

    monkeypatch.setattr(ServeWrapper, "serve", fake_serve)

    iso = IsolatedFunction(
        host=_FakeHost(),
        raw_func=lambda: "local",
        options=Options(gateway={"serve": True}),
    )

    run_api(iso, local=True, exposed_port=3000)
    run_api(iso, local=True)

    assert called_ports == [3000, 8080]
    assert iso.options.gateway == {"serve": True}


def test_on_changes():
    def fastapi_in(op: Options):
        return any("fastapi" in req for req in op.environment["requirements"])

    @fal.function(
        requirements=["pyjokes"],
        serve=True,
        keep_alive=10,
        machine_type="M",
        max_concurrency=8,
    )
    def served(name: str):
        return f"Hello {name}"

    op = served.options
    assert fastapi_in(op), "fastapi not in served environment"
    assert op.gateway["serve"], "serve not in served gateway"
    assert op.host["max_concurrency"] == 8, "max_concurrency not in served gateway"
    assert op.host["keep_alive"] == 10, "keep_alive not in served host"
    assert op.host["machine_type"] == "M", "machine_type not in served host"

    unserved = served.on(serve=False)
    # should only change serve value
    op = unserved.options
    assert fastapi_in(op), "fastapi MUST stay after removing serve"
    assert not op.gateway["serve"], "serve STILL set in unserved gateway"
    assert op.host["max_concurrency"] == 8, "max_concurrency not in unserved gateway"
    assert op.host["keep_alive"] == 10, "keep_alive not in unserved host"
    assert op.host["machine_type"] == "M", "machine_type not in unserved host"

    local = served.on(host=fal.local)
    # should remove all host values
    op = local.options
    assert fastapi_in(op), "fastapi not in local environment"
    assert op.gateway["serve"], "serve not in local gateway"
    assert "max_concurrency" not in op.host, "max_concurrency set in local gateway"
    assert "keep_alive" not in op.host, "keep_alive set in local host"
    assert "machine_type" not in op.host, "machine_type set in local host"

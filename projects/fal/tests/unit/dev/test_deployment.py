from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock

import pytest

from fal.api import IsolatedFunction, Options
from fal.api.deploy import PreparedDeployment
from fal.cli._utils import AppData
from fal.dev.deployment import prepare_box
from fal.utils import LoadedFunction


def _prepared(*, app_name: str = "source-app") -> PreparedDeployment:
    options = Options(
        host={
            "machine_type": ["GPU-H100", "GPU-A100"],
            "num_gpus": 8,
            "secrets": ["SOURCE_SECRET"],
            "data_mounts": ["/data"],
            "volumes": {"/models": "source-models"},
            "min_concurrency": 4,
            "max_concurrency": 10,
            "setup_function": "source hook",
        },
        environment={"kind": "virtualenv", "requirements": ["torch"]},
        gateway={"serve": True, "exposed_port": 8080},
    )
    function = IsolatedFunction(host=Mock(), raw_func=lambda: None, options=options)
    return PreparedDeployment(
        host=function.host,
        loaded=LoadedFunction(function, app_name, "public", "source", "Source"),
        app_data=AppData(name=app_name, auth="public", annotations={"source": "yes"}),
        display_name="Source",
    )


def test_prepare_sdk_workspace_replaces_target_and_isolates_runtime(monkeypatch):
    source = _prepared()
    original_options = deepcopy(source.loaded.function.options)
    loader = Mock(return_value=source)
    monkeypatch.setattr("fal.api.deploy.prepare_deployment", loader)

    prepared = prepare_box(
        Mock(),
        app="source",
        dockerfile=None,
        name="devbox-work",
        serve=False,
        owner="troy",
        machine_type="GPU-A100",
        num_gpus=2,
    )

    assert loader.call_args.args[1] == "source"
    assert prepared.loaded.app_name == "devbox-work"
    assert prepared.loaded.app_auth == "private"
    assert prepared.app_data.name == "devbox-work"
    assert prepared.app_data.auth == "private"
    assert prepared.app_data.annotations == {
        "devbox_owner": "troy",
        "requested_app_type": "sandbox",
    }
    assert prepared.app_data.reset_scale is True
    assert prepared.loaded.function is not source.loaded.function
    assert prepared.loaded.function.func is not source.loaded.function.func
    assert prepared.loaded.source_code is None
    assert prepared.loaded.function.options.environment == original_options.environment
    assert prepared.loaded.function.options.host["machine_type"] == "GPU-A100"
    assert prepared.loaded.function.options.host["num_gpus"] == 2
    assert prepared.loaded.function.options.host["min_concurrency"] == 0
    assert prepared.loaded.function.options.host["max_concurrency"] == 1
    assert prepared.loaded.function.options.host["secrets"] == []
    assert "data_mounts" not in prepared.loaded.function.options.host
    assert "volumes" not in prepared.loaded.function.options.host
    assert "setup_function" not in prepared.loaded.function.options.host
    assert source.loaded.function.options == original_options


def test_prepare_sdk_serve_keeps_source_target(monkeypatch):
    source = _prepared()
    loader = Mock(return_value=source)
    monkeypatch.setattr("fal.api.deploy.prepare_deployment", loader)

    prepared = prepare_box(
        Mock(),
        app="source",
        dockerfile=None,
        name="devbox-work",
        serve=True,
        owner="troy",
        machine_type=None,
        num_gpus=None,
    )

    assert prepared.loaded.function.raw_func is source.loaded.function.raw_func
    assert prepared.loaded.function.options.host["machine_type"] == [
        "GPU-H100",
        "GPU-A100",
    ]
    assert prepared.loaded.function.options.host["setup_function"] == "source hook"


def test_prepare_served_project_can_scale_to_zero_after_request_idle(monkeypatch):
    source = _prepared()
    monkeypatch.setattr("fal.api.deploy.prepare_deployment", Mock(return_value=source))

    prepared = prepare_box(
        Mock(),
        app="source",
        dockerfile=None,
        name="devbox-work",
        serve=True,
        owner="troy",
        machine_type=None,
        num_gpus=None,
        idle_timeout=45,
    )

    host = prepared.loaded.function.options.host
    assert host["min_concurrency"] == 0
    assert host["keep_alive"] == 45 * 60


def test_prepare_dockerfile_uses_image_only_workspace_options(tmp_path, monkeypatch):
    dockerfile = tmp_path / "Dockerfile"
    dockerfile.write_text("FROM scratch\n")
    calls = []

    def workspace_options(options):
        calls.append(options)
        options.host["workspace"] = True
        return options

    monkeypatch.setattr("fal.dev.direct.workspace_options", workspace_options)
    prepared = prepare_box(
        Mock(),
        app=None,
        dockerfile=dockerfile,
        name="devbox-work",
        serve=False,
        owner="troy",
        machine_type=None,
        num_gpus=None,
    )

    assert calls == [prepared.loaded.function.options]
    assert prepared.loaded.function.func is None
    assert prepared.loaded.function.options.environment["kind"] == "container"
    assert prepared.loaded.function.options.environment["image"]["use_isolate"] is False


@pytest.mark.parametrize(
    ("app", "dockerfile"),
    [(None, None), ("source", Path("Dockerfile"))],
)
def test_prepare_box_requires_exactly_one_source(app, dockerfile):
    with pytest.raises(ValueError, match="exactly one"):
        prepare_box(
            Mock(),
            app=app,
            dockerfile=dockerfile,
            name="devbox-work",
            serve=False,
            owner="troy",
            machine_type=None,
            num_gpus=None,
        )


def test_prepare_box_rejects_serving_a_bare_dockerfile(tmp_path):
    with pytest.raises(ValueError, match="workspace mode"):
        prepare_box(
            Mock(),
            app=None,
            dockerfile=tmp_path / "Dockerfile",
            name="devbox-work",
            serve=True,
            owner="troy",
            machine_type=None,
            num_gpus=None,
        )

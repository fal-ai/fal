from __future__ import annotations

import http.client
import os
import socket
import subprocess
import time

import pytest

from fal.api import Options
from fal.dev.direct import (
    WORKSPACE_HEALTH_PATH,
    health_responder_command,
    workspace_options,
)
from fal.sdk import ApplicationHealthCheckConfig


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _wait_for_health(port: int) -> http.client.HTTPResponse:
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        try:
            connection = http.client.HTTPConnection("127.0.0.1", port, timeout=0.2)
            connection.request("GET", WORKSPACE_HEALTH_PATH)
            return connection.getresponse()
        except OSError:
            time.sleep(0.02)
    raise AssertionError("health responder did not start")


def test_workspace_options_preserves_direct_image_build_and_replaces_startup():
    original_health_check = ApplicationHealthCheckConfig(
        path="/app-health",
        start_period_seconds=10,
        timeout_seconds=5,
        failure_threshold=2,
        call_regularly=True,
    )
    options = Options(
        host={"health_check_config": original_health_check},
        environment={
            "kind": "container",
            "image": {
                "dockerfile_str": "FROM example",
                "docker_context_dir": "/project",
                "docker_files_list": ["app.py"],
                "entrypoint": ["/app/server"],
                "cmd": ["--port", "8080"],
                "use_isolate": False,
            },
        },
        gateway={"exposed_port": 8080},
    )

    workspace = workspace_options(options)

    assert workspace is not options
    assert workspace.environment["image"] is not options.environment["image"]
    assert workspace.environment["image"]["dockerfile_str"] == "FROM example"
    assert workspace.environment["image"]["docker_context_dir"] == "/project"
    assert workspace.environment["image"]["docker_files_list"] == ["app.py"]
    assert workspace.environment["image"]["entrypoint"][:2] == ["python3", "-c"]
    assert workspace.environment["image"]["cmd"] == []
    assert options.environment["image"]["entrypoint"] == ["/app/server"]
    assert options.gateway["exposed_port"] == 8080
    assert workspace.gateway["exposed_port"] != 8080
    assert workspace.host["health_check_config"] == ApplicationHealthCheckConfig(
        path=WORKSPACE_HEALTH_PATH,
        start_period_seconds=None,
        timeout_seconds=None,
        failure_threshold=None,
        call_regularly=True,
        method="GET",
    )


def test_workspace_options_uses_a_different_port_from_the_source_service():
    options = Options(
        environment={
            "kind": "container",
            "image": {"dockerfile_str": "FROM example", "use_isolate": False},
        },
        gateway={"exposed_port": 8765},
    )

    workspace = workspace_options(options)

    assert workspace.gateway["exposed_port"] == 8766
    assert workspace.environment["image"]["entrypoint"][-2] == "8766"


@pytest.mark.skipif(os.name == "nt", reason="the responder runs in the Linux image")
def test_health_responder_answers_only_health_and_stops_cleanly():
    port = _free_port()
    process = subprocess.Popen(
        health_responder_command(port),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
    )
    try:
        response = _wait_for_health(port)
        assert response.status == 200
        assert response.read() == b"ok\n"

        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=1)
        connection.request("GET", "/not-a-management-endpoint")
        assert connection.getresponse().status == 404
    finally:
        process.terminate()
        assert process.wait(timeout=5) == 0

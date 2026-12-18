"""Workspace startup for image-only Direct Server applications.

The responder intentionally requires ``python3`` and its standard library in the
image. Images without Python need a platform-mounted executable before they can
support Direct Server workspaces.
"""

from __future__ import annotations

from copy import deepcopy
from textwrap import dedent

from fal.api import Options
from fal.sdk import ApplicationHealthCheckConfig

WORKSPACE_HEALTH_PORT = 8765
WORKSPACE_HEALTH_PATH = "/_fal/workspace/health"

_HEALTH_RESPONDER = dedent(
    """\
    import signal
    import sys
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    PORT = int(sys.argv[1])
    PATH = sys.argv[2]

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != PATH:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", "3")
            self.end_headers()
            self.wfile.write(b"ok\\n")

        def log_message(self, format, *args):
            pass

    server = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    server.daemon_threads = True

    def stop(signum, frame):
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        server.serve_forever()
    finally:
        server.server_close()
    """
)


def health_responder_command(port: int = WORKSPACE_HEALTH_PORT) -> list[str]:
    """Return the shell-free command used as the workspace container entrypoint."""
    return ["python3", "-c", _HEALTH_RESPONDER, str(port), WORKSPACE_HEALTH_PATH]


def _health_port(options: Options) -> int:
    port = WORKSPACE_HEALTH_PORT
    while port == options.get_exposed_port():
        port += 1
    return port


def workspace_options(options: Options) -> Options:
    """Copy Direct Server options and replace app startup with workspace health."""
    workspace = deepcopy(options)
    image = workspace.environment.get("image")
    if workspace.environment.get("kind") != "container" or not isinstance(image, dict):
        raise ValueError("Direct Server workspace startup requires a container image.")
    if image.get("use_isolate", True) is not False:
        raise ValueError("Direct Server workspace startup requires use_isolate=False.")

    port = _health_port(options)
    image["entrypoint"] = health_responder_command(port)
    image["cmd"] = []
    workspace.gateway["exposed_port"] = port
    workspace.host["health_check_config"] = ApplicationHealthCheckConfig(
        path=WORKSPACE_HEALTH_PATH,
        start_period_seconds=None,
        timeout_seconds=None,
        failure_threshold=None,
        call_regularly=True,
        method="GET",
    )
    return workspace

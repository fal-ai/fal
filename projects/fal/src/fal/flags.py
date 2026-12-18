from __future__ import annotations

import os
import urllib.parse

from fal.config import Config


def bool_envvar(name: str):
    if name in os.environ:
        val = os.environ[name].lower().strip()
        return val != "0" and val != "false" and val != ""
    return False


def swap_api_label(host: str, replacement: str) -> str:
    """Swap the `api` label of a host for `replacement`.

    One DNS label names the service, so the REST host is the gRPC host with
    that label swapped. The label is not always the first one: an environment
    may put its own labels in front of it. A host with no `api` label is
    returned unchanged.
    """
    labels = host.split(".")
    for index, label in enumerate(labels):
        if label == "api":
            labels[index] = replacement
            return ".".join(labels)
    return host


def api_label_index(host: str) -> int:
    """Position of the `api` label in a host, or 0 when it has none."""
    labels = host.split(".")
    return labels.index("api") if "api" in labels else 0


def insert_label(host: str, label: str, index: int) -> str:
    """Insert `label` into `host` at `index`."""
    labels = host.split(".")
    labels.insert(min(index, len(labels)), label)
    return ".".join(labels)


DEBUG = bool_envvar("DEBUG")
TEST_MODE = bool_envvar("ISOLATE_TEST_MODE")
AUTH_DISABLED = bool_envvar("ISOLATE_AUTH_DISABLED")

config = Config()
config_host = config.get("host")

# Explicit host overrides (highest precedence)
_GRPC_HOST_ENV = os.getenv("FAL_GRPC_HOST")
_REST_HOST_ENV = os.getenv("FAL_REST_HOST")
_RUN_HOST_ENV = os.getenv("FAL_RUN_HOST")
_QUEUE_RUN_HOST_ENV = os.getenv("FAL_QUEUE_RUN_HOST")
_PLATFORM_URL_ENV = os.getenv("FAL_PLATFORM_URL")

# Legacy: FAL_HOST takes precedence over config.host (unless FAL_GRPC_HOST is set)
GRPC_HOST = _GRPC_HOST_ENV or os.getenv("FAL_HOST") or config_host or "api.alpha.fal.ai"

TRUSTED_GRPC_HOST_DOMAINS = ("fal.ai", "fal.run", "fal.dev")
ALLOW_UNTRUSTED_GRPC_HOST = bool_envvar("FAL_ALLOW_UNTRUSTED_GRPC_HOST")


def _is_trusted_grpc_host(host: str) -> bool:
    hostname = urllib.parse.urlsplit(f"//{host}").hostname or ""
    return any(
        hostname == domain or hostname.endswith(f".{domain}")
        for domain in TRUSTED_GRPC_HOST_DOMAINS
    )


if (
    not TEST_MODE
    and not ALLOW_UNTRUSTED_GRPC_HOST
    and not _is_trusted_grpc_host(GRPC_HOST)
):
    raise ValueError(
        f"gRPC host {GRPC_HOST!r} is not a fal host "
        f"({', '.join(TRUSTED_GRPC_HOST_DOMAINS)}). "
        "Set FAL_ALLOW_UNTRUSTED_GRPC_HOST=1 to connect to it anyway."
    )

REST_HOST = _REST_HOST_ENV or swap_api_label(GRPC_HOST, "rest")
REST_SCHEME = "http" if TEST_MODE or AUTH_DISABLED else "https"
REST_URL = f"{REST_SCHEME}://{REST_HOST}"


def run_host_for(grpc_host: str) -> str:
    """The fal.run host that serves the apps of the environment at `grpc_host`."""
    return (
        grpc_host.replace("api.", "", 1)
        .replace("alpha.", "", 1)
        .replace(".ai", ".run", 1)
    )


# fal.run / env.fal.run
FAL_RUN_HOST = _RUN_HOST_ENV or run_host_for(GRPC_HOST)

# The queue host names its service in the same position the gRPC host
# names `api`, so any environment labels in front of it stay where they are.
_SERVICE_INDEX = api_label_index(GRPC_HOST)

# The platform API (api.fal.ai/v1)
PLATFORM_URL = (
    _PLATFORM_URL_ENV or f"{REST_SCHEME}://{GRPC_HOST.replace('alpha.', '', 1)}/v1"
)

FAL_QUEUE_RUN_HOST = _QUEUE_RUN_HOST_ENV or insert_label(
    FAL_RUN_HOST, "queue", _SERVICE_INDEX
)

DONT_OPEN_LINKS = bool_envvar("FAL_DONT_OPEN_LINKS")

# Controls which URLs are printed when running/deploying apps
# Valid values: "all" (default), "playground", "none"
URL_OUTPUT = os.getenv("FAL_URL_OUTPUT", "all").lower().strip()

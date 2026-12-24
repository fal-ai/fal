"""HTTPS proxy settings from the environment, shared by REST and gRPC calls."""

from __future__ import annotations

import os


def https_proxy_for(url_or_host: str) -> str | None:
    """The proxy URL that HTTPS calls to this host go through, if any.

    Reads HTTPS_PROXY / https_proxy and honors NO_PROXY / no_proxy, the same
    way httpx and urllib do.
    """
    # Loaded on first use: importing fal.sdk should not pull in urllib.request.
    import urllib.parse  # noqa: PLC0415
    import urllib.request  # noqa: PLC0415

    host = urllib.parse.urlsplit(url_or_host).hostname or url_or_host.partition(":")[0]
    proxy = urllib.request.getproxies_environment().get("https")  # type: ignore[attr-defined]
    if not proxy or urllib.request.proxy_bypass_environment(host):  # type: ignore[attr-defined]
        return None
    return proxy


# gRPC keeps its own proxy handling for every command except `fal sandbox`, which
# turns this on: deploys and runs must not start going through a proxy that
# only HTTPS_PROXY (which gRPC ignores) names.
_grpc_env_proxy = False


def enable_grpc_env_proxy() -> None:
    """Make later gRPC channels follow HTTPS_PROXY and NO_PROXY (`fal sandbox`)."""
    global _grpc_env_proxy  # noqa: PLW0603
    _grpc_env_proxy = True


def grpc_proxy_options(target: str) -> list[tuple[str, str | int]]:
    """Channel options that send a gRPC channel to `target` through the proxy.

    gRPC only reads the lowercase https_proxy (and grpc_proxy) itself, so the
    proxy is passed as the `grpc.http_proxy` option, which also covers an
    uppercase HTTPS_PROXY. An explicit grpc_proxy variable keeps precedence.
    """
    if not _grpc_env_proxy:
        return []

    import urllib.parse  # noqa: PLC0415
    import urllib.request  # noqa: PLC0415

    host = urllib.parse.urlsplit(target).hostname or target.partition(":")[0]
    # An explicit gRPC proxy is the user's choice; gRPC honors no_grpc_proxy only.
    if os.environ.get("grpc_proxy"):
        return []
    if urllib.request.getproxies_environment().get(  # type: ignore[attr-defined]
        "https"
    ) and urllib.request.proxy_bypass_environment(host):  # type: ignore[attr-defined]
        # gRPC itself ignores NO_PROXY and would still use a lowercase https_proxy.
        return [("grpc.enable_http_proxy", 0)]
    proxy = https_proxy_for(target)
    return [("grpc.http_proxy", proxy)] if proxy else []


def redact(proxy: str) -> str:
    """The proxy URL without credentials, safe to show."""
    # Split at the last "@" rather than parse: urlsplit misses credentials with
    # an unencoded "#", "/" or "?" and raises on a bad port, and this runs while
    # reporting a connection error.
    scheme, sep, rest = proxy.partition("://")
    # A real scheme has no ":" or "@"; otherwise the "://" is in the credentials.
    if not sep or ":" in scheme or "@" in scheme:
        scheme, sep, rest = "", "", proxy
    if "@" not in rest:
        return proxy
    return f"{scheme}{sep}***@{rest.rpartition('@')[2]}"


PROXY_HINT = (
    "check that the proxy is up and allows CONNECT to the host; a custom CA "
    "needs SSL_CERT_FILE (and GRPC_DEFAULT_SSL_ROOTS_FILE_PATH for deploys)"
)


def unreachable_message(host: str, reason: object) -> str:
    """Why a connect to `host` failed, naming the proxy in use when one is set."""
    text = str(reason) or type(reason).__name__
    proxy = https_proxy_for(host)
    if not proxy:
        return f"could not reach {host}: {text}"
    return (
        f"could not reach {host} through proxy {redact(proxy)}: {text}\n"
        f"hint: {PROXY_HINT}"
    )

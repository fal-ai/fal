from http import HTTPStatus
from typing import TYPE_CHECKING, List, Optional

import httpx

from fal.exceptions.volumes import volume_error_from_reason
from fal.volumes import Volume

from .api import FalServerlessError

if TYPE_CHECKING:
    from .client import SyncServerlessClient


def create_volume(client: "SyncServerlessClient", name: str) -> str:
    # Hand-written like api/_metrics.py and cli/queue.py: the generated
    # openapi-fal-rest client predates the /volumes/ endpoint. Switch to
    # openapi_fal_rest.api.volumes.create_volume once the client is regenerated.
    volume = Volume(name)
    with _http_client(client) as http:
        response = http.post("/volumes/", json={"name": volume.name})
    if response.status_code == HTTPStatus.CREATED:
        return response.json()["name"]
    raise _error_from_response(
        response, f"create volume {volume.name!r}", volume_name=volume.name
    )


def delete_volume(client: "SyncServerlessClient", name: str) -> None:
    volume = Volume(name)
    with _http_client(client) as http:
        response = http.delete(f"/volumes/{volume.name}")
    if response.status_code != HTTPStatus.NO_CONTENT:
        raise _error_from_response(
            response, f"delete volume {volume.name!r}", volume_name=volume.name
        )


def list_volumes(client: "SyncServerlessClient") -> List[str]:
    with _http_client(client) as http:
        response = http.get("/volumes/")
    if response.status_code == HTTPStatus.OK:
        return [volume["name"] for volume in response.json()]
    raise _error_from_response(response, "list volumes")


def _http_client(client: "SyncServerlessClient") -> httpx.Client:
    rest_client = client._create_rest_client()
    return httpx.Client(
        base_url=rest_client.base_url,
        headers=rest_client.get_headers(),
        timeout=rest_client.get_timeout(),
        verify=rest_client.verify_ssl,
        follow_redirects=rest_client.follow_redirects,
    )


def _error_from_response(
    response: httpx.Response, operation: str, *, volume_name: Optional[str] = None
) -> Exception:
    try:
        body = response.json()
    except ValueError:
        body = None
    if not isinstance(body, dict):
        body = {}
    detail = body.get("detail")
    message = detail if isinstance(detail, str) else response.text
    reason = body.get("reason")
    if isinstance(reason, str):
        error = volume_error_from_reason(
            reason,
            message,
            http_status=response.status_code,
            volume_name=volume_name,
        )
        if error is not None:
            return error
    return FalServerlessError(
        f"Failed to {operation}: {response.status_code} {message}"
    )

from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest
from openapi_fal_rest.client import Client

from fal.api.deploy import User, _get_user
from fal.cli.deploy_check import _admin_requires_deploy_check

# A lock reason newer than the generated client's LockReason enum
NEW_ACCOUNT = "Add credits to start using fal at fal.ai/dashboard/billing"


def _current_user(**fields):
    body = {
        "user_id": "github|abc",
        "nickname": "octo",
        "full_name": "Octo Cat",
        "is_personal": True,
        "is_locked": True,
        "lock_reason": NEW_ACCOUNT,
        **fields,
    }
    request = httpx.Request("GET", "https://rest.example/users/current")
    return httpx.Response(200, json=body, request=request)


@pytest.fixture
def client():
    return Client(base_url="https://rest.example")


def test_get_user_reads_a_lock_reason_the_client_does_not_know(client):
    with patch("httpx.request", return_value=_current_user()):
        assert _get_user(client) == User(user_id="abc", username="octo")


@pytest.mark.parametrize(
    ("fields", "expected"),
    [({}, False), ({"deploy_check": True}, True)],
    ids=["no_flag", "flag"],
)
def test_deploy_check_reads_a_lock_reason_the_client_does_not_know(
    client, fields, expected
):
    serverless = SimpleNamespace(_create_rest_client=lambda: client)
    with patch("httpx.request", return_value=_current_user(**fields)):
        assert _admin_requires_deploy_check(serverless) is expected

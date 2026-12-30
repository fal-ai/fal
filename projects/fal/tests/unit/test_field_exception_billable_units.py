from __future__ import annotations

import pytest

import fal
from fal.exceptions import FieldException

UNSET = object()


@pytest.fixture
def isolate_agent_env(monkeypatch):
    monkeypatch.setenv("IS_ISOLATE_AGENT", "1")


def _post(billable_units):
    from fastapi.testclient import TestClient

    kwargs = {} if billable_units is UNSET else {"billable_units": billable_units}

    class FieldExceptionApp(fal.App):
        @fal.endpoint("/")
        def run(self) -> dict:
            raise FieldException(field="value", message="invalid value", **kwargs)

    client = TestClient(FieldExceptionApp()._build_app(), raise_server_exceptions=False)
    return client.post("/")


@pytest.mark.parametrize(
    "billable_units, expected",
    [
        (UNSET, "0"),
        (0, "0"),
        (0.0, "0.00000000"),
        ("0", "0.00000000"),
        (3, "3"),
        (1.5, "1.50000000"),
    ],
)
def test_field_exception_reports_billable_units(
    isolate_agent_env, billable_units, expected
):
    resp = _post(billable_units)

    assert resp.status_code == 422, resp.text
    assert resp.headers["x-fal-billable-units"] == expected


def test_field_exception_without_billable_units_sends_no_header(isolate_agent_env):
    resp = _post(None)

    assert resp.status_code == 422, resp.text
    assert "x-fal-billable-units" not in resp.headers

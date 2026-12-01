import json

import pytest

from fal.files import FalFileSystem


@pytest.fixture(autouse=True)
def isolated_fal_config(monkeypatch, tmp_path):
    # Keep the developer's ~/.fal config (default profile, team) out of the test.
    monkeypatch.setenv("FAL_CONFIG_PATH", str(tmp_path / "config.toml"))
    for env in ("FAL_KEY", "FAL_KEY_ID", "FAL_KEY_SECRET", "FAL_PROFILE"):
        monkeypatch.delenv(env, raising=False)


def test_api_key_authenticates_the_client(monkeypatch):
    monkeypatch.setenv("FAL_KEY", "env-id:env-secret")

    fs = FalFileSystem(api_key="key-id:key-secret", skip_instance_cache=True)

    assert fs._client.headers["Authorization"] == "Key key-id:key-secret"


def test_without_api_key_falls_back_to_env(monkeypatch):
    monkeypatch.setenv("FAL_KEY", "env-id:env-secret")

    fs = FalFileSystem(skip_instance_cache=True)

    assert fs._client.headers["Authorization"] == "Key env-id:env-secret"


def test_different_api_keys_get_different_cached_instances():
    fs_a = FalFileSystem(api_key="id-a:secret-a")
    fs_b = FalFileSystem(api_key="id-b:secret-b")

    assert fs_a is not fs_b
    assert FalFileSystem(api_key="id-a:secret-a") is fs_a
    assert fs_a._client.headers["Authorization"] == "Key id-a:secret-a"
    assert fs_b._client.headers["Authorization"] == "Key id-b:secret-b"


def test_malformed_api_key_raises():
    fs = FalFileSystem(api_key="no-separator", skip_instance_cache=True)

    with pytest.raises(ValueError, match="KEY_ID:KEY_SECRET"):
        fs._client


def test_empty_api_key_does_not_fall_back_to_env(monkeypatch):
    monkeypatch.setenv("FAL_KEY", "env-id:env-secret")

    with pytest.raises(ValueError, match="KEY_ID:KEY_SECRET"):
        FalFileSystem(api_key="", skip_instance_cache=True)


def test_serialization_can_omit_api_key():
    fs = FalFileSystem(
        api_key="key-id:key-secret", host="api.example.com", skip_instance_cache=True
    )

    redacted = fs.to_dict(include_password=False)
    assert "api_key" not in redacted
    assert redacted["host"] == "api.example.com"
    assert json.loads(fs.to_json(include_password=False)) == redacted
    assert fs.to_dict()["api_key"] == "key-id:key-secret"
    assert json.loads(fs.to_json())["api_key"] == "key-id:key-secret"

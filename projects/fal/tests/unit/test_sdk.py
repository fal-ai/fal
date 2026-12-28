from io import BytesIO
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError

import pytest

from fal.exceptions import FalServerlessException
from fal.sdk import (
    ApplicationHealthCheckConfig,
    FalServerlessConnection,
    FalServerlessKeyCredentials,
    MachineRequirements,
    RetryConfig,
    from_grpc,
    get_credentials,
    isolate_proto,
    validate_retry_config_dict,
)


class RecordingStub:
    def __init__(self):
        self.register_request = None
        self.run_request = None

    def RegisterApplication(self, request):
        self.register_request = request
        return iter([])

    def Run(self, request):
        self.run_request = request
        return iter([])


def test_get_credentials_returns_key_credentials_when_available():
    with patch("fal.sdk.key_credentials", return_value=("key-id", "key-secret")):
        with patch("fal.config.Config") as mock_config_class:
            mock_config_class.return_value.get_internal.return_value = None
            credentials = get_credentials()

    assert isinstance(credentials, FalServerlessKeyCredentials)
    assert credentials.key_id == "key-id"
    assert credentials.key_secret == "key-secret"


def test_get_credentials_prints_when_team_differs_from_key_owner_nickname():
    message = (
        "Ignoring explicit team config-team because key is used. "
        "The key belongs to Test User: my-nickname - usr_123."
    )
    with patch("fal.sdk.key_credentials", return_value=("key-id", "key-secret")):
        with patch(
            "fal.sdk.current_user_info",
            return_value={
                "full_name": "Test User",
                "nickname": "my-nickname",
                "user_id": "usr_123",
            },
        ):
            with patch("fal.sdk.console.print") as mock_console_print:
                credentials = get_credentials(team="config-team")

    mock_console_print.assert_called_once_with(message)
    assert isinstance(credentials, FalServerlessKeyCredentials)


def test_get_credentials_does_not_print_when_team_matches_nickname():
    with patch("fal.sdk.key_credentials", return_value=("key-id", "key-secret")):
        with patch(
            "fal.sdk.current_user_info",
            return_value={
                "full_name": "Test User",
                "nickname": "my-team",
                "user_id": "usr_123",
            },
        ):
            with patch("fal.sdk.console.print") as mock_console_print:
                credentials = get_credentials(team="my-team")

    mock_console_print.assert_not_called()
    assert isinstance(credentials, FalServerlessKeyCredentials)


def test_get_credentials_raises_when_key_owner_lookup_fails():
    with patch("fal.sdk.key_credentials", return_value=("key-id", "key-secret")):
        with patch("fal.sdk.current_user_info", side_effect=RuntimeError("boom")):
            with pytest.raises(RuntimeError, match="boom"):
                get_credentials(team="my-team")


def _user_info_http_error(code: int, body: bytes) -> FalServerlessException:
    exc = FalServerlessException("Failed to fetch user info")
    exc.__cause__ = HTTPError(
        "https://rest.alpha.fal.ai/users/current", code, "", {}, BytesIO(body)
    )
    return exc


def test_get_credentials_prints_generic_notice_when_key_cannot_read_owner():
    denied = _user_info_http_error(
        403,
        b'{"detail": "Insufficient permissions: required \'account:settings:read\'"}',
    )
    with patch("fal.sdk.key_credentials", return_value=("key-id", "key-secret")):
        with patch("fal.sdk.current_user_info", side_effect=denied):
            with patch("fal.sdk.console.print") as mock_console_print:
                credentials = get_credentials(team="my-team")

    mock_console_print.assert_called_once_with(
        "Ignoring explicit team my-team because key is used."
    )
    assert isinstance(credentials, FalServerlessKeyCredentials)


@pytest.mark.parametrize(
    "code, body",
    [
        (401, b'{"detail": "Invalid key"}'),
        (403, b'{"detail": "User is locked. Reason: unknown"}'),
    ],
)
def test_get_credentials_raises_when_owner_lookup_fails_otherwise(code, body):
    with patch("fal.sdk.key_credentials", return_value=("key-id", "key-secret")):
        with patch(
            "fal.sdk.current_user_info",
            side_effect=_user_info_http_error(code, body),
        ):
            with pytest.raises(FalServerlessException):
                get_credentials(team="my-team")


def test_get_credentials_passes_profile_to_key_credentials():
    with patch("fal.sdk.key_credentials", return_value=None) as mock_key_credentials:
        with patch("fal.config.Config") as mock_config_class:
            mock_config_class.return_value.get_internal.return_value = None
            get_credentials(profile="my-profile")

    mock_key_credentials.assert_called_once_with(profile="my-profile")


def test_connection_register_allows_no_isolate_container_without_callable():
    connection = FalServerlessConnection("api.alpha.fal.ai", MagicMock())
    stub = RecordingStub()
    connection._stub = stub  # type: ignore[assignment]
    environment = connection.define_environment(
        "container",
        image={"dockerfile_str": "FROM debian:bookworm-slim", "use_isolate": False},
    )

    list(
        connection.register(
            None,
            [environment],
            application_name="container-app",
            deployment_strategy="rolling",
        )
    )

    assert stub.register_request is not None
    assert stub.register_request.WhichOneof("callable") is None


def test_connection_register_forwards_container_image_reference():
    connection = FalServerlessConnection("api.alpha.fal.ai", MagicMock())
    stub = RecordingStub()
    connection._stub = stub  # type: ignore[assignment]
    environment = connection.define_environment(
        "container",
        image={
            "image": "ghcr.io/fal-ai/container-app:latest",
            "use_isolate": False,
        },
    )

    list(
        connection.register(
            None,
            [environment],
            application_name="container-app",
            deployment_strategy="rolling",
        )
    )

    assert stub.register_request is not None
    image = (
        stub.register_request.environments[0]
        .configuration.fields["image"]
        .struct_value.fields
    )
    assert image["image"].string_value == "ghcr.io/fal-ai/container-app:latest"
    assert image["use_isolate"].bool_value is False


def test_connection_register_forwards_health_check_method():
    connection = FalServerlessConnection("api.alpha.fal.ai", MagicMock())
    stub = RecordingStub()
    connection._stub = stub  # type: ignore[assignment]
    environment = connection.define_environment(
        "container",
        image={"dockerfile_str": "FROM debian:bookworm-slim", "use_isolate": False},
    )

    list(
        connection.register(
            None,
            [environment],
            application_name="container-app",
            deployment_strategy="rolling",
            health_check_config=ApplicationHealthCheckConfig(
                path="/health/ready",
                start_period_seconds=30,
                timeout_seconds=5,
                failure_threshold=3,
                call_regularly=True,
                method="get",
            ),
        )
    )

    assert stub.register_request is not None
    health_check_config = stub.register_request.health_check_config
    assert health_check_config.path == "/health/ready"
    assert health_check_config.method == isolate_proto.ApplicationHealthCheckConfig.GET


def test_connection_register_preserves_explicit_pure_docker_health_check_method():
    connection = FalServerlessConnection("api.alpha.fal.ai", MagicMock())
    stub = RecordingStub()
    connection._stub = stub  # type: ignore[assignment]
    environment = connection.define_environment(
        "container",
        image={"dockerfile_str": "FROM debian:bookworm-slim", "use_isolate": False},
    )

    list(
        connection.register(
            None,
            [environment],
            application_name="container-app",
            deployment_strategy="rolling",
            health_check_config=ApplicationHealthCheckConfig(
                path="/health/ready",
                start_period_seconds=30,
                timeout_seconds=5,
                failure_threshold=3,
                call_regularly=True,
                method="POST",
            ),
        )
    )

    assert stub.register_request is not None
    health_check_config = stub.register_request.health_check_config
    assert health_check_config.method == isolate_proto.ApplicationHealthCheckConfig.POST


def test_connection_register_leaves_isolate_health_check_method_unset():
    connection = FalServerlessConnection("api.alpha.fal.ai", MagicMock())
    stub = RecordingStub()
    connection._stub = stub  # type: ignore[assignment]
    environment = connection.define_environment("virtualenv")

    list(
        connection.register(
            lambda: None,
            [environment],
            application_name="function-app",
            deployment_strategy="rolling",
            health_check_config=ApplicationHealthCheckConfig(
                path="/health/ready",
                start_period_seconds=30,
                timeout_seconds=5,
                failure_threshold=3,
                call_regularly=True,
            ),
        )
    )

    assert stub.register_request is not None
    health_check_config = stub.register_request.health_check_config
    assert not health_check_config.HasField("method")


def test_connection_register_rejects_invalid_health_check_method():
    connection = FalServerlessConnection("api.alpha.fal.ai", MagicMock())
    stub = RecordingStub()
    connection._stub = stub  # type: ignore[assignment]
    environment = connection.define_environment(
        "container",
        image={"dockerfile_str": "FROM debian:bookworm-slim", "use_isolate": False},
    )

    with pytest.raises(ValueError, match='unknown enum label "TRACE"'):
        list(
            connection.register(
                None,
                [environment],
                application_name="container-app",
                deployment_strategy="rolling",
                health_check_config=ApplicationHealthCheckConfig(
                    path="/health/ready",
                    start_period_seconds=30,
                    timeout_seconds=5,
                    failure_threshold=3,
                    call_regularly=True,
                    method="TRACE",
                ),
            )
        )


def test_connection_register_rejects_isolate_container_without_callable():
    connection = FalServerlessConnection("api.alpha.fal.ai", MagicMock())
    environment = connection.define_environment(
        "container",
        image={"dockerfile_str": "FROM debian:bookworm-slim"},
    )

    with pytest.raises(ValueError, match="either function or entrypoint"):
        list(
            connection.register(
                None,
                [environment],
                application_name="container-app",
                deployment_strategy="rolling",
            )
        )


def test_connection_run_allows_no_isolate_container_without_callable():
    connection = FalServerlessConnection("api.alpha.fal.ai", MagicMock())
    stub = RecordingStub()
    connection._stub = stub  # type: ignore[assignment]
    environment = connection.define_environment(
        "container",
        image={"dockerfile_str": "FROM debian:bookworm-slim", "use_isolate": False},
    )

    list(connection.run(None, [environment]))

    assert stub.run_request is not None
    assert stub.run_request.WhichOneof("callable") is None
    assert not stub.run_request.HasField("health_check_config")


@pytest.mark.parametrize("inject_fal_key", [None, False])
def test_connection_only_sends_explicit_fal_key_opt_out(inject_fal_key):
    connection = FalServerlessConnection("api.alpha.fal.ai", MagicMock())
    stub = RecordingStub()
    connection._stub = stub  # type: ignore[assignment]
    environment = connection.define_environment("virtualenv")

    list(
        connection.register(
            None,
            [environment],
            application_name="app",
            deployment_strategy="rolling",
            entrypoint="main:app",
            inject_fal_key=inject_fal_key,
        )
    )
    list(
        connection.run(
            None, [environment], entrypoint="main:app", inject_fal_key=inject_fal_key
        )
    )

    for request in (stub.register_request, stub.run_request):
        assert request.HasField("inject_fal_key") is (inject_fal_key is False)


def test_connection_run_forwards_health_check_config():
    connection = FalServerlessConnection("api.alpha.fal.ai", MagicMock())
    stub = RecordingStub()
    connection._stub = stub  # type: ignore[assignment]
    environment = connection.define_environment("virtualenv")

    list(
        connection.run(
            lambda: None,
            [environment],
            health_check_config=ApplicationHealthCheckConfig(
                path="/ready",
                start_period_seconds=None,
                timeout_seconds=None,
                failure_threshold=None,
                call_regularly=None,
            ),
        )
    )

    assert stub.run_request is not None
    assert stub.run_request.health_check_config.path == "/ready"


def test_connection_run_rejects_isolate_container_without_callable():
    connection = FalServerlessConnection("api.alpha.fal.ai", MagicMock())
    environment = connection.define_environment(
        "container",
        image={"dockerfile_str": "FROM debian:bookworm-slim"},
    )

    with pytest.raises(ValueError, match="either function or entrypoint"):
        list(connection.run(None, [environment]))


def test_retry_config_to_dict_behaviors():
    # Test emits nested form and omits None
    cfg = RetryConfig(server_error=3, timeout=1)
    assert cfg.to_dict() == {
        "server_error": {"retries": 3},
        "timeout": {"retries": 1},
    }
    assert "connection_error" not in cfg.to_dict()

    # Test clamps negatives
    assert RetryConfig(server_error=-5).to_dict() == {"server_error": {"retries": 0}}

    # Test empty config errors: users must define at least one condition
    with pytest.raises(ValueError, match="at least one condition"):
        RetryConfig().to_dict()


def test_validate_retry_config_dict_behaviors():
    cases = [
        (
            {"bad_condition": {"retries": 1}},
            "Invalid retry_config condition",
        ),
        (
            {"server_error": 3},
            "must be an object",
        ),
        (
            {"server_error": {"retries": "3"}},
            "must be an integer",
        ),
        (
            {"server_error": {"retries": True}},
            "must be an integer",
        ),
        (
            {"server_error": {"retries": 1, "extra": 2}},
            "must be an object",
        ),
        (
            [("server_error", 1)],  # Not a dict, but a list of tuples
            "must be a mapping",
        ),
    ]
    for invalid_input, expected_msg in cases:
        with pytest.raises(ValueError, match=expected_msg):
            validate_retry_config_dict(invalid_input)

    assert validate_retry_config_dict({"server_error": {"retries": 3}}) == {
        "server_error": {"retries": 3}
    }
    assert validate_retry_config_dict({"timeout": {"retries": -2}}) == {
        "timeout": {"retries": 0}
    }


def test_register_sets_retry_config_from_dataclass():
    connection = FalServerlessConnection("api.alpha.fal.ai", MagicMock())
    stub = RecordingStub()
    connection._stub = stub  # type: ignore[assignment]
    environment = connection.define_environment(
        "container",
        image={"dockerfile_str": "FROM debian:bookworm-slim", "use_isolate": False},
    )

    list(
        connection.register(
            None,
            [environment],
            application_name="container-app",
            deployment_strategy="rolling",
            retry_config=RetryConfig(server_error=3),
        )
    )

    assert stub.register_request.retry_config == '{"server_error": {"retries": 3}}'


def test_register_sets_retry_config_from_dict():
    connection = FalServerlessConnection("api.alpha.fal.ai", MagicMock())
    stub = RecordingStub()
    connection._stub = stub  # type: ignore[assignment]
    environment = connection.define_environment(
        "container",
        image={"dockerfile_str": "FROM debian:bookworm-slim", "use_isolate": False},
    )

    list(
        connection.register(
            None,
            [environment],
            application_name="container-app",
            deployment_strategy="rolling",
            retry_config={"timeout": {"retries": 2}},
        )
    )

    assert stub.register_request.retry_config == '{"timeout": {"retries": 2}}'


def test_register_rejects_invalid_retry_config_dict():
    connection = FalServerlessConnection("api.alpha.fal.ai", MagicMock())
    stub = RecordingStub()
    connection._stub = stub  # type: ignore[assignment]
    environment = connection.define_environment(
        "container",
        image={"dockerfile_str": "FROM debian:bookworm-slim", "use_isolate": False},
    )

    with pytest.raises(ValueError, match="Invalid retry_config condition"):
        list(
            connection.register(
                None,
                [environment],
                application_name="container-app",
                deployment_strategy="rolling",
                retry_config={"bogus": {"retries": 1}},
            )
        )


def test_register_omits_retry_config_when_none():
    connection = FalServerlessConnection("api.alpha.fal.ai", MagicMock())
    stub = RecordingStub()
    connection._stub = stub  # type: ignore[assignment]
    environment = connection.define_environment(
        "container",
        image={"dockerfile_str": "FROM debian:bookworm-slim", "use_isolate": False},
    )

    list(
        connection.register(
            None,
            [environment],
            application_name="container-app",
            deployment_strategy="rolling",
        )
    )

    assert not stub.register_request.HasField("retry_config")


def test_register_omits_attach_to_deployment_when_none():
    connection = FalServerlessConnection("api.alpha.fal.ai", MagicMock())
    stub = RecordingStub()
    connection._stub = stub  # type: ignore[assignment]
    environment = connection.define_environment(
        "container",
        image={"dockerfile_str": "FROM debian:bookworm-slim", "use_isolate": False},
    )

    list(
        connection.register(
            None,
            [environment],
            application_name="container-app",
            deployment_strategy="rolling",
        )
    )

    assert not stub.register_request.HasField("attach_to_deployment")


@pytest.mark.parametrize("attach_to_deployment", [True, False])
def test_register_forwards_attach_to_deployment(attach_to_deployment):
    connection = FalServerlessConnection("api.alpha.fal.ai", MagicMock())
    stub = RecordingStub()
    connection._stub = stub  # type: ignore[assignment]
    environment = connection.define_environment(
        "container",
        image={"dockerfile_str": "FROM debian:bookworm-slim", "use_isolate": False},
    )

    list(
        connection.register(
            None,
            [environment],
            application_name="container-app",
            deployment_strategy="rolling",
            attach_to_deployment=attach_to_deployment,
        )
    )

    assert stub.register_request.attach_to_deployment is attach_to_deployment


def test_register_sends_in_place_rolling_strategy():
    connection = FalServerlessConnection("api.alpha.fal.ai", MagicMock())
    stub = RecordingStub()
    connection._stub = stub  # type: ignore[assignment]
    environment = connection.define_environment(
        "container",
        image={"dockerfile_str": "FROM debian:bookworm-slim", "use_isolate": False},
    )

    list(
        connection.register(
            None,
            [environment],
            application_name="container-app",
            deployment_strategy="rolling",
            in_place=True,
        )
    )

    assert (
        stub.register_request.deployment_strategy
        == isolate_proto.DeploymentStrategy.ROLLING_IN_PLACE
    )


def test_register_rejects_empty_retry_config():
    connection = FalServerlessConnection("api.alpha.fal.ai", MagicMock())
    stub = RecordingStub()
    connection._stub = stub  # type: ignore[assignment]
    environment = connection.define_environment(
        "container",
        image={"dockerfile_str": "FROM debian:bookworm-slim", "use_isolate": False},
    )

    with pytest.raises(ValueError, match="at least one condition"):
        list(
            connection.register(
                None,
                [environment],
                application_name="container-app",
                deployment_strategy="rolling",
                retry_config=RetryConfig(),
            )
        )


@pytest.mark.parametrize("operation", ["register", "run"])
@pytest.mark.parametrize("timeout", [None, 0, 30])
def test_connection_serializes_request_start_timeout(operation, timeout):
    connection = FalServerlessConnection("api.alpha.fal.ai", MagicMock())
    stub = RecordingStub()
    connection._stub = stub
    environment = connection.define_environment("virtualenv")
    requirements = MachineRequirements(["GPU-H100"], request_start_timeout=timeout)
    kwargs = {"deployment_strategy": "rolling"} if operation == "register" else {}

    list(
        getattr(connection, operation)(
            lambda: None,
            [environment],
            machine_requirements=requirements,
            **kwargs,
        )
    )

    request = getattr(stub, f"{operation}_request")
    request = type(request).FromString(request.SerializeToString())
    assert request.machine_requirements.HasField("request_start_timeout") == (
        timeout is not None
    )
    if timeout is not None:
        assert request.machine_requirements.request_start_timeout == timeout


@pytest.mark.parametrize("timeout", [None, 0, 30])
def test_connection_update_serializes_request_start_timeout(timeout):
    connection = FalServerlessConnection("api.alpha.fal.ai", MagicMock())
    stub = MagicMock()
    stub.UpdateApplication.return_value = isolate_proto.UpdateApplicationResult(
        alias_info=isolate_proto.AliasInfo(
            auth_mode=isolate_proto.ApplicationAuthMode.PRIVATE
        )
    )
    connection._stub = stub

    connection.update_application("queue-timeout-app", request_start_timeout=timeout)

    request = stub.UpdateApplication.call_args.args[0]
    request = type(request).FromString(request.SerializeToString())
    assert request.HasField("request_start_timeout") == (timeout is not None)
    if timeout is not None:
        assert request.request_start_timeout == timeout


@pytest.mark.parametrize(
    "message_type", [isolate_proto.ApplicationInfo, isolate_proto.AliasInfo]
)
@pytest.mark.parametrize("timeout", [None, 30])
def test_app_info_deserializes_optional_request_start_timeout(message_type, timeout):
    message = message_type(request_start_timeout=timeout)
    if message_type is isolate_proto.AliasInfo:
        message.auth_mode = isolate_proto.ApplicationAuthMode.PRIVATE

    info = from_grpc(message)

    assert info.request_start_timeout == timeout


def _container_environment(connection):
    return connection.define_environment(
        "container",
        image={"dockerfile_str": "FROM debian:bookworm-slim", "use_isolate": False},
    )


def test_connection_register_sends_volume_mounts():
    connection = FalServerlessConnection("api.alpha.fal.ai", MagicMock())
    stub = RecordingStub()
    connection._stub = stub  # type: ignore[assignment]

    list(
        connection.register(
            None,
            [_container_environment(connection)],
            application_name="volume-app",
            deployment_strategy="rolling",
            volumes={"/models": "my-models", "/cache": "shared"},
        )
    )

    assert stub.register_request is not None
    assert list(stub.register_request.volumes) == [
        isolate_proto.VolumeMount(volume_name="my-models", mount_path="/models"),
        isolate_proto.VolumeMount(volume_name="shared", mount_path="/cache"),
    ]


def test_connection_register_sends_build_only():
    connection = FalServerlessConnection("api.alpha.fal.ai", MagicMock())
    stub = RecordingStub()
    connection._stub = stub  # type: ignore[assignment]

    list(
        connection.register(
            None,
            [_container_environment(connection)],
            application_name="canary-app",
            deployment_strategy="rolling",
            build_only=True,
        )
    )

    assert stub.register_request is not None
    assert stub.register_request.build_only


def test_create_alias_sends_and_reads_a_split():
    connection = FalServerlessConnection("api.alpha.fal.ai", MagicMock())
    split = [
        isolate_proto.AliasRevision(revision="main", weight=90),
        isolate_proto.AliasRevision(revision="canary", weight=10),
    ]
    stub = MagicMock()
    stub.SetAlias.return_value = isolate_proto.SetAliasResult(
        alias_info=isolate_proto.AliasInfo(
            alias="split-app",
            revision="main",
            auth_mode=isolate_proto.ApplicationAuthMode.PRIVATE,
            revisions=split,
        )
    )
    connection._stub = stub

    info = connection.create_alias(
        "split-app", "main", None, revisions={"main": 90, "canary": 10}
    )

    request = stub.SetAlias.call_args.args[0]
    assert list(request.revisions) == split
    assert info.revisions == {"main": 90, "canary": 10}


def test_connection_run_sends_volume_mounts():
    connection = FalServerlessConnection("api.alpha.fal.ai", MagicMock())
    stub = RecordingStub()
    connection._stub = stub  # type: ignore[assignment]

    list(
        connection.run(
            None,
            [_container_environment(connection)],
            volumes={"/models": "my-models"},
        )
    )

    assert stub.run_request is not None
    assert list(stub.run_request.volumes) == [
        isolate_proto.VolumeMount(volume_name="my-models", mount_path="/models")
    ]

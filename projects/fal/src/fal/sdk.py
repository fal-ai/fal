from __future__ import annotations

import enum
from contextlib import ExitStack
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Generic,
    Iterator,
    Literal,
    Optional,
    TypedDict,
    TypeVar,
    get_args,
)
from urllib.error import HTTPError

import grpc
import isolate_proto
from isolate.server.interface import from_grpc, to_serialized_object, to_struct

from fal import flags

# Imported here, not in the function: fal ships by value, but an import inside a
# function runs against the fal installed where it is unpickled, which may be an
# older release without this module.
from fal._proxy import grpc_proxy_options
from fal._serialization import patch_pickle
from fal._tls import grpc_root_certificates
from fal.auth import UserAccess, current_user_info, key_credentials
from fal.console import console
from fal.exceptions import FalServerlessException
from fal.logging import get_logger
from fal.logging.trace import TraceContextInterceptor

if TYPE_CHECKING:
    from isolate.logs import Log

ResultT = TypeVar("ResultT")
InputT = TypeVar("InputT")
UNSET = object()

_DEFAULT_SERIALIZATION_METHOD = "cloudpickle"
FAL_SERVERLESS_DEFAULT_KEEP_ALIVE = 10
FAL_SERVERLESS_DEFAULT_MAX_MULTIPLEXING = 1
FAL_SERVERLESS_DEFAULT_MIN_CONCURRENCY = 0
FAL_SERVERLESS_DEFAULT_CONCURRENCY_BUFFER = 0
FAL_SERVERLESS_DEFAULT_CONCURRENCY_BUFFER_PERC = 0
ALIAS_AUTH_MODES = ["public", "private", "shared"]
DEPLOYMENT_STRATEGIES = ["recreate", "rolling"]

logger = get_logger(__name__)

patch_pickle()


AuthModeLiteral = Literal["public", "private", "shared"]
DeploymentStrategyLiteral = Literal["recreate", "rolling"]
RetryConditionLiteral = Literal["timeout", "server_error", "connection_error"]


class _RetriesEntry(TypedDict):
    retries: int


RetryConfigDict = Dict[RetryConditionLiteral, _RetriesEntry]


@dataclass
class RetryConfig:
    """Per-condition retry counts, e.g. RetryConfig(server_error=3, timeout=1)."""

    timeout: Optional[int] = None
    server_error: Optional[int] = None
    connection_error: Optional[int] = None

    def to_dict(self) -> RetryConfigDict:
        result: RetryConfigDict = {}
        if self.timeout is not None:
            result["timeout"] = {"retries": max(int(self.timeout), 0)}
        if self.server_error is not None:
            result["server_error"] = {"retries": max(int(self.server_error), 0)}
        if self.connection_error is not None:
            result["connection_error"] = {"retries": max(int(self.connection_error), 0)}
        if not result:
            raise ValueError("RetryConfig must have at least one condition.")
        return result


def validate_retry_config_dict(value: Any) -> RetryConfigDict:
    """Validate a RetryConfigDict.

    Raises ValueError on any invalid key, shape, or value.
    """
    if not isinstance(value, dict):
        raise ValueError(
            "retry_config must be a mapping of condition -> {retries: int}"
        )
    valid = set(get_args(RetryConditionLiteral))
    normalized: RetryConfigDict = {}
    for cond, entry in value.items():
        if cond not in valid:
            raise ValueError(
                f"Invalid retry_config condition: {cond}. "
                f"Valid conditions are: {', '.join(sorted(valid))}"
            )
        if not isinstance(entry, dict) or set(entry) != {"retries"}:
            raise ValueError(
                f"retry_config[{cond!r}] must be an object of the form "
                '{"retries": <non-negative int>}'
            )
        retries = entry["retries"]
        if not isinstance(retries, int) or isinstance(retries, bool):
            raise ValueError(f"retry_config[{cond!r}]['retries'] must be an integer")
        normalized[cond] = {"retries": max(retries, 0)}

    if not normalized:
        raise ValueError("retry_config must have at least one condition.")
    return normalized


ENVIRONMENT_SEPARATOR = "--"


def construct_alias(base_name: str, environment_name: str | None = None) -> str:
    """Construct the full alias with environment suffix.

    Examples:
    - ("my-app", None) → "my-app"
    - ("my-app", "main") → "my-app"
    - ("my-app", "staging") → "my-app--staging"
    """
    if not environment_name or environment_name == "main":
        return base_name
    return f"{base_name}{ENVIRONMENT_SEPARATOR}{environment_name}"


def deconstruct_alias(full_alias: str, environment_name: str | None = None) -> str:
    """Extract base name from full alias for display.

    Examples:
    - ("my-app--staging", "staging") → "my-app"
    - ("my-app", "main") → "my-app"
    - ("my-app", None) → "my-app"
    """
    if environment_name and environment_name != "main":
        suffix = f"{ENVIRONMENT_SEPARATOR}{environment_name}"
        if full_alias.endswith(suffix):
            return full_alias[: -len(suffix)]
    return full_alias


class ServerCredentials:
    def to_grpc(self) -> grpc.ChannelCredentials:
        raise NotImplementedError

    @property
    def base_options(self) -> dict[str, str | int]:
        import json  # noqa: PLC0415

        from isolate_proto.configuration import GRPC_OPTIONS  # noqa: PLC0415

        grpc_ops: dict[str, str | int] = dict(GRPC_OPTIONS)
        grpc_ops["grpc.enable_retries"] = 1
        grpc_ops["grpc.service_config"] = json.dumps(
            {
                "methodConfig": [
                    {
                        "name": [{}],
                        "retryPolicy": {
                            "maxAttempts": 5,
                            "initialBackoff": "0.1s",
                            "maxBackoff": "5s",
                            "backoffMultiplier": 2,
                            "retryableStatusCodes": ["UNAVAILABLE"],
                        },
                    }
                ]
            }
        )

        return grpc_ops


class LocalCredentials(ServerCredentials):
    def to_grpc(self) -> grpc.ChannelCredentials:
        return grpc.local_channel_credentials()


class RemoteCredentials(ServerCredentials):
    def to_grpc(self) -> grpc.ChannelCredentials:
        return grpc.ssl_channel_credentials(root_certificates=grpc_root_certificates())


@dataclass(repr=False)
class _GRPCMetadata(grpc.AuthMetadataPlugin):
    """Key value metadata bundle for gRPC credentials"""

    _key: str
    _value: str

    def __call__(
        self,
        context: grpc.AuthMetadataContext,
        callback: grpc.AuthMetadataPluginCallback,
    ) -> None:
        callback(((self._key, self._value),), None)

    def __repr__(self) -> str:
        return f"_GRPCMetadata(_key={self._key!r}, _value='***')"


def get_default_server_credentials() -> ServerCredentials:
    if flags.TEST_MODE:
        return LocalCredentials()
    else:
        return RemoteCredentials()


class Credentials:
    # Cannot use `field` because child classes don't have default for all properties.
    server_credentials: ServerCredentials = get_default_server_credentials()

    def to_grpc(self) -> grpc.ChannelCredentials:
        return self.server_credentials.to_grpc()

    def to_headers(self) -> dict[str, str]:
        return {}


@dataclass(repr=False)
class FalServerlessKeyCredentials(Credentials):
    key_id: str
    key_secret: str

    def to_grpc(self) -> grpc.ChannelCredentials:
        return grpc.composite_channel_credentials(
            self.server_credentials.to_grpc(),
            grpc.metadata_call_credentials(_GRPCMetadata("auth-key", self.key_secret)),
            grpc.metadata_call_credentials(_GRPCMetadata("auth-key-id", self.key_id)),
        )

    def to_headers(self) -> dict[str, str]:
        return {"Authorization": f"Key {self.key_id}:{self.key_secret}"}

    def __repr__(self) -> str:
        return f"FalServerlessKeyCredentials(key_id={self.key_id!r}, key_secret='***')"


@dataclass
class AuthenticatedCredentials(Credentials):
    user: UserAccess = field(default_factory=UserAccess)
    team: str | None = None

    def to_grpc(self) -> grpc.ChannelCredentials:
        creds = [
            self.server_credentials.to_grpc(),
            grpc.access_token_call_credentials(self.user.access_token),
        ]

        if self.team:
            team_id = self.user.get_account(self.team)["user_id"]
            creds.append(
                grpc.metadata_call_credentials(_GRPCMetadata("fal-user-id", team_id))
            )

        return grpc.composite_channel_credentials(*creds)

    def to_headers(self) -> dict[str, str]:
        token = self.user.bearer_token
        headers = {
            "Authorization": token,
        }

        if self.team:
            team_id = self.user.get_account(self.team)["user_id"]
            headers["X-Fal-User-Id"] = team_id

        return headers


@dataclass
class ServerlessSecret:
    name: str
    created_at: datetime
    environment_name: str | None = None
    # None means the account-level default exposure applies.
    default_exposed: bool | None = None


@dataclass
class EnvironmentInfo:
    name: str
    description: str | None
    is_default: bool
    created_at: datetime


def get_agent_credentials(original_credentials: Credentials) -> Credentials:
    """If running inside a fal Serverless box, use the preconfigured credentials
    instead of the user provided ones."""

    from isolate.connections.common import is_agent  # noqa: PLC0415

    key_creds = key_credentials()
    if is_agent() and key_creds:
        return FalServerlessKeyCredentials(key_creds[0], key_creds[1])
    else:
        return original_credentials


def is_permission_denied(error: BaseException | None) -> bool:
    if not isinstance(error, HTTPError) or error.code != 403:
        return False
    try:
        return b"Insufficient permissions" in error.read()
    except Exception:
        return False


def get_credentials(
    team: str | None = None,
    key: str | None = None,
    profile: str | None = None,
) -> Credentials:
    from fal.config import Config  # noqa: PLC0415

    if flags.AUTH_DISABLED:
        return Credentials()

    config = Config()
    _team = team or config.get_internal("team")

    key_creds = key_credentials(profile=profile)
    if key:
        try:
            key_id, key_secret = key.split(":", 1)
        except ValueError:
            raise ValueError("api_key must be in 'KEY_ID:KEY_SECRET' format")
        key_creds = (key_id, key_secret)

    if key_creds:
        logger.debug("Using key credentials")
        credentials = FalServerlessKeyCredentials(key_creds[0], key_creds[1])
        if _team:
            try:
                user_info = current_user_info(credentials.to_headers())
            except FalServerlessException as exc:
                # The key may lack account:settings:read; it still works.
                if not is_permission_denied(exc.__cause__):
                    raise
                console.print(f"Ignoring explicit team {_team} because key is used.")
            else:
                full_name = user_info["full_name"]
                nickname = user_info["nickname"]
                user_id = user_info["user_id"]

                if _team != nickname:
                    console.print(
                        f"Ignoring explicit team {_team} because key is used. "
                        f"The key belongs to {full_name}: {nickname} - {user_id}."
                    )
        return credentials

    return AuthenticatedCredentials(team=_team)


@dataclass
class FalServerlessClient:
    hostname: str
    credentials: Credentials = field(default_factory=get_credentials)

    def connect(self) -> FalServerlessConnection:
        return FalServerlessConnection(self.hostname, self.credentials)


class HostedRunState(Enum):
    IN_PROGRESS = 0
    SUCCESS = 1
    INTERNAL_FAILURE = 2


@dataclass
class HostedRunStatus:
    state: HostedRunState


@dataclass
class File:
    hash: str
    relative_path: str


@dataclass
class ApplicationInfo:
    application_id: str
    keep_alive: int
    max_concurrency: int
    max_multiplexing: int
    active_runners: int
    min_concurrency: int
    concurrency_buffer: int
    concurrency_buffer_perc: int
    scaling_delay: int
    machine_types: list[str]
    request_timeout: int
    startup_timeout: int
    valid_regions: list[str]
    created_at: datetime
    environment_name: str | None = None
    request_start_timeout: int | None = None


@dataclass
class AliasInfo:
    alias: str
    revision: str
    auth_mode: str
    keep_alive: int
    max_concurrency: int
    max_multiplexing: int
    active_runners: int
    min_concurrency: int
    concurrency_buffer: int
    concurrency_buffer_perc: int
    scaling_delay: int
    machine_types: list[str]
    request_timeout: int
    startup_timeout: int
    valid_regions: list[str]
    environment_name: str | None = None
    request_start_timeout: int | None = None
    # Weight per revision while the alias serves a split, else empty
    revisions: dict[str, int] = field(default_factory=dict)


class RunnerState(Enum):
    RUNNING = "RUNNING"
    PENDING = "PENDING"
    SETUP = "SETUP"
    DOCKER_PULL = "DOCKER_PULL"
    DEAD = "DEAD"
    DRAINING = "DRAINING"
    TERMINATING = "TERMINATING"
    TERMINATED = "TERMINATED"
    IDLE = "IDLE"
    CRASH_BACKOFF = "CRASH_BACKOFF"

    @classmethod
    def _missing_(cls, value):
        # Proto wire still uses the legacy name; map it to the renamed member.
        if value == "FAILURE_DELAY":
            return cls.CRASH_BACKOFF
        return None


class ReplaceState(Enum):
    NO_REPLACE = "NO_REPLACE"
    WILL_REPLACE = "WILL_REPLACE"
    DID_REPLACE = "DID_REPLACE"


@dataclass
class RunnerInfo:
    runner_id: str
    in_flight_requests: int
    expiration_countdown: Optional[int]
    uptime: timedelta
    external_metadata: dict[str, Any]
    revision: str
    alias: str
    state: RunnerState
    machine_type: str
    replacement: ReplaceState = ReplaceState.NO_REPLACE


@dataclass
class ServiceURLs:
    playground: str
    run: str
    queue: str
    ws: str
    log: str


@dataclass
class HostedRunResult(Generic[ResultT]):
    run_id: str
    status: HostedRunStatus
    logs: list[Log] = field(default_factory=list)
    result: ResultT | None = None
    stream: Any = None
    service_urls: ServiceURLs | None = None


@dataclass
class RegisterApplicationResult:
    result: RegisterApplicationResultType | None
    logs: list[Log] = field(default_factory=list)
    service_urls: ServiceURLs | None = None


@dataclass
class RegisterApplicationResultType:
    application_id: str


@dataclass
class BuildEnvironmentResult:
    status: HostedRunStatus | None = None
    logs: list[Log] = field(default_factory=list)


@dataclass
class UserKeyInfo:
    key_id: str
    created_at: datetime
    # None when the key's permissions have no v1 scope equivalent.
    scope: KeyScope | None
    alias: str


@dataclass
class WorkerStatus:
    worker_id: str
    start_time: datetime
    end_time: datetime
    duration: timedelta
    user_id: str
    machine_type: str


class KeyScope(enum.Enum):
    ADMIN = "ADMIN"
    API = "API"

    @staticmethod
    def from_proto(
        proto: isolate_proto.CreateUserKeyRequest.Scope.ValueType | None,
    ) -> KeyScope | None:
        if proto is None:
            return KeyScope.API

        if proto is isolate_proto.CreateUserKeyRequest.Scope.ADMIN:
            return KeyScope.ADMIN
        elif proto is isolate_proto.CreateUserKeyRequest.Scope.API:
            return KeyScope.API
        else:
            # A key minted from a preset with no v1 scope equivalent. Listing
            # must survive it rather than fail for every key in the account.
            return None


class KeyPreset(enum.Enum):
    """A permission preset to mint a key with."""

    FULL = "FULL"
    API = "API"
    DEPLOY = "DEPLOY"
    READONLY = "READONLY"
    BILLING = "BILLING"
    COMPUTE = "COMPUTE"
    SERVERLESS = "SERVERLESS"
    AGENT = "AGENT"

    @staticmethod
    def from_scope(scope: KeyScope) -> KeyPreset:
        if scope is KeyScope.ADMIN:
            return KeyPreset.FULL
        else:
            return KeyPreset.API


class DeploymentStrategy(enum.Enum):
    RECREATE = "recreate"
    ROLLING = "rolling"
    ROLLING_IN_PLACE = "rolling_in_place"

    @staticmethod
    def from_proto(
        proto: isolate_proto.DeploymentStrategy.ValueType | None,
    ) -> DeploymentStrategy:
        if proto is None:
            return DeploymentStrategy.RECREATE

        if proto is isolate_proto.DeploymentStrategy.RECREATE:
            return DeploymentStrategy.RECREATE
        elif proto is isolate_proto.DeploymentStrategy.ROLLING:
            return DeploymentStrategy.ROLLING
        elif proto is isolate_proto.DeploymentStrategy.ROLLING_IN_PLACE:
            return DeploymentStrategy.ROLLING_IN_PLACE
        else:
            raise ValueError(f"Unknown DeploymentStrategy: {proto}")

    def to_proto(self) -> isolate_proto.DeploymentStrategy.ValueType:
        if self is DeploymentStrategy.RECREATE:
            return isolate_proto.DeploymentStrategy.RECREATE
        elif self is DeploymentStrategy.ROLLING:
            return isolate_proto.DeploymentStrategy.ROLLING
        elif self is DeploymentStrategy.ROLLING_IN_PLACE:
            return isolate_proto.DeploymentStrategy.ROLLING_IN_PLACE
        else:
            raise ValueError(f"Unknown DeploymentStrategy: {self}")


def _to_auth_mode_proto(
    auth_mode: Optional[AuthModeLiteral],
) -> isolate_proto.ApplicationAuthMode.ValueType | None:
    if auth_mode == "public":
        return isolate_proto.ApplicationAuthMode.PUBLIC
    if auth_mode == "shared":
        return isolate_proto.ApplicationAuthMode.SHARED
    if auth_mode == "private":
        return isolate_proto.ApplicationAuthMode.PRIVATE
    return None


@from_grpc.register(isolate_proto.ApplicationInfo)
def _from_grpc_application_info(
    message: isolate_proto.ApplicationInfo,
) -> ApplicationInfo:
    return ApplicationInfo(
        application_id=message.application_id,
        keep_alive=message.keep_alive,
        max_concurrency=message.max_concurrency,
        max_multiplexing=message.max_multiplexing,
        active_runners=message.active_runners,
        min_concurrency=message.min_concurrency,
        concurrency_buffer=message.concurrency_buffer,
        concurrency_buffer_perc=message.concurrency_buffer_perc,
        scaling_delay=message.scaling_delay_seconds,
        machine_types=list(message.machine_types),
        request_timeout=message.request_timeout,
        request_start_timeout=(
            message.request_start_timeout
            if message.HasField("request_start_timeout")
            else None
        ),
        startup_timeout=message.startup_timeout,
        valid_regions=list(message.valid_regions),
        created_at=isolate_proto.datetime_from_timestamp(message.created_at),
        environment_name=message.environment_name,
    )


@from_grpc.register(isolate_proto.AliasInfo)
def _from_grpc_alias_info(message: isolate_proto.AliasInfo) -> AliasInfo:
    if message.auth_mode is isolate_proto.ApplicationAuthMode.PUBLIC:
        auth_mode = "public"
    elif message.auth_mode is isolate_proto.ApplicationAuthMode.PRIVATE:
        auth_mode = "private"
    elif message.auth_mode is isolate_proto.ApplicationAuthMode.SHARED:
        auth_mode = "shared"
    else:
        raise ValueError(f"Unknown auth mode: {message.auth_mode}")

    return AliasInfo(
        alias=message.alias,
        revision=message.revision,
        auth_mode=auth_mode,
        keep_alive=message.keep_alive,
        max_concurrency=message.max_concurrency,
        max_multiplexing=message.max_multiplexing,
        active_runners=message.active_runners,
        min_concurrency=message.min_concurrency,
        concurrency_buffer=message.concurrency_buffer,
        concurrency_buffer_perc=message.concurrency_buffer_perc,
        scaling_delay=message.scaling_delay_seconds,
        machine_types=list(message.machine_types),
        request_timeout=message.request_timeout,
        request_start_timeout=(
            message.request_start_timeout
            if message.HasField("request_start_timeout")
            else None
        ),
        startup_timeout=message.startup_timeout,
        valid_regions=list(message.valid_regions),
        environment_name=message.environment_name,
        revisions={r.revision: r.weight for r in message.revisions},
    )


@from_grpc.register(isolate_proto.RunnerInfo)
def _from_grpc_runner_info(message: isolate_proto.RunnerInfo) -> RunnerInfo:
    from isolate.server import definitions as worker_definitions  # noqa: PLC0415

    external_metadata = worker_definitions.struct_to_dict(message.external_metadata)

    try:
        replace_value = isolate_proto.RunnerInfo.ReplaceState.Name(message.replacement)
    except ValueError:
        replace_value = ReplaceState.NO_REPLACE

    return RunnerInfo(
        runner_id=message.runner_id,
        in_flight_requests=message.in_flight_requests,
        expiration_countdown=(
            message.expiration_countdown
            if message.HasField("expiration_countdown")
            else None
        ),
        uptime=timedelta(seconds=message.uptime),
        external_metadata=external_metadata,
        revision=message.revision,
        alias=message.alias,
        state=RunnerState(isolate_proto.RunnerInfo.State.Name(message.state)),
        machine_type=message.machine_type,
        replacement=ReplaceState(replace_value),
    )


@from_grpc.register(isolate_proto.RegisterApplicationResult)
def _from_grpc_register_application_result(
    message: isolate_proto.RegisterApplicationResult,
) -> RegisterApplicationResult:
    return RegisterApplicationResult(
        logs=[from_grpc(log) for log in message.logs],
        result=(
            None
            if not message.HasField("result")
            else RegisterApplicationResultType(message.result.application_id)
        ),
        service_urls=from_grpc(message.service_urls)
        if message.HasField("service_urls")
        else None,
    )


@from_grpc.register(isolate_proto.BuildEnvironmentResult)
def _from_grpc_build_environment_result(
    message: isolate_proto.BuildEnvironmentResult,
) -> BuildEnvironmentResult:
    return BuildEnvironmentResult(
        status=from_grpc(message.status) if message.HasField("status") else None,
        logs=[from_grpc(log) for log in message.logs],
    )


def _volume_mounts(volumes: dict[str, str] | None) -> list[isolate_proto.VolumeMount]:
    return [
        isolate_proto.VolumeMount(volume_name=name, mount_path=mount_path)
        for mount_path, name in (volumes or {}).items()
    ]


@from_grpc.register(isolate_proto.HostedRunStatus)
def _from_grpc_hosted_run_status(
    message: isolate_proto.HostedRunStatus,
) -> HostedRunStatus:
    return HostedRunStatus(HostedRunState(message.state))


@from_grpc.register(isolate_proto.ServiceURLs)
def _from_grpc_service_urls(
    message: isolate_proto.ServiceURLs,
) -> ServiceURLs:
    return ServiceURLs(
        message.playground, message.run, message.queue, message.ws, message.log
    )


@from_grpc.register(isolate_proto.HostedRunResult)
def _from_grpc_hosted_run_result(
    message: isolate_proto.HostedRunResult,
) -> HostedRunResult[Any]:
    if message.return_value.definition:
        return_value = from_grpc(message.return_value)
    else:
        return_value = UNSET

    return HostedRunResult(
        message.run_id,
        from_grpc(message.status),
        logs=[from_grpc(log) for log in message.logs],
        result=return_value,
        service_urls=from_grpc(message.service_urls)
        if message.HasField("service_urls")
        else None,
    )


@dataclass
class MachineRequirements:
    machine_types: list[str]
    num_gpus: int | None = field(default=None)
    keep_alive: int = FAL_SERVERLESS_DEFAULT_KEEP_ALIVE
    base_image: str | None = None
    exposed_port: int | None = None
    scheduler: str | None = None
    scheduler_options: dict[str, Any] | None = None
    max_concurrency: int | None = None
    max_multiplexing: int | None = None
    min_concurrency: int | None = None
    concurrency_buffer: int | None = None
    concurrency_buffer_perc: int | None = None
    scaling_delay: int | None = None
    request_timeout: int | None = None
    startup_timeout: int | None = None
    valid_regions: list[str] | None = None
    metrics_port: int | None = None
    request_start_timeout: int | None = None

    def __post_init__(self):
        if isinstance(self.machine_types, str):
            self.machine_types = [self.machine_types]

        if not isinstance(self.machine_types, list):
            raise ValueError("machine_types must be a list of strings.")

        if not self.machine_types:
            raise ValueError("No machine type provided.")


class HealthCheck:
    start_period_seconds: Optional[int] = None
    timeout_seconds: Optional[int] = None
    failure_threshold: Optional[int] = None
    call_regularly: Optional[bool] = None
    method: Optional[str] = None

    def __init__(
        self,
        *,
        start_period_seconds: Optional[int] = None,
        timeout_seconds: Optional[int] = None,
        failure_threshold: Optional[int] = None,
        call_regularly: Optional[bool] = None,
        method: Optional[str] = None,
    ):
        """Health check configuration for a runner.

        Args:
            method: HTTP method to use for the health check request.
            start_period_seconds: Minimum time the runner has been running \
            before considering the runner unhealthy when health check fails. \
            To prevent the health check from failing too early, \
            this will be replaced by startup_timeout of the application \
            if it's less than it. Defaults to 30.
            timeout_seconds: Timeout in seconds for the health check \
            request. Defaults to 5 seconds.
            failure_threshold: Number of consecutive failures \
            before considering the runner as unhealthy. Defaults to 3.
            call_regularly: Perform health check every 15s. \
            If false, only do it when the x-fal-runner-health-check header is present. \
            Defaults to True.
        """

        if call_regularly is False:
            if failure_threshold is not None or start_period_seconds is not None:
                print(
                    "Note: HealthCheck's failure_threshold "
                    "and start_period_seconds are ignored when "
                    "call_regularly is set to False. "
                    "See https://docs.fal.ai/serverless/development/add-health-check-endpoint#manual-health-checks for details."  # noqa: E501
                )

        self.start_period_seconds = start_period_seconds
        self.timeout_seconds = timeout_seconds
        self.failure_threshold = failure_threshold
        self.call_regularly = call_regularly
        self.method = method

    def __hash__(self):
        return hash(
            (
                self.method,
                self.start_period_seconds,
                self.timeout_seconds,
                self.failure_threshold,
                self.call_regularly,
            )
        )


@dataclass
class ApplicationHealthCheckConfig:
    path: str
    start_period_seconds: Optional[int]
    timeout_seconds: Optional[int]
    failure_threshold: Optional[int]
    call_regularly: Optional[bool]
    method: Optional[str] = None


def _health_check_config_to_proto(
    health_check_config: ApplicationHealthCheckConfig,
) -> isolate_proto.ApplicationHealthCheckConfig:
    # Keep proto conversion off the dataclass: these objects can be pickled with
    # user app code, and method annotations would require isolate_proto at load time.
    return isolate_proto.ApplicationHealthCheckConfig(
        path=health_check_config.path,
        start_period_seconds=health_check_config.start_period_seconds,
        timeout_seconds=health_check_config.timeout_seconds,
        failure_threshold=health_check_config.failure_threshold,
        call_regularly=health_check_config.call_regularly,
        method=health_check_config.method.upper()
        if health_check_config.method
        else None,
    )


@dataclass
class FalServerlessConnection:
    hostname: str
    credentials: Credentials

    _stack: ExitStack = field(default_factory=ExitStack)
    _stub: isolate_proto.IsolateControllerStub | None = None

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self._stack.close()

    def close(self):
        self._stack.close()

    @property
    def stub(self) -> isolate_proto.IsolateControllerStub:
        if self._stub:
            return self._stub

        options = self.credentials.server_credentials.base_options
        proxy_options = (
            grpc_proxy_options(self.hostname)
            if isinstance(self.credentials.server_credentials, RemoteCredentials)
            else []
        )
        channel_creds = self.credentials.to_grpc()
        channel = self._stack.enter_context(
            grpc.secure_channel(
                target=self.hostname,
                credentials=channel_creds,
                options=[*options.items(), *proxy_options],
            )
        )
        channel = grpc.intercept_channel(channel, TraceContextInterceptor())
        self._stub = isolate_proto.IsolateControllerStub(channel)
        return self._stub

    def create_user_key(
        self,
        preset: KeyPreset | None,
        alias: str | None,
        permissions: list[str] | None = None,
    ) -> tuple[str, str]:
        if (preset is None) == (permissions is None):
            raise ValueError("Pass exactly one of preset or permissions.")

        if preset is not None and not isinstance(preset, KeyPreset):
            raise TypeError(
                f"Expected a KeyPreset, got {type(preset).__name__}. "
                "Map a KeyScope with KeyPreset.from_scope()."
            )

        # A bare str is iterable and would split into one permission per letter.
        if permissions is not None and (
            isinstance(permissions, str) or not permissions
        ):
            raise ValueError("permissions must be a non-empty list of names.")

        # policy, policy_preset and the deprecated scope are mutually exclusive
        # on the wire, so set one and leave scope unset. Presets other than
        # FULL and API have no scope equivalent and are only expressible this way.
        if permissions is not None:
            request = isolate_proto.CreateUserKeyRequest(
                policy=isolate_proto.KeyPolicy(permissions=permissions), alias=alias
            )
        else:
            assert preset is not None
            request = isolate_proto.CreateUserKeyRequest(
                policy_preset=preset.value, alias=alias
            )

        response = self.stub.CreateUserKey(request)
        return response.key_id, response.key_secret

    def list_user_keys(self) -> list[UserKeyInfo]:
        request = isolate_proto.ListUserKeysRequest()
        response: isolate_proto.ListUserKeysResponse = self.stub.ListUserKeys(request)
        return [
            UserKeyInfo(
                key.key_id,
                isolate_proto.datetime_from_timestamp(key.created_at),
                KeyScope.from_proto(key.scope),
                key.alias,
            )
            for key in response.user_keys
        ]

    def revoke_user_key(self, key_id) -> None:
        request = isolate_proto.RevokeUserKeyRequest(key_id=key_id)
        self.stub.RevokeUserKey(request)

    def define_environment(
        self, kind: str, force: bool = False, **options: Any
    ) -> isolate_proto.EnvironmentDefinition:
        struct = isolate_proto.Struct()
        struct.update(options)

        return isolate_proto.EnvironmentDefinition(
            kind=kind,
            configuration=struct,
            force=force,
        )

    @staticmethod
    def _image_uses_isolate(
        environments: list[isolate_proto.EnvironmentDefinition],
    ) -> bool:
        for environment in environments:
            if environment.kind != "container":
                continue

            image = environment.configuration.fields.get("image")
            if image is None or image.WhichOneof("kind") != "struct_value":
                continue

            use_isolate = image.struct_value.fields.get("use_isolate")
            if (
                use_isolate is not None
                and use_isolate.WhichOneof("kind") == "bool_value"
                and use_isolate.bool_value is False
            ):
                return False
        return True

    @staticmethod
    def _uses_isolate(
        function: Callable[..., Any] | None,
        entrypoint: str | None,
        environments: list[isolate_proto.EnvironmentDefinition],
    ) -> bool:
        return (
            function is not None
            or entrypoint is not None
            or FalServerlessConnection._image_uses_isolate(environments)
        )

    def register(
        self,
        function: Callable[..., ResultT] | None,
        environments: list[isolate_proto.EnvironmentDefinition],
        application_name: str | None = None,
        auth_mode: Optional[AuthModeLiteral] = None,
        *,
        source_code: str | None = None,
        health_check_config: ApplicationHealthCheckConfig | None = None,
        serialization_method: str = _DEFAULT_SERIALIZATION_METHOD,
        machine_requirements: MachineRequirements | None = None,
        metadata: dict[str, Any] | None = None,
        deployment_strategy: DeploymentStrategyLiteral,
        scale: bool = True,
        private_logs: bool | None = None,
        inject_fal_key: bool | None = None,
        files: list[File] | None = None,
        skip_retry_conditions: list[RetryConditionLiteral] | None = None,
        retry_config: RetryConfig | RetryConfigDict | None = None,
        environment_name: str | None = None,
        termination_grace_period_seconds: int | None = None,
        secrets: list[str] | None = None,
        data_mounts: list[str] | None = None,
        volumes: dict[str, str] | None = None,
        entrypoint: str | None = None,
        build_environment: bool | None = None,
        attach_to_deployment: bool | None = None,
        in_place: bool = False,
        build_only: bool = False,
    ) -> Iterator[RegisterApplicationResult]:
        if (
            function is None
            and entrypoint is None
            and self._uses_isolate(function, entrypoint, environments)
        ):
            raise ValueError("either function or entrypoint must be provided.")
        if function is not None and entrypoint is not None:
            raise ValueError("only one of function or entrypoint can be provided.")

        wrapped_function = (
            to_serialized_object(function, serialization_method)
            if function is not None
            else None
        )
        if machine_requirements:
            wrapped_requirements = isolate_proto.MachineRequirements(
                # NOTE: backwards compatibility with old API
                machine_type=machine_requirements.machine_types[0],
                machine_types=machine_requirements.machine_types,
                num_gpus=machine_requirements.num_gpus,
                keep_alive=machine_requirements.keep_alive,
                base_image=machine_requirements.base_image,
                exposed_port=machine_requirements.exposed_port,
                metrics_port=machine_requirements.metrics_port,
                scheduler=machine_requirements.scheduler,
                scheduler_options=to_struct(
                    machine_requirements.scheduler_options or {}
                ),
                max_concurrency=machine_requirements.max_concurrency,
                min_concurrency=machine_requirements.min_concurrency,
                concurrency_buffer=machine_requirements.concurrency_buffer,
                concurrency_buffer_perc=machine_requirements.concurrency_buffer_perc,
                scaling_delay_seconds=machine_requirements.scaling_delay,
                max_multiplexing=machine_requirements.max_multiplexing,
                request_timeout=machine_requirements.request_timeout,
                request_start_timeout=machine_requirements.request_start_timeout,
                startup_timeout=machine_requirements.startup_timeout,
                valid_regions=machine_requirements.valid_regions,
            )
        else:
            wrapped_requirements = None

        if files:
            files = [
                isolate_proto.File(hash=file.hash, relative_path=file.relative_path)
                for file in files
            ]

        auth = _to_auth_mode_proto(auth_mode)

        struct_metadata = None
        if metadata:
            struct_metadata = isolate_proto.Struct()
            struct_metadata.update(metadata)

        strategy = DeploymentStrategy[deployment_strategy.upper()]
        if in_place:
            strategy = DeploymentStrategy.ROLLING_IN_PLACE
        deployment_strategy_proto = strategy.to_proto()

        wrapped_health_check_config = (
            _health_check_config_to_proto(health_check_config)
            if health_check_config
            else None
        )

        if skip_retry_conditions:
            wrapped_skip_retry_conditions = [
                isolate_proto.RetryCondition.Value(condition.upper())
                for condition in skip_retry_conditions
            ]
        else:
            wrapped_skip_retry_conditions = []

        if retry_config is None:
            wrapped_retry_config = None
        elif isinstance(retry_config, RetryConfig):
            import json  # noqa: PLC0415

            wrapped_retry_config = json.dumps(retry_config.to_dict(), sort_keys=True)
        else:
            import json  # noqa: PLC0415

            wrapped_retry_config = json.dumps(
                validate_retry_config_dict(retry_config), sort_keys=True
            )

        full_application_name = (
            construct_alias(application_name, environment_name)
            if application_name
            else None
        )

        request = isolate_proto.RegisterApplicationRequest(
            environments=environments,
            machine_requirements=wrapped_requirements,
            application_name=full_application_name,
            auth_mode=auth,
            metadata=struct_metadata,
            deployment_strategy=deployment_strategy_proto,
            scale=scale,
            files=files,
            source_code=source_code,
            health_check_config=wrapped_health_check_config,
            skip_retry_conditions=wrapped_skip_retry_conditions,
            retry_config=wrapped_retry_config,
            environment_name=environment_name,
            termination_grace_period_seconds=termination_grace_period_seconds,
            secrets=(
                isolate_proto.SecretsConfig(names=secrets)
                if secrets is not None
                else None
            ),
            data_mounts=data_mounts or [],
            volumes=_volume_mounts(volumes),
        )
        if entrypoint is not None:
            request.entrypoint = entrypoint
        elif wrapped_function is not None:
            request.function.MergeFrom(wrapped_function)
        if private_logs is not None:
            request.private_logs = private_logs
        if inject_fal_key is False:
            request.inject_fal_key = False
        if build_environment is not None:
            request.build_environment = build_environment
        if attach_to_deployment is not None:
            request.attach_to_deployment = attach_to_deployment
        if build_only:
            request.build_only = True
        for partial_result in self.stub.RegisterApplication(request):
            yield from_grpc(partial_result)

    def scale(self, application_name: str, max_concurrency: int | None = None) -> None:
        raise NotImplementedError

    def update_application(
        self,
        application_name: str,
        keep_alive: int | None = None,
        max_multiplexing: int | None = None,
        max_concurrency: int | None = None,
        min_concurrency: int | None = None,
        concurrency_buffer: int | None = None,
        concurrency_buffer_perc: int | None = None,
        scaling_delay: int | None = None,
        request_timeout: int | None = None,
        startup_timeout: int | None = None,
        valid_regions: list[str] | None = None,
        machine_types: list[str] | None = None,
        *,
        request_start_timeout: int | None = None,
        environment_name: str | None = None,
    ) -> AliasInfo:
        full_application_name = construct_alias(application_name, environment_name)

        request = isolate_proto.UpdateApplicationRequest(
            application_name=full_application_name,
            keep_alive=keep_alive,
            max_multiplexing=max_multiplexing,
            max_concurrency=max_concurrency,
            min_concurrency=min_concurrency,
            concurrency_buffer=concurrency_buffer,
            concurrency_buffer_perc=concurrency_buffer_perc,
            scaling_delay_seconds=scaling_delay,
            request_timeout=request_timeout,
            request_start_timeout=request_start_timeout,
            startup_timeout=startup_timeout,
            valid_regions=valid_regions,
            machine_types=machine_types,
            environment_name=environment_name,
        )
        res: isolate_proto.UpdateApplicationResult = self.stub.UpdateApplication(
            request
        )
        return from_grpc(res.alias_info)

    def list_applications(
        self,
        application_name: str | None = None,
        *,
        environment_name: str | None = None,
    ) -> list[ApplicationInfo]:
        full_application_name = (
            construct_alias(application_name, environment_name)
            if application_name
            else None
        )

        request = isolate_proto.ListApplicationsRequest(
            application_name=full_application_name,
            environment_name=environment_name,
        )
        res: isolate_proto.ListApplicationsResult = self.stub.ListApplications(request)
        return [from_grpc(app) for app in res.applications]

    def delete_application(
        self,
        application_id: str,
    ) -> None:
        request = isolate_proto.DeleteApplicationRequest(application_id=application_id)
        self.stub.DeleteApplication(request)

    def rollout_application(
        self,
        application_name: str,
        force: bool = False,
        *,
        environment_name: str | None = None,
    ) -> None:
        full_application_name = construct_alias(application_name, environment_name)

        request = isolate_proto.RolloutApplicationRequest(
            application_name=full_application_name,
            force=force,
            environment_name=environment_name,
        )
        self.stub.RolloutApplication(request)

    def run(
        self,
        function: Callable[..., ResultT] | None,
        environments: list[isolate_proto.EnvironmentDefinition],
        *,
        health_check_config: ApplicationHealthCheckConfig | None = None,
        serialization_method: str = _DEFAULT_SERIALIZATION_METHOD,
        machine_requirements: MachineRequirements | None = None,
        setup_function: Callable[[], InputT] | None = None,
        files: list[File] | None = None,
        application_name: str | None = None,
        auth_mode: Optional[AuthModeLiteral] = None,
        environment_name: str | None = None,
        secrets: list[str] | None = None,
        data_mounts: list[str] | None = None,
        volumes: dict[str, str] | None = None,
        entrypoint: str | None = None,
        build_environment: bool | None = None,
        inject_fal_key: bool | None = None,
    ) -> Iterator[HostedRunResult[ResultT]]:
        if (
            function is None
            and entrypoint is None
            and self._uses_isolate(function, entrypoint, environments)
        ):
            raise ValueError("either function or entrypoint must be provided.")
        if function is not None and entrypoint is not None:
            raise ValueError("only one of function or entrypoint can be provided.")

        wrapped_function = (
            to_serialized_object(function, serialization_method)
            if function is not None
            else None
        )
        if machine_requirements:
            wrapped_requirements = isolate_proto.MachineRequirements(
                # NOTE: backwards compatibility with old API
                machine_type=machine_requirements.machine_types[0],
                machine_types=machine_requirements.machine_types,
                num_gpus=machine_requirements.num_gpus,
                keep_alive=machine_requirements.keep_alive,
                base_image=machine_requirements.base_image,
                exposed_port=machine_requirements.exposed_port,
                metrics_port=machine_requirements.metrics_port,
                scheduler=machine_requirements.scheduler,
                scheduler_options=to_struct(
                    machine_requirements.scheduler_options or {}
                ),
                max_concurrency=machine_requirements.max_concurrency,
                max_multiplexing=machine_requirements.max_multiplexing,
                min_concurrency=machine_requirements.min_concurrency,
                concurrency_buffer=machine_requirements.concurrency_buffer,
                concurrency_buffer_perc=machine_requirements.concurrency_buffer_perc,
                scaling_delay_seconds=machine_requirements.scaling_delay,
                request_timeout=machine_requirements.request_timeout,
                request_start_timeout=machine_requirements.request_start_timeout,
                startup_timeout=machine_requirements.startup_timeout,
                valid_regions=machine_requirements.valid_regions,
            )
        else:
            wrapped_requirements = None
        if files:
            files = [
                isolate_proto.File(hash=file.hash, relative_path=file.relative_path)
                for file in files
            ]
        auth = _to_auth_mode_proto(auth_mode)

        full_application_name = (
            construct_alias(application_name, environment_name)
            if application_name
            else None
        )
        wrapped_health_check_config = (
            _health_check_config_to_proto(health_check_config)
            if health_check_config
            else None
        )
        request = isolate_proto.HostedRun(
            environments=environments,
            machine_requirements=wrapped_requirements,
            files=files,
            application_name=full_application_name,
            auth_mode=auth,
            environment_name=environment_name,
            secrets=(
                isolate_proto.SecretsConfig(names=secrets)
                if secrets is not None
                else None
            ),
            data_mounts=data_mounts or [],
            volumes=_volume_mounts(volumes),
            health_check_config=wrapped_health_check_config,
        )
        if entrypoint is not None:
            request.entrypoint = entrypoint
        elif wrapped_function is not None:
            request.function.MergeFrom(wrapped_function)
        if setup_function:
            request.setup_func.MergeFrom(
                to_serialized_object(setup_function, serialization_method)
            )
        if build_environment is not None:
            request.build_environment = build_environment
        if inject_fal_key is False:
            request.inject_fal_key = False
        stream = self.stub.Run(request)
        for partial_result in stream:
            res = from_grpc(partial_result)
            res.stream = stream
            yield res

    def build_environment(
        self,
        environments: list[isolate_proto.EnvironmentDefinition],
        *,
        machine_requirements: MachineRequirements | None = None,
        files: list[File] | None = None,
        application_name: str | None = None,
        environment_name: str | None = None,
        secrets: list[str] | None = None,
    ) -> Iterator[BuildEnvironmentResult]:
        """Pre-build an environment without dispatching a run.

        Pair with `Run` / `RegisterApplication` calls that set
        `build_environment=False` to split a long env build from the
        run/register path.
        """
        if machine_requirements:
            wrapped_requirements = isolate_proto.MachineRequirements(
                machine_type=machine_requirements.machine_types[0],
                machine_types=machine_requirements.machine_types,
                num_gpus=machine_requirements.num_gpus,
                base_image=machine_requirements.base_image,
                scheduler=machine_requirements.scheduler,
                scheduler_options=to_struct(
                    machine_requirements.scheduler_options or {}
                ),
                valid_regions=machine_requirements.valid_regions,
            )
        else:
            wrapped_requirements = None
        if files:
            files = [
                isolate_proto.File(hash=file.hash, relative_path=file.relative_path)
                for file in files
            ]
        full_application_name = (
            construct_alias(application_name, environment_name)
            if application_name
            else None
        )
        request = isolate_proto.BuildEnvironmentRequest(
            environments=environments,
            machine_requirements=wrapped_requirements,
            files=files,
            application_name=full_application_name,
            environment_name=environment_name,
            secrets=(
                isolate_proto.SecretsConfig(names=secrets)
                if secrets is not None
                else None
            ),
        )
        for partial_result in self.stub.BuildEnvironment(request):
            yield from_grpc(partial_result)

    def create_alias(
        self,
        alias: str,
        revision: str,
        auth_mode: Optional[AuthModeLiteral],
        *,
        environment_name: str | None = None,
        deployment_strategy: DeploymentStrategyLiteral | None = None,
        revisions: dict[str, int] | None = None,
    ) -> AliasInfo:
        if auth_mode == "public":
            auth = isolate_proto.ApplicationAuthMode.PUBLIC
        elif auth_mode == "shared":
            auth = isolate_proto.ApplicationAuthMode.SHARED
        elif auth_mode == "private":
            auth = isolate_proto.ApplicationAuthMode.PRIVATE
        else:
            auth = None

        full_alias = construct_alias(alias, environment_name)

        deployment_strategy_proto = (
            DeploymentStrategy[deployment_strategy.upper()].to_proto()
            if deployment_strategy is not None
            else None
        )

        request = isolate_proto.SetAliasRequest(
            alias=full_alias,
            revision=revision,
            auth_mode=auth,
            environment_name=environment_name,
            deployment_strategy=deployment_strategy_proto,
            revisions=[
                isolate_proto.AliasRevision(revision=revision_id, weight=weight)
                for revision_id, weight in (revisions or {}).items()
            ],
        )
        res = self.stub.SetAlias(request)
        return from_grpc(res.alias_info)

    def delete_alias(
        self, alias: str, *, environment_name: str | None = None
    ) -> str | None:
        full_alias = construct_alias(alias, environment_name)

        request = isolate_proto.DeleteAliasRequest(
            alias=full_alias, environment_name=environment_name
        )
        try:
            res: isolate_proto.DeleteAliasResult = self.stub.DeleteAlias(request)
            return res.revision
        except grpc.RpcError as e:
            if e.code() == grpc.StatusCode.NOT_FOUND:
                return None
            raise

    def list_aliases(self, *, environment_name: str | None = None) -> list[AliasInfo]:
        request = isolate_proto.ListAliasesRequest(environment_name=environment_name)
        response: isolate_proto.ListAliasesResult = self.stub.ListAliases(request)
        return [from_grpc(alias) for alias in response.aliases]

    def list_alias_runners(
        self,
        alias: str,
        *,
        list_pending: bool = True,
        start_time: datetime | None = None,
        environment_name: str | None = None,
    ) -> list[RunnerInfo]:
        full_alias = construct_alias(alias, environment_name)

        kwargs: dict[str, Any] = {
            "alias": full_alias,
            "list_pending": list_pending,
            "environment_name": environment_name,
        }
        if start_time:
            kwargs["start_time"] = isolate_proto.timestamp_from_datetime(start_time)

        request = isolate_proto.ListAliasRunnersRequest(**kwargs)
        response = self.stub.ListAliasRunners(request)
        return [from_grpc(runner) for runner in response.runners]

    def set_secret(
        self,
        name: str,
        value: str,
        *,
        environment_name: str | None = None,
        default_exposed: bool | None = None,
    ) -> None:
        request = isolate_proto.SetSecretRequest(
            name=name,
            value=value,
            environment_name=environment_name,
            default_exposed=default_exposed,
        )
        self.stub.SetSecret(request)

    def delete_secret(self, name: str, *, environment_name: str | None = None) -> None:
        request = isolate_proto.SetSecretRequest(
            name=name, value=None, environment_name=environment_name
        )
        self.stub.SetSecret(request)

    def list_secrets(
        self, *, environment_name: str | None = None
    ) -> list[ServerlessSecret]:
        request = isolate_proto.ListSecretsRequest(environment_name=environment_name)
        response = self.stub.ListSecrets(request)
        return [
            ServerlessSecret(
                name=secret.name,
                created_at=isolate_proto.datetime_from_timestamp(secret.created_time),
                environment_name=secret.environment_name,
                default_exposed=(
                    secret.default_exposed
                    if secret.HasField("default_exposed")
                    else None
                ),
            )
            for secret in response.secrets
        ]

    def stop_runner(self, runner_id: str, replace_first: bool = False) -> None:
        request = isolate_proto.StopRunnerRequest(
            runner_id=runner_id, replace_first=replace_first
        )
        self.stub.StopRunner(request)

    def kill_runner(self, runner_id: str) -> None:
        request = isolate_proto.KillRunnerRequest(runner_id=runner_id)
        self.stub.KillRunner(request)

    def list_runners(self, start_time: datetime | None = None) -> list[RunnerInfo]:
        kwargs: dict[str, Any] = {
            "list_pending": True,
        }
        if start_time:
            kwargs["start_time"] = isolate_proto.timestamp_from_datetime(start_time)

        request = isolate_proto.ListRunnersRequest(**kwargs)
        response = self.stub.ListRunners(request)
        return [from_grpc(runner) for runner in response.runners]

    def list_environments(self) -> list[EnvironmentInfo]:
        request = isolate_proto.ListEnvironmentsRequest()
        response = self.stub.ListEnvironments(request)
        return [
            EnvironmentInfo(
                name=env.name,
                description=env.description if env.HasField("description") else None,
                is_default=env.is_default,
                created_at=isolate_proto.datetime_from_timestamp(env.created_at),
            )
            for env in response.environments
        ]

    def create_environment(
        self, name: str, description: str | None = None
    ) -> EnvironmentInfo:
        request = isolate_proto.CreateEnvironmentRequest(
            name=name, description=description
        )
        response = self.stub.CreateEnvironment(request)
        env = response.environment
        return EnvironmentInfo(
            name=env.name,
            description=env.description if env.HasField("description") else None,
            is_default=env.is_default,
            created_at=isolate_proto.datetime_from_timestamp(env.created_at),
        )

    def delete_environment(self, name: str) -> None:
        request = isolate_proto.DeleteEnvironmentRequest(name=name)
        self.stub.DeleteEnvironment(request)

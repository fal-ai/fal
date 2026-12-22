from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Optional

from fal.api._sdist import ProgressCallback
from fal.sdk import AuthModeLiteral, DeploymentStrategyLiteral

from .api import _uses_isolate

if TYPE_CHECKING:
    import httpx
    from openapi_fal_rest.client import Client

    from fal.cli._utils import AppData
    from fal.sdk import RegisterApplicationResult
    from fal.utils import LoadedFunction

    from .api import FalServerlessHost, IsolatedFunction, ResultHandler
    from .client import SyncServerlessClient

import json
from collections import namedtuple
from typing import cast

User = namedtuple("User", ["user_id", "username"])

# Guardrails for per-revision deploy metadata (message + annotations).
MAX_DEPLOY_MESSAGE_LENGTH = 2048
MAX_ANNOTATION_COUNT = 32
MAX_ANNOTATION_KEY_LENGTH = 64
MAX_ANNOTATIONS_TOTAL_BYTES = 16384

# Keys that would collide with internal metadata stored in the same blob.
RESERVED_ANNOTATION_KEYS = frozenset({"openapi", "message", "annotations"})


def _validate_deploy_message(message: str | None) -> None:
    if message is None:
        return
    if not isinstance(message, str):
        raise ValueError("Deploy message must be a string.")
    if len(message) > MAX_DEPLOY_MESSAGE_LENGTH:
        raise ValueError(
            f"Deploy message is too long ({len(message)} characters); "
            f"the maximum is {MAX_DEPLOY_MESSAGE_LENGTH}."
        )


def _validate_deploy_annotations(annotations: dict[str, str] | None) -> None:
    if annotations is None:
        return
    if not isinstance(annotations, dict):
        raise ValueError(
            "Deploy annotations must be a dict of string keys and string values."
        )
    if len(annotations) > MAX_ANNOTATION_COUNT:
        raise ValueError(
            f"Too many annotations ({len(annotations)}); "
            f"the maximum is {MAX_ANNOTATION_COUNT}."
        )
    for key, value in annotations.items():
        if not isinstance(key, str) or not key:
            raise ValueError("Annotation keys must be non-empty strings.")
        if len(key) > MAX_ANNOTATION_KEY_LENGTH:
            raise ValueError(
                f"Annotation key '{key[:MAX_ANNOTATION_KEY_LENGTH]}...' is too long "
                f"({len(key)} characters); the maximum is "
                f"{MAX_ANNOTATION_KEY_LENGTH}."
            )
        if key in RESERVED_ANNOTATION_KEYS:
            raise ValueError(f"'{key}' is a reserved annotation key.")
        if not isinstance(value, str):
            raise ValueError(
                f"Annotation '{key}' has a {type(value).__name__} value; "
                "annotation values must be strings."
            )
    # ensure_ascii=False so non-ASCII content is measured at its real UTF-8 size
    total_bytes = len(json.dumps(annotations, ensure_ascii=False).encode("utf-8"))
    if total_bytes > MAX_ANNOTATIONS_TOTAL_BYTES:
        raise ValueError(
            f"Annotations are too large ({total_bytes} bytes serialized); "
            f"the maximum is {MAX_ANNOTATIONS_TOTAL_BYTES} bytes."
        )


@dataclass
class DeploymentResult:
    revision: str
    app_name: str
    urls: dict[str, dict[str, str]]
    log_url: str
    auth_mode: str


@dataclass
class BuildResult:
    revision: str
    app_name: str


@dataclass
class PreparedDeployment:
    host: FalServerlessHost
    loaded: LoadedFunction
    app_data: AppData
    display_name: str
    environment_name: str | None = None


def _deployment_display_name(
    display_name: str | None,
    loaded: LoadedFunction,
) -> str:
    if display_name:
        return display_name
    if loaded.class_name:
        return loaded.class_name

    assert loaded.app_name
    return loaded.app_name


def _remove_http_and_port_from_url(url):
    # Remove http://
    if "http://" in url:
        url = url.replace("http://", "")

    # Remove https://
    if "https://" in url:
        url = url.replace("https://", "")

    # Remove port information
    url_parts = url.split(":")
    if len(url_parts) > 1:
        url = url_parts[0]

    return url


def request_current_user(client: Client) -> httpx.Response:
    """GET /users/current, unparsed.

    The generated CurrentUser parses lock_reason into a closed enum, which
    raises on every reason added to the API since the client was generated.
    Callers read the JSON fields they need instead.
    """
    import httpx
    import openapi_fal_rest.api.users.get_current_user as get_current_user

    return httpx.request(
        verify=client.verify_ssl,
        **get_current_user._get_kwargs(client=client),
    )


def _get_user(client: Client) -> User:
    from http import HTTPStatus

    from fal.api import FalServerlessError

    try:
        user_details_response = request_current_user(client)
    except Exception as e:
        raise FalServerlessError(f"Error fetching user details: {str(e)}")

    if user_details_response.status_code != HTTPStatus.OK:
        try:
            content = json.loads(user_details_response.content.decode("utf8"))
        except Exception:
            raise FalServerlessError(
                f"Error fetching user details: {user_details_response}"
            )
        else:
            raise FalServerlessError(content["detail"])
    try:
        user_details = user_details_response.json()
        full_user_id = user_details["user_id"]
        _provider, _, user_id = full_user_id.partition("|")
        if not user_id:
            user_id = full_user_id

        return User(user_id=user_id, username=user_details["nickname"])
    except Exception as e:
        raise FalServerlessError(f"Could not parse the user data: {e}")


def _resolve_deployment_reference(
    app_ref: str | tuple[str | None, str | None] | None = None,
    *,
    app_name: str | None = None,
    auth: AuthModeLiteral | None = None,
    strategy: DeploymentStrategyLiteral = "rolling",
    reset_scale: bool = False,
    attach_to_deployment: bool | None = None,
    in_place: bool = False,
    message: str | None = None,
    annotations: dict[str, str] | None = None,
) -> tuple[tuple[str | None, str | None], AppData]:
    from fal.cli._utils import AppData, get_app_data_from_toml, is_app_name
    from fal.cli.parser import RefAction

    _validate_deploy_message(message)
    _validate_deploy_annotations(annotations)

    if isinstance(app_ref, tuple):
        app_ref_tuple = app_ref
    elif app_ref:
        app_ref_tuple = RefAction.split_ref(app_ref)
    else:
        raise ValueError("Invalid app reference")

    app_data = AppData(
        auth=auth,
        deployment_strategy=cast(DeploymentStrategyLiteral, strategy),
        reset_scale=cast(bool, reset_scale),
        attach_to_deployment=attach_to_deployment,
        in_place=in_place,
        name=app_name,
        message=message,
        annotations=annotations,
    )

    app_ref_candidate = cast("tuple[str, str | None]", app_ref_tuple)
    if is_app_name(app_ref_candidate):
        if app_name or auth:
            raise ValueError("Cannot use --app-name or --auth with app name reference.")

        resolved_app_name, _unused_func_name = app_ref_candidate
        assert resolved_app_name is not None

        # message/annotations are per-deploy, never from pyproject.toml
        app_data = get_app_data_from_toml(resolved_app_name)
        app_data = replace(app_data, message=message, annotations=annotations)
        if attach_to_deployment is not None:
            app_data = replace(app_data, attach_to_deployment=attach_to_deployment)
        if in_place:
            app_data = replace(app_data, in_place=True)
        if app_data.python_entry_point is not None or app_data.ref is None:
            # python_entry_point is resolved by the loader; ref is None for
            # image-only apps.
            return (None, None), app_data
        file_path, func_name = RefAction.split_ref(app_data.ref)
        return (file_path, func_name), app_data

    file_path, func_name = app_ref_tuple
    if file_path is not None:
        file_path = str(Path(file_path).absolute())

    ref = f"{file_path}::{func_name}" if func_name else file_path
    return (file_path, func_name), replace(app_data, ref=ref)


def _validate_rolling_options(app_data: AppData) -> None:
    from fal.api import FalServerlessError

    strategy = app_data.deployment_strategy or "rolling"
    if app_data.attach_to_deployment is not None and strategy == "recreate":
        raise FalServerlessError(
            "--attach/--detach only applies to rolling deployments. "
            "Use --strategy rolling or remove the attach flag."
        )
    if app_data.in_place and strategy == "recreate":
        raise FalServerlessError(
            "--in-place only applies to rolling deployments. "
            "Use --strategy rolling or remove --in-place."
        )


def _prepare_deployment_from_reference(
    client: SyncServerlessClient,
    app_ref: tuple[str | Path | None, str | None],
    app_data: AppData,
    force_env_build: bool,
    environment_name: Optional[str] = None,
) -> PreparedDeployment:
    from fal.api import FalServerlessError
    from fal.utils import load_function_from

    file_path, func_name = app_ref
    if (
        app_data.python_entry_point is None
        and file_path is None
        and _uses_isolate(None, None, app_data.options)
    ):
        # Try to find a python file in the current directory
        options = list(Path(".").glob("*.py"))
        if len(options) == 0:
            raise FalServerlessError("No python files found in the current directory")
        elif len(options) > 1:
            raise FalServerlessError(
                "Multiple python files found in the current directory. "
                "Please specify the file path of the app you want to deploy."
            )

        [resolved_file_path] = options
        file_path = str(resolved_file_path)

    local_file_path = str(file_path) if file_path is not None else ""
    host = client._create_host(
        local_file_path=local_file_path,
        environment_name=environment_name,
    )
    loaded = load_function_from(
        host,
        local_file_path or None,
        func_name,
        force_env_build=force_env_build,
        options=app_data.options,
        app_name=app_data.name,
        app_auth=app_data.auth,
        python_entry_point=app_data.python_entry_point,
    )

    return PreparedDeployment(
        host=host,
        loaded=loaded,
        app_data=app_data,
        display_name=_deployment_display_name(func_name, loaded),
        environment_name=environment_name,
    )


def _deploy_from_reference(
    client: SyncServerlessClient,
    app_ref: tuple[str | Path | None, str | None],
    app_data: AppData,
    force_env_build: bool,
    environment_name: Optional[str] = None,
    result_handler: ResultHandler | None = None,
    build_result_handler: ResultHandler | None = None,
) -> DeploymentResult:
    prepared = _prepare_deployment_from_reference(
        client,
        app_ref,
        app_data,
        force_env_build=force_env_build,
        environment_name=environment_name,
    )
    return execute_prepared_deployment(
        prepared,
        result_handler=result_handler,
        build_result_handler=build_result_handler,
    )


def _build_and_register(
    *,
    host: FalServerlessHost,
    loaded: LoadedFunction,
    app_data: AppData,
    environment_name: str | None,
    result_handler: ResultHandler | None,
    build_result_handler: ResultHandler | None,
    prepare_options_handler: ProgressCallback | None,
    build_only: bool = False,
) -> tuple[RegisterApplicationResult | None, IsolatedFunction]:
    build_result_handler = (
        result_handler if build_result_handler is None else build_result_handler
    )

    isolated_function = replace(
        loaded.function,
        options=host.prepare_options(
            loaded.function.options,
            func=loaded.function.func,
            on_progress=prepare_options_handler,
        ),
    )

    # Explicit build phase so the CLI / caller gets a clean "build → deploy"
    # split instead of inferring it from the log stream's source field.
    host.build_environment(
        isolated_function.options,
        application_name=loaded.app_name,
        environment_name=environment_name,
        result_handler=build_result_handler,
    )

    isolated_function.fetch_metadata(build_environment=False)

    # Base metadata blob from the function (e.g. the openapi spec), plus the
    # user-facing per-revision message/annotations. Copy so we never mutate
    # the dict cached on the function's options.
    metadata = dict(isolated_function.build_metadata())
    if app_data.message is not None:
        metadata["message"] = app_data.message
    if app_data.annotations:
        metadata["annotations"] = dict(app_data.annotations)

    result = host.register(
        func=isolated_function.func,
        options=isolated_function.options,
        application_name=loaded.app_name,
        application_auth_mode=loaded.app_auth,  # type: ignore
        source_code=loaded.source_code,
        metadata=metadata,
        deployment_strategy=app_data.deployment_strategy or "rolling",
        scale=app_data.reset_scale,
        attach_to_deployment=app_data.attach_to_deployment,
        in_place=app_data.in_place,
        environment_name=environment_name,
        result_handler=result_handler,
        entrypoint=isolated_function.run_entrypoint,
        build_environment=False,
        build_only=build_only,
    )
    return result, isolated_function


def _execute_loaded_deployment(
    *,
    host: FalServerlessHost,
    loaded: LoadedFunction,
    app_data: AppData,
    display_name: str | None,
    environment_name: str | None = None,
    result_handler: ResultHandler | None = None,
    build_result_handler: ResultHandler | None = None,
    prepare_options_handler: ProgressCallback | None = None,
) -> DeploymentResult:
    from fal.api import FalServerlessError

    _validate_rolling_options(app_data)
    result, isolated_function = _build_and_register(
        host=host,
        loaded=loaded,
        app_data=app_data,
        environment_name=environment_name,
        result_handler=result_handler,
        build_result_handler=build_result_handler,
        prepare_options_handler=prepare_options_handler,
    )

    if not result or not result.result:
        raise FalServerlessError(
            "Deployment failed: The server did not confirm the deployment. "
            "This may indicate a network issue or server error. "
            "Please try again."
        )
    if not result.service_urls:
        raise FalServerlessError(
            "Deployment failed: Could not generate app endpoints. "
            "The app name may be invalid - try using --app-name with a simple "
            "kebab-case name (e.g., --app-name my-app)."
        )

    urls: dict[str, dict[str, str]] = {
        "playground": {},
        "sync": {},
        "async": {},
    }
    for endpoint in isolated_function.endpoints:
        urls["playground"][endpoint] = f"{result.service_urls.playground}{endpoint}"
        urls["sync"][endpoint] = f"{result.service_urls.run}{endpoint}"
        urls["async"][endpoint] = f"{result.service_urls.queue}{endpoint}"

    assert loaded.app_name
    return DeploymentResult(
        revision=result.result.application_id,
        app_name=loaded.app_name,
        urls=urls,
        log_url=result.service_urls.log,
        auth_mode=loaded.app_auth or "private",
    )


def prepare_deployment(
    client: SyncServerlessClient,
    app_ref: str | tuple[str | None, str | None] | None = None,
    *,
    app_name: str | None = None,
    auth: AuthModeLiteral | None = None,
    strategy: DeploymentStrategyLiteral = "rolling",
    reset_scale: bool = False,
    attach_to_deployment: bool | None = None,
    in_place: bool = False,
    force_env_build: bool = False,
    environment_name: str | None = None,
    message: str | None = None,
    annotations: dict[str, str] | None = None,
) -> PreparedDeployment:
    resolved_app_ref, app_data = _resolve_deployment_reference(
        app_ref,
        app_name=app_name,
        auth=auth,
        strategy=strategy,
        reset_scale=reset_scale,
        attach_to_deployment=attach_to_deployment,
        in_place=in_place,
        message=message,
        annotations=annotations,
    )
    return _prepare_deployment_from_reference(
        client,
        resolved_app_ref,
        app_data,
        force_env_build=force_env_build,
        environment_name=environment_name,
    )


def execute_prepared_deployment(
    prepared: PreparedDeployment,
    *,
    result_handler: ResultHandler | None = None,
    build_result_handler: ResultHandler | None = None,
    prepare_options_handler: ProgressCallback | None = None,
) -> DeploymentResult:
    return _execute_loaded_deployment(
        host=prepared.host,
        loaded=prepared.loaded,
        app_data=prepared.app_data,
        display_name=prepared.display_name,
        environment_name=prepared.environment_name,
        result_handler=result_handler,
        build_result_handler=build_result_handler,
        prepare_options_handler=prepare_options_handler,
    )


def deploy(
    client: SyncServerlessClient,
    app_ref: str | tuple[str, str] | None = None,
    *,
    app_name: str | None = None,
    auth: AuthModeLiteral | None = None,
    strategy: DeploymentStrategyLiteral = "rolling",
    reset_scale: bool = False,
    attach_to_deployment: bool | None = None,
    in_place: bool = False,
    force_env_build: bool = False,
    environment_name: str | None = None,
    result_handler: ResultHandler | None = None,
    build_result_handler: ResultHandler | None = None,
    message: str | None = None,
    annotations: dict[str, str] | None = None,
) -> DeploymentResult:
    resolved_app_ref, app_data = _resolve_deployment_reference(
        app_ref,
        app_name=app_name,
        auth=auth,
        strategy=strategy,
        reset_scale=reset_scale,
        attach_to_deployment=attach_to_deployment,
        in_place=in_place,
        message=message,
        annotations=annotations,
    )
    return _deploy_from_reference(
        client,
        resolved_app_ref,
        app_data,
        force_env_build=force_env_build,
        environment_name=environment_name,
        result_handler=result_handler,
        build_result_handler=build_result_handler,
    )


def build(
    client: SyncServerlessClient,
    app_ref: str | tuple[str | None, str | None] | None = None,
    *,
    app_name: str | None = None,
    auth: AuthModeLiteral | None = None,
    force_env_build: bool = False,
    environment_name: str | None = None,
    message: str | None = None,
    annotations: dict[str, str] | None = None,
    result_handler: ResultHandler | None = None,
    build_result_handler: ResultHandler | None = None,
) -> BuildResult:
    """Build a new revision of an app without pointing its alias at it."""
    from fal.api import FalServerlessError

    resolved_app_ref, app_data = _resolve_deployment_reference(
        app_ref,
        app_name=app_name,
        auth=auth,
        message=message,
        annotations=annotations,
    )
    prepared = _prepare_deployment_from_reference(
        client,
        resolved_app_ref,
        app_data,
        force_env_build=force_env_build,
        environment_name=environment_name,
    )
    result, _ = _build_and_register(
        host=prepared.host,
        loaded=prepared.loaded,
        app_data=prepared.app_data,
        environment_name=prepared.environment_name,
        result_handler=result_handler,
        build_result_handler=build_result_handler,
        prepare_options_handler=None,
        build_only=True,
    )
    if not result or not result.result:
        raise FalServerlessError(
            "Build failed: The server did not confirm the revision. "
            "Please try again."
        )
    assert prepared.loaded.app_name
    return BuildResult(
        revision=result.result.application_id,
        app_name=prepared.loaded.app_name,
    )

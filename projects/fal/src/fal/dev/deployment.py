"""Prepare a project source for a private ``fal sandbox`` box deployment.

This deliberately stops before building or registering anything.  The caller
can use the normal prepared-deployment path after it has performed the box
ownership and replacement checks.
"""

from __future__ import annotations

from copy import copy, deepcopy
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from fal.api import IsolatedFunction, Options
from fal.api.deploy import PreparedDeployment
from fal.cli._utils import AppData
from fal.container import ContainerImage
from fal.dev import config
from fal.utils import LoadedFunction, load_function_from

if TYPE_CHECKING:
    from fal.api.client import SyncServerlessClient


_RUNTIME_HOST_OPTIONS = frozenset(
    {
        "data_mounts",
        "concurrency_buffer",
        "concurrency_buffer_perc",
        "scaling_delay",
        "volumes",
    }
)


def _private_box_options(
    options: Options,
    *,
    machine_type: str | None,
    num_gpus: int | None,
    workspace: bool,
    idle_timeout: int | None,
) -> Options:
    """Copy an app's prepared environment without inheriting its runtime access."""
    result = deepcopy(options)
    for key in _RUNTIME_HOST_OPTIONS:
        result.host.pop(key, None)
    # Omitting this field grants all default-exposed account secrets.
    result.host["secrets"] = []
    if workspace:
        # The source app's startup, health policy and traffic tuning belong to
        # its service. A workspace has a separate holder and readiness path.
        for key in (
            "metadata",
            "metrics_port",
            "health_check_config",
            "max_multiplexing",
            "setup_function",
        ):
            result.host.pop(key, None)

    # A devbox is one private runner.  Keep it stopped after deploy: the box
    # command owns the explicit start, so an interrupted deploy cannot bill.
    result.host["min_concurrency"] = 0
    result.host["max_concurrency"] = 1
    if idle_timeout is not None:
        result.host["keep_alive"] = idle_timeout * 60
    if machine_type is not None:
        result.host["machine_type"] = machine_type
    if num_gpus is not None:
        result.host["num_gpus"] = num_gpus
    return result


def _workspace_holder(host, options: Options) -> IsolatedFunction:
    """A fresh App whose only job is to keep an SDK workspace runner alive.

    Wrapping a new class is important: reusing the target's wrapper would call
    its setup and expose its routes while preparing a workspace.
    """
    import fal

    class WorkspaceHolder(fal.App):
        @fal.endpoint("/")
        def ready(self) -> dict[str, bool]:
            return {"ready": True}

    holder = fal.wrap_app(WorkspaceHolder, host=host)
    holder.options = options
    return holder


def _dockerfile_deployment(
    client: SyncServerlessClient, dockerfile: Path
) -> PreparedDeployment:
    """Load a bare Dockerfile through the same image-only path as direct apps."""
    resolved = dockerfile.expanduser().resolve()
    if not resolved.is_file():
        raise ValueError(f"no such Dockerfile: {dockerfile}")

    host = client._create_host(local_file_path=str(resolved), environment_name=None)
    image = ContainerImage.from_dockerfile(
        str(resolved), context_dir=resolved.parent, use_isolate=False
    )
    options = Options(environment={"kind": "container", "image": image.to_dict()})
    loaded = load_function_from(host, None, options=options)
    return PreparedDeployment(
        host=host,
        loaded=loaded,
        app_data=AppData(options=options),
        display_name=resolved.name,
    )


def _is_image_only(loaded: LoadedFunction) -> bool:
    return (
        loaded.function.func is None
        and loaded.function.run_entrypoint is None
        and loaded.function.options.environment.get("kind") == "container"
    )


def prepare_box(
    client: SyncServerlessClient,
    *,
    app: str | None,
    dockerfile: Path | None,
    name: str,
    serve: bool,
    owner: str,
    machine_type: str | None,
    num_gpus: int | None,
    idle_timeout: int | None = None,
) -> PreparedDeployment:
    """Resolve one source into an isolated, private box deployment.

    ``app`` follows the ordinary deployment loader, including named TOML apps
    and Python entry points.  A Dockerfile has no SDK target, so it is loaded as
    an image-only app and therefore never gains a Python wrapper.
    """
    if (app is None) == (dockerfile is None):
        raise ValueError("Specify exactly one of app or dockerfile.")
    if dockerfile is not None and serve:
        raise ValueError("A bare Dockerfile only supports workspace mode.")

    if app is not None:
        # Do not pass the private identity into this call. Named app references
        # reject name/auth overrides; applying it below also covers every loader.
        from fal.api.deploy import prepare_deployment

        source = prepare_deployment(client, app)
    else:
        assert dockerfile is not None
        source = _dockerfile_deployment(client, dockerfile)

    if source.loaded.app_name == name:
        raise ValueError("The destination matches the source app. Pick another --name.")
    target = copy(source.loaded.function)
    target.app_name = name
    target.app_auth = "private"
    target.options = _private_box_options(
        source.loaded.function.options,
        machine_type=machine_type,
        num_gpus=num_gpus,
        workspace=not serve,
        idle_timeout=idle_timeout,
    )
    loaded = replace(source.loaded, function=target, app_name=name, app_auth="private")

    if not serve:
        if _is_image_only(loaded):
            # The direct adapter owns its probe/startup options.  It must see
            # the copied options, never the source deployment's mutable object.
            from fal.dev.direct import workspace_options

            target.options = workspace_options(target.options)
        else:
            target = _workspace_holder(source.host, target.options)
            target.app_name = name
            target.app_auth = "private"
            # Do not register the source app's serialized module alongside the
            # holder: it may carry target-only metadata and imports.
            loaded = replace(
                loaded,
                function=target,
                source_code=None,
                class_name="WorkspaceHolder",
            )

    app_data = replace(
        source.app_data,
        name=name,
        auth="private",
        reset_scale=True,
        deployment_strategy="recreate",
        attach_to_deployment=None,
        message=None,
        annotations=config.box_annotations(owner),
    )
    return replace(
        source,
        loaded=loaded,
        app_data=app_data,
        display_name=name,
    )

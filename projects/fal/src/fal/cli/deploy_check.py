from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, cast

from fal.flags import bool_envvar
from fal.logging import get_logger
from fal.sdk import construct_alias

logger = get_logger(__name__)

if TYPE_CHECKING:
    from fal.api._sdist import ProgressCallback
    from fal.api.api import ResultHandler
    from fal.api.client import SyncServerlessClient
    from fal.api.deploy import DeploymentResult, PreparedDeployment
    from fal.sdk import AliasInfo

DeployCheckSource = Literal["flag", "env", "admin"]

INHERITED_SCALE_FIELDS = (
    "keep_alive",
    "max_concurrency",
    "min_concurrency",
    "concurrency_buffer",
    "concurrency_buffer_perc",
    "scaling_delay",
    "request_timeout",
    "request_start_timeout",
    "valid_regions",
)
ALL_SCALE_FIELDS = (
    "machine_types",
    "keep_alive",
    "max_concurrency",
    "min_concurrency",
    "concurrency_buffer",
    "concurrency_buffer_perc",
    "scaling_delay",
    "max_multiplexing",
    "request_timeout",
    "request_start_timeout",
    "startup_timeout",
    "valid_regions",
)
SERVER_DEFAULT_SCALE_VALUES: dict[str, Any] = {
    "keep_alive": 10,
    "max_concurrency": 2,
    "min_concurrency": 0,
    "concurrency_buffer": 0,
    "concurrency_buffer_perc": 0,
    "scaling_delay": 0,
    "max_multiplexing": 1,
    "request_timeout": 3600,
    "request_start_timeout": None,
    "startup_timeout": 600,
    "valid_regions": [],
    "machine_types": ["XS"],
}
SCALE_FIELD_LABELS = {
    "machine_types": "Machine Types",
    "keep_alive": "Keep Alive",
    "max_concurrency": "Max Concurrency",
    "min_concurrency": "Min Concurrency",
    "concurrency_buffer": "Concurrency Buffer",
    "concurrency_buffer_perc": "Concurrency Buffer %",
    "scaling_delay": "Scaling Delay",
    "max_multiplexing": "Max Multiplexing",
    "request_timeout": "Request Timeout",
    "request_start_timeout": "Request Start Timeout",
    "startup_timeout": "Startup Timeout",
    "valid_regions": "Regions",
}
DEPLOY_CHECK_FLAG_KEYS = (
    "deploy_check",
    "serverless_deploy_check",
    "require_deploy_check",
    "require_deployment_confirmation",
    "deployment_confirmation",
)


@dataclass(frozen=True)
class DeploymentDiffRow:
    label: str
    production: str
    after_deploy: str
    note: str | None = None


@dataclass(frozen=True)
class DeploymentCheckSummary:
    source: DeployCheckSource
    app_name: str
    display_name: str
    environment_name: str | None
    current_revision: str | None
    current_auth_mode: str | None
    next_auth_mode: str
    strategy: str
    attach_to_deployment: bool | None
    force_env_build: bool
    effective_changes: list[DeploymentDiffRow]
    effective_scale_values: list[DeploymentDiffRow]


def deploy_with_check(
    args,
    client: SyncServerlessClient,
    app_ref: tuple[str | None, str | None],
    *,
    force_env_build: bool,
    source: DeployCheckSource,
    result_handler: ResultHandler | None = None,
    build_result_handler: ResultHandler | None = None,
    prepare_options_handler: ProgressCallback | None = None,
    message: str | None = None,
    annotations: dict[str, str] | None = None,
) -> tuple[DeploymentResult, bool]:
    """Deploy after the pre-deploy summary. Returns the result and whether this
    was the app's first deployment."""
    from fal.api import deploy as deploy_api
    from fal.api.deploy import _validate_rolling_options

    prepared = deploy_api.prepare_deployment(
        client,
        app_ref,
        app_name=args.app_name,
        auth=args.auth,
        strategy=args.strategy,
        reset_scale=args.app_scale_settings,
        attach_to_deployment=args.attach_to_deployment,
        in_place=args.in_place,
        force_env_build=force_env_build,
        environment_name=args.env,
        message=message,
        annotations=annotations,
    )
    _validate_rolling_options(prepared.app_data)
    production_alias = _get_production_alias(
        client,
        prepared.loaded.app_name,
        environment_name=args.env,
    )
    summary = _build_deployment_check_summary(
        prepared,
        production_alias,
        source=source,
        force_env_build=force_env_build,
    )
    _render_deployment_check_summary(args.console, summary)
    run_hint = run_command_hint(app_ref, prepared.loaded.app_name, args.env)
    is_first_deploy = production_alias is None
    if is_first_deploy:
        print_first_deploy_nudge(args.console, summary.app_name, run_hint, args.env)
    _confirm_deployment(
        summary.app_name,
        console=args.console,
        assume_yes=args.yes,
    )
    try:
        result = deploy_api.execute_prepared_deployment(
            prepared,
            result_handler=result_handler,
            build_result_handler=build_result_handler,
            prepare_options_handler=prepare_options_handler,
        )
        return result, is_first_deploy
    except Exception:
        print_deploy_failure_nudge(
            args.console, run_hint, already_nudged=is_first_deploy
        )
        raise


def run_command_hint(
    app_ref: tuple[str | None, str | None] | None,
    app_name: str | None = None,
    environment_name: str | None = None,
) -> str:
    """Best-effort reconstruction of the equivalent ``fal run`` command.

    Used to point users at local validation with the same reference they just
    passed to ``fal deploy`` (a file path, ``file.py::App`` ref, or app name).
    ``environment_name`` is appended as ``--env`` so the suggested command
    targets the same environment the deploy did, not the default (``main``).
    """
    from ._utils import is_app_name

    def _base() -> str:
        if app_ref:
            file_path, func_name = app_ref
            if file_path:
                if is_app_name((file_path, func_name)):
                    return f"fal run {file_path}"
                if func_name:
                    return f"fal run {file_path}::{func_name}"
                return f"fal run {file_path}"
        if app_name:
            return f"fal run {app_name}"
        return "fal run <app>"

    hint = _base()
    if environment_name:
        hint += f" --env {environment_name}"
    return hint


def is_first_deployment(
    client: SyncServerlessClient,
    app_name: str | None,
    environment_name: str | None,
) -> bool:
    """Best-effort check for whether ``app_name`` has no production alias yet.

    Drives the first-deploy nudge and the post-deploy summary (a first deploy
    has no revision to roll out from, so ``--detach`` is a no-op there).
    Returns ``False`` if the status can't be determined, so a flaky lookup
    never blocks a deploy and never hides an in-progress rollout.
    """
    if not app_name:
        return False

    try:
        return (
            _get_production_alias(client, app_name, environment_name=environment_name)
            is None
        )
    except Exception:
        logger.warning("Failed to determine first-deploy status", exc_info=True)
        return False


def print_first_deploy_nudge(
    console, app_name: str, run_hint: str, environment_name: str | None = None
) -> None:
    """Nudge users to validate locally with ``fal run`` before a first deploy.

    First-deploy detection is per-environment, so when deploying to a non-default
    environment the message names it — the app may already exist elsewhere.
    """
    where = (
        f" to the [bold]{environment_name}[/bold] environment"
        if environment_name
        else ""
    )
    console.print(
        f"[bold cyan]Tip:[/bold cyan] This looks like the first deployment of "
        f"[bold]{app_name}[/bold]{where}."
    )
    console.print(
        "     Validate it locally first to catch import and setup() errors before "
        "they become\n     a production crashloop:"
    )
    console.print(f"       [bold]{run_hint}[/bold]")
    console.print(
        "     [dim]`fal run` boots your app on a temporary worker (running setup() "
        "and the\n     endpoints) so you can iterate without a full deploy.[/dim]"
    )
    console.print("")


def print_deploy_failure_nudge(
    console, run_hint: str, *, already_nudged: bool = False
) -> None:
    """Point users at ``fal run`` for faster local debugging after a failed deploy.

    Skipped when ``already_nudged`` is set — a first-deploy run already showed the
    ``fal run`` tip up front, so repeating it on failure would be redundant.
    """
    if already_nudged:
        return

    console.print("")
    console.print(
        "[bold yellow]Deploy failed.[/bold yellow] To debug faster, reproduce this "
        "locally first:"
    )
    console.print(f"       [bold]{run_hint}[/bold]")
    console.print(
        "     [dim]`fal run` boots your app on a temporary worker (running setup() "
        "and the\n     endpoints) so you can fix errors without repeated deploys."
        "[/dim]"
    )


def _resolve_deploy_check_source(
    args,
    client: SyncServerlessClient,
) -> DeployCheckSource | None:
    from fal.config import Config

    if getattr(args, "check", False):
        return "flag"

    if bool_envvar("FAL_DEPLOY_CHECK"):
        return "env"

    if not (client.team or Config().get_internal("team")):
        return None

    if _admin_requires_deploy_check(client):
        return "admin"

    return None


POLICY_LOOKUP_FAILED = (
    "Could not read the team's deploy check policy; requiring confirmation. "
    "Confirm the deploy when prompted, or pass --yes."
)


def _admin_requires_deploy_check(client: SyncServerlessClient) -> bool:
    from http import HTTPStatus

    import httpx
    import openapi_fal_rest.api.users.get_current_user as get_current_user
    from openapi_fal_rest.errors import UnexpectedStatus

    # Any lookup that does not return the policy fails closed: a team that
    # requires confirmation must not deploy without it because the users
    # endpoint answered 4xx/5xx or returned nothing usable.
    try:
        response = get_current_user.sync_detailed(client=client._create_rest_client())
    except (UnexpectedStatus, httpx.HTTPError, ValueError):
        logger.warning(POLICY_LOOKUP_FAILED, exc_info=True)
        return True

    if response.status_code != HTTPStatus.OK:
        logger.warning(POLICY_LOOKUP_FAILED, status_code=response.status_code)
        return True

    if response.parsed is None:
        logger.warning(POLICY_LOOKUP_FAILED, reason="empty or unparsable payload")
        return True

    return _payload_requires_deploy_check(response.parsed)


def _payload_requires_deploy_check(payload: Any) -> bool:
    for key in DEPLOY_CHECK_FLAG_KEYS:
        if _is_truthy(getattr(payload, key, None)):
            return True

    mapping = _as_mapping(payload)
    for key in DEPLOY_CHECK_FLAG_KEYS:
        if _is_truthy(mapping.get(key)):
            return True

    for container_key in ("org_config", "admin_config", "team_config", "settings"):
        nested = getattr(payload, container_key, None)
        if _nested_payload_requires_deploy_check(nested):
            return True

        if _nested_payload_requires_deploy_check(mapping.get(container_key)):
            return True

    return False


def _nested_payload_requires_deploy_check(payload: Any) -> bool:
    for key in DEPLOY_CHECK_FLAG_KEYS:
        if _is_truthy(getattr(payload, key, None)):
            return True

    mapping = _as_mapping(payload)
    for key in DEPLOY_CHECK_FLAG_KEYS:
        if _is_truthy(mapping.get(key)):
            return True
    return False


def _as_mapping(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value

    additional_properties = getattr(value, "additional_properties", None)
    if isinstance(additional_properties, dict):
        return additional_properties

    return {}


def _is_truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value

    if isinstance(value, int):
        return value != 0

    if isinstance(value, str):
        return value.strip().lower() not in {"", "0", "false", "no", "off"}

    return False


def _get_production_alias(
    client: SyncServerlessClient,
    app_name: str | None,
    *,
    environment_name: str | None = None,
) -> AliasInfo | None:
    if not app_name:
        return None

    full_alias = construct_alias(app_name, environment_name)
    for alias in client.apps.list(environment_name=environment_name):
        if alias.alias == full_alias:
            return alias

    return None


def _build_deployment_check_summary(
    prepared: PreparedDeployment,
    production_alias: AliasInfo | None,
    *,
    source: DeployCheckSource,
    force_env_build: bool,
) -> DeploymentCheckSummary:
    desired_config = _desired_scale_config(prepared)
    effective_config = _effective_scale_config(prepared, production_alias)
    effective_changes: list[DeploymentDiffRow] = []
    effective_scale_values: list[DeploymentDiffRow] = []

    if production_alias is None:
        effective_scale_values = [
            DeploymentDiffRow(
                label=SCALE_FIELD_LABELS[field],
                production="n/a",
                after_deploy=_format_setting_value(effective_config[field]),
            )
            for field in ALL_SCALE_FIELDS
        ]
    else:
        production_config = _production_scale_config(production_alias)
        for field in ALL_SCALE_FIELDS:
            production_value = production_config[field]
            effective_value = effective_config[field]
            desired_value = desired_config[field]

            if production_value != effective_value:
                effective_changes.append(
                    DeploymentDiffRow(
                        label=SCALE_FIELD_LABELS[field],
                        production=_format_setting_value(production_value),
                        after_deploy=_format_setting_value(effective_value),
                    )
                )
            elif (
                not prepared.app_data.reset_scale
                and field in INHERITED_SCALE_FIELDS
                and desired_value != production_value
            ):
                effective_changes.append(
                    DeploymentDiffRow(
                        label=SCALE_FIELD_LABELS[field],
                        production=_format_setting_value(production_value),
                        after_deploy=_format_setting_value(desired_value),
                        note="Code value will not apply without --reset-scale",
                    )
                )

    return DeploymentCheckSummary(
        source=source,
        app_name=prepared.loaded.app_name or prepared.display_name,
        display_name=prepared.display_name,
        environment_name=prepared.environment_name,
        current_revision=production_alias.revision if production_alias else None,
        current_auth_mode=production_alias.auth_mode if production_alias else None,
        next_auth_mode=prepared.loaded.app_auth or "private",
        strategy=(prepared.app_data.deployment_strategy or "rolling")
        + (" (in place)" if prepared.app_data.in_place else ""),
        attach_to_deployment=prepared.app_data.attach_to_deployment,
        force_env_build=force_env_build,
        effective_changes=effective_changes,
        effective_scale_values=effective_scale_values,
    )


def _desired_scale_config(prepared: PreparedDeployment) -> dict[str, Any]:
    host_options = prepared.loaded.function.options.host
    host_option_keys = {
        "machine_types": "machine_type",
        "valid_regions": "regions",
    }
    normalizers = {
        "machine_types": _normalize_machine_types,
        "valid_regions": _normalize_regions,
    }

    desired_config: dict[str, Any] = {}
    for field in ALL_SCALE_FIELDS:
        host_option_key = host_option_keys.get(field, field)
        value = host_options.get(host_option_key, SERVER_DEFAULT_SCALE_VALUES[field])
        if field == "request_start_timeout" and value == 0:
            value = None
        normalizer = normalizers.get(field)
        desired_config[field] = normalizer(value) if normalizer else value

    return desired_config


def _production_scale_config(production_alias: AliasInfo) -> dict[str, Any]:
    return {
        "machine_types": list(production_alias.machine_types),
        "keep_alive": production_alias.keep_alive,
        "max_concurrency": production_alias.max_concurrency,
        "min_concurrency": production_alias.min_concurrency,
        "concurrency_buffer": production_alias.concurrency_buffer,
        "concurrency_buffer_perc": production_alias.concurrency_buffer_perc,
        "scaling_delay": production_alias.scaling_delay,
        "max_multiplexing": production_alias.max_multiplexing,
        "request_timeout": production_alias.request_timeout,
        "request_start_timeout": production_alias.request_start_timeout,
        "startup_timeout": production_alias.startup_timeout,
        "valid_regions": list(production_alias.valid_regions),
    }


def _effective_scale_config(
    prepared: PreparedDeployment,
    production_alias: AliasInfo | None,
) -> dict[str, Any]:
    desired_config = _desired_scale_config(prepared)
    if production_alias is None or prepared.app_data.reset_scale:
        return desired_config

    production_config = _production_scale_config(production_alias)
    effective_config = dict(desired_config)
    for field in INHERITED_SCALE_FIELDS:
        effective_config[field] = production_config[field]

    return effective_config


def _normalize_machine_types(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]

    if isinstance(value, list):
        return [str(item) for item in value]

    default_machine_types = cast(
        list[Any], SERVER_DEFAULT_SCALE_VALUES["machine_types"]
    )
    return [str(item) for item in default_machine_types]


def _normalize_regions(value: Any) -> list[str]:
    if value is None:
        return []

    if isinstance(value, list):
        return [str(item) for item in value]

    return []


def _format_setting_value(value: Any) -> str:
    if isinstance(value, list):
        return ", ".join(value) if value else "any"

    if value is None:
        return "none"

    return str(value)


def _render_auth_line(current_auth_mode: str | None, next_auth_mode: str):
    from rich.text import Text

    rendered_current_auth = current_auth_mode or "none"
    auth_value = f"{rendered_current_auth} -> {next_auth_mode}"

    line = Text()
    line.append("Auth: ", style="bold")
    line.append(
        auth_value,
        style="red" if current_auth_mode != next_auth_mode else None,
    )
    return line


def _render_deployment_strategy_line(strategy: str):
    from rich.text import Text

    line = Text()
    line.append("Deployment strategy: ", style="bold")
    line.append(strategy, style="red" if strategy == "recreate" else "green")
    line.append(" (this deployment only)")
    return line


def _render_environment_build_cache_line(force_env_build: bool):
    from rich.text import Text

    line = Text()
    line.append("Environment build cache: ", style="bold")
    line.append(
        "disabled (--no-cache)" if force_env_build else "enabled",
        style="#ff8800" if force_env_build else "green",
    )
    return line


def _render_attach_to_deployment_line(attach_to_deployment: bool | None):
    from rich.text import Text

    if attach_to_deployment is None:
        return None

    line = Text()
    line.append("Attach to deployment: ", style="bold")
    line.append("yes" if attach_to_deployment else "no")
    return line


def _render_deployment_check_summary(console, summary: DeploymentCheckSummary) -> None:
    from fal.console.rules import print_rule

    console.print("")
    print_rule(console, f"Deployment Check: {summary.app_name}", style="yellow")
    console.print(
        f"[bold]Target:[/bold] {summary.app_name} "
        f"(env: {summary.environment_name or 'main'})"
    )
    console.print(f"[bold]Triggered by:[/bold] {summary.source}")
    console.print(
        f"[bold]Current revision:[/bold] "
        f"{summary.current_revision or 'none (first deployment)'}"
    )
    console.print(f"[bold]Source object:[/bold] {summary.display_name}")
    console.print(_render_auth_line(summary.current_auth_mode, summary.next_auth_mode))
    console.print(_render_deployment_strategy_line(summary.strategy))
    attach_line = _render_attach_to_deployment_line(summary.attach_to_deployment)
    if attach_line is not None:
        console.print(attach_line)
    console.print(_render_environment_build_cache_line(summary.force_env_build))

    if summary.effective_changes:
        console.print("")
        console.print(
            _diff_table("Effective Production Diff", summary.effective_changes)
        )
    elif summary.current_revision is not None:
        console.print("")
        console.print("[dim]No production-facing config changes detected.[/dim]")

    if summary.effective_scale_values:
        console.print("")
        console.print(
            _diff_table(
                "Effective Deployment Values",
                summary.effective_scale_values,
            )
        )

    print_rule(console, "", style="yellow")


def _diff_table(
    title: str,
    rows: list[DeploymentDiffRow],
):
    from rich.table import Table
    from rich.text import Text

    table = Table(title=title)
    table.add_column("Setting", style="bold")
    table.add_column("Production")
    table.add_column("After Deploy")

    include_note = any(row.note for row in rows)
    if include_note:
        table.add_column("Note")

    for row in rows:
        after_deploy = (
            Text(row.after_deploy, style="yellow")
            if row.note
            else Text(row.after_deploy)
        )
        values = [row.label, row.production, after_deploy]
        if include_note:
            values.append(row.note or "")
        table.add_row(*values)

    return table


def _confirm_deployment(
    app_name: str,
    *,
    console,
    assume_yes: bool = False,
) -> None:
    if assume_yes:
        return

    if not sys.stdin.isatty():
        console.print(
            f"Deploy confirmation for '{app_name}' requires interactive input. "
            "Re-run with --yes to bypass the prompt."
        )
        raise SystemExit(1)

    confirmation = input("Type 'confirm' to confirm deployment: ")
    if confirmation.strip().lower() != "confirm":
        console.print("Deployment aborted.")
        raise SystemExit(1)

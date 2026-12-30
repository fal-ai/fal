from __future__ import annotations

import argparse
import json
import time
from typing import TYPE_CHECKING

from fal.api.client import SyncServerlessClient
from fal.sdk import RunnerState, deconstruct_alias

from ._utils import get_client
from .apps import _shares
from .deploy import _command_hint, _resolve_team_and_app_ref
from .parser import FalClientParser, RefAction, add_env_argument, get_output_parser

if TYPE_CHECKING:
    from fal.sdk import AliasInfo, ApplicationInfo, FalServerlessConnection


def _current_alias(
    connection: FalServerlessConnection, app_name: str, environment_name: str | None
) -> AliasInfo | None:
    return next(
        (
            alias
            for alias in connection.list_aliases(environment_name=environment_name)
            if deconstruct_alias(alias.alias, alias.environment_name) == app_name
        ),
        None,
    )


def _stage(args):
    from rich.markup import escape

    from fal.api.deploy import build as build_api
    from fal.console.icons import get_check_icon

    from ._result_handlers import (
        CliBuildEnvironmentResultHandler,
        CliRegisterResultHandler,
    )

    team, app_ref = _resolve_team_and_app_ref(args)

    client = SyncServerlessClient(host=args.host, team=team)
    res = build_api(
        client,
        app_ref,
        app_name=args.app_name,
        force_env_build=args.no_cache,
        environment_name=args.env,
        message=args.message,
        result_handler=CliRegisterResultHandler(console=args.console),
        build_result_handler=CliBuildEnvironmentResultHandler(console=args.console),
    )

    if args.output == "json":
        args.console.print(
            json.dumps({"revision": res.revision, "app_name": res.app_name})
        )
    elif args.output == "pretty":
        args.console.print(
            f"{get_check_icon(args.console)} "
            + escape(f"Staged revision {res.revision} of {res.app_name}"),
            style="bold green",
        )
        split = _command_hint(
            f"versions deploy {res.app_name} <current>@90 {res.revision}@10",
            args.env,
            team,
        )
        promote = _command_hint(
            f"versions deploy {res.app_name} {res.revision}", args.env, team
        )
        args.console.print(
            "It is not serving traffic. Send it a share with "
            f"`{split}`, or all of it with `{promote}`.",
            style="dim",
            markup=False,
        )
    else:
        raise AssertionError(f"Invalid output format: {args.output}")


def _add_stage_parser(subparsers, parents):
    stage_help = (
        "Build a new revision of an application without serving it. "
        "The app keeps serving its current revisions."
    )
    parser = subparsers.add_parser(
        "stage",
        parents=[*parents, get_output_parser()],
        description=stage_help,
        help=stage_help,
        epilog=(
            "Examples:\n"
            "  fal versions stage\n"
            "  fal versions stage path/to/myfile.py::MyApp\n"
            "  fal versions stage my-app\n"
        ),
    )
    parser.add_argument(
        "app_ref",
        nargs="?",
        action=RefAction,
        help=(
            "Application reference. Either a file path or a file path and a "
            "function name separated by '::'. If no reference is provided, the "
            "command will look for a pyproject.toml file with a [tool.fal.apps] "
            "section and stage the application specified with the provided app name.\n"
            "File path example: path/to/myfile.py::MyApp\n"
            "App name example: my-app (configure team in pyproject.toml)\n"
        ),
    )
    parser.add_argument(
        "--app-name",
        help="Application name to stage a revision for.",
    )
    parser.add_argument(
        "--message",
        help="Freeform message to attach to this revision (e.g, 'add feature')",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Do not use the cache for the environment build.",
    )
    add_env_argument(parser)
    parser.set_defaults(func=_stage)


def _traffic(alias: AliasInfo | None, revision: str) -> str:
    if alias is None or (share := _shares(alias).get(revision)) is None:
        return ""
    return f"{share}%"


def _versions_table(revs: list[ApplicationInfo], alias: AliasInfo | None):
    from rich.table import Table

    table = Table()
    table.add_column("Revision", no_wrap=True)
    table.add_column("Traffic")
    table.add_column("Machine Type")
    table.add_column("Runners")
    table.add_column("Created")

    for rev in sorted(revs, key=lambda r: r.created_at, reverse=True):
        table.add_row(
            rev.application_id,
            _traffic(alias, rev.application_id),
            " ".join(rev.machine_types),
            str(rev.active_runners),
            str(rev.created_at),
        )

    return table


def _list(args):
    client = get_client(args.host, args.team)
    with client.connect() as connection:
        revs = connection.list_applications(args.app_name, environment_name=args.env)
        alias = _current_alias(connection, args.app_name, args.env)

    args.console.print(_versions_table(revs, alias))


def _add_list_parser(subparsers, parents):
    list_help = "List an application's revisions and the traffic each one gets."
    parser = subparsers.add_parser(
        "list",
        description=list_help,
        help=list_help,
        parents=parents,
    )
    parser.add_argument("app_name", help="Application name.")
    add_env_argument(parser)
    parser.set_defaults(func=_list)


def _status(args):
    from rich.table import Table

    client = get_client(args.host, args.team)
    with client.connect() as connection:
        alias = _current_alias(connection, args.app_name, args.env)
    if alias is None:
        raise ValueError(f"Application '{args.app_name}' not found")

    current = alias.revision
    shares = sorted(
        _shares(alias).items(), key=lambda item: (item[0] != current, -item[1])
    )
    if args.output == "json":
        args.console.print(
            json.dumps(
                {
                    "app_name": args.app_name,
                    "current": current,
                    "traffic": dict(shares),
                }
            )
        )
    elif args.output == "pretty":
        table = Table()
        table.add_column("Revision", no_wrap=True)
        table.add_column("Traffic")
        table.add_column("Current")
        for revision, share in shares:
            table.add_row(
                revision,
                f"{share}%",
                "yes" if revision == current else "",
            )
        args.console.print(table)
    else:
        raise AssertionError(f"Invalid output format: {args.output}")


def _add_status_parser(subparsers, parents):
    status_help = (
        "Show the revisions an application serves now, the traffic each one "
        "gets, and the current revision that rollback returns to."
    )
    parser = subparsers.add_parser(
        "status",
        description=status_help,
        help=status_help,
        parents=[*parents, get_output_parser()],
    )
    parser.add_argument("app_name", help="Application name.")
    add_env_argument(parser)
    parser.set_defaults(func=_status)


def _revision_weight(value: str) -> tuple[str, int | None]:
    revision, sep, weight = value.partition("@")
    if not sep:
        return revision, None
    if not weight.isdigit() or not 0 <= int(weight) <= 100:
        raise argparse.ArgumentTypeError(
            f"'{value}' must be <revision>@<percent>, with a percent from 0 to 100"
        )
    return revision, int(weight)


_READY_STATES = {RunnerState.IDLE, RunnerState.RUNNING}
_POLL_SECONDS = 2


def _serves(alias: AliasInfo | None, revision: str) -> bool:
    return alias is not None and (
        alias.revision == revision or revision in alias.revisions
    )


def _follow_rollout(
    args,
    connection: FalServerlessConnection,
    alias_info: AliasInfo,
    detach: bool,
    done: str,
) -> None:
    from fal.console.icons import get_check_icon

    console = args.console
    shares = _shares(alias_info)
    console.print(f"Application: {args.app_name}")
    for revision, share in shares.items():
        current = " (current)" if revision == alias_info.revision else ""
        console.print(f"- {revision} {share}%{current}")

    runners = connection.list_alias_runners(args.app_name, environment_name=args.env)
    if not runners:
        console.print("No runners are up. Each revision starts on its first request.")
    elif detach:
        runners_hint = _command_hint(
            f"apps runners {args.app_name}", args.env, args.team
        )
        console.print(
            f"Runners start in the background. Check with `{runners_hint}`.",
            markup=False,
        )
        return
    else:
        ready = {r.revision for r in runners if r.state in _READY_STATES}
        waiting = set(shares) - ready
        for revision in sorted(waiting):
            console.print(f"Starting runner for revision {revision}.")
        while waiting:
            time.sleep(_POLL_SECONDS)
            alias = _current_alias(connection, args.app_name, args.env)
            runners = connection.list_alias_runners(
                args.app_name, environment_name=args.env
            )
            ready = {r.revision for r in runners if r.state in _READY_STATES}
            for revision in sorted(waiting):
                if revision in ready:
                    console.print(f"Runner for revision {revision} up.")
                    waiting.discard(revision)
                elif not _serves(alias, revision):
                    raise RuntimeError(
                        f"Revision {revision} was removed from {args.app_name} "
                        "before its runner came up, most likely because its "
                        "setup failed"
                    )

    console.print(f"{get_check_icon(console)} {done}", style="bold green")


def _deploy(args):
    client = get_client(args.host, args.team)
    with client.connect() as connection:
        if len(args.revisions) == 1:
            revision, weight = args.revisions[0]
            if weight not in (None, 100):
                raise ValueError(
                    f"A single revision gets all traffic; drop @{weight} or "
                    "list the other revisions of the split"
                )
            alias_info = connection.create_alias(
                args.app_name, revision, None, environment_name=args.env
            )
        else:
            revisions = {r: w for r, w in args.revisions if w is not None}
            if len(revisions) != len(args.revisions):
                raise ValueError(
                    "Give every revision of a split a percent, once each, "
                    "e.g. v1@90 v2@10"
                )
            total = sum(revisions.values())
            if total != 100:
                raise ValueError(f"Percents must add up to 100, not {total}")

            current = _current_alias(connection, args.app_name, args.env)
            if current is None:
                raise ValueError(
                    f"{args.app_name} has no current revision yet; deploy one "
                    "revision alone first"
                )
            if current.revision not in revisions:
                raise ValueError(
                    f"A split must include the current revision {current.revision}, "
                    "which rollback returns to. Deploy a revision alone to make it "
                    "current."
                )
            alias_info = connection.create_alias(
                args.app_name,
                current.revision,
                None,
                environment_name=args.env,
                revisions=revisions,
            )
        _follow_rollout(
            args, connection, alias_info, args.detach, "Deployed successfully"
        )


def _add_deploy_parser(subparsers, parents):
    deploy_help = (
        "Set which revisions of an application serve traffic. Every call gives "
        "the whole split. A single revision gets all traffic and becomes the "
        "current revision; a split must include the current revision."
    )
    parser = subparsers.add_parser(
        "deploy",
        description=deploy_help,
        help=deploy_help,
        parents=parents,
        epilog=(
            "Examples:\n"
            "  fal versions deploy my-app <current>@90 <staged>@10\n"
            "  fal versions deploy my-app <staged>\n"
        ),
    )
    parser.add_argument("app_name", help="Application name.")
    parser.add_argument(
        "revisions",
        nargs="+",
        type=_revision_weight,
        metavar="revision[@percent]",
        help="Revisions to serve, each with its percent of traffic.",
    )
    parser.add_argument(
        "--detach",
        action="store_true",
        help="Return once the split is saved, without waiting for runners.",
    )
    add_env_argument(parser)
    parser.set_defaults(func=_deploy)


def _rollback(args):
    client = get_client(args.host, args.team)
    with client.connect() as connection:
        current = _current_alias(connection, args.app_name, args.env)
        if current is None:
            raise ValueError(f"Application '{args.app_name}' not found")
        if not current.revisions:
            raise ValueError(
                f"{args.app_name} is not split; it only serves {current.revision}"
            )
        alias_info = connection.create_alias(
            args.app_name, current.revision, None, environment_name=args.env
        )
        _follow_rollout(args, connection, alias_info, False, "Rolled back successfully")


def _add_rollback_parser(subparsers, parents):
    rollback_help = (
        "End an application's split, sending all traffic back to its current "
        "revision."
    )
    parser = subparsers.add_parser(
        "rollback",
        description=rollback_help,
        help=rollback_help,
        parents=parents,
    )
    parser.add_argument("app_name", help="Application name.")
    add_env_argument(parser)
    parser.set_defaults(func=_rollback)


def add_parser(main_subparsers, parents):
    versions_help = "Stage revisions of an application and split traffic across them."
    parser = main_subparsers.add_parser(
        "versions",
        description=versions_help,
        help=versions_help,
        parents=parents,
    )

    subparsers = parser.add_subparsers(
        title="Commands",
        metavar="command",
        required=True,
    )

    parents = [*parents, FalClientParser(add_help=False)]

    _add_stage_parser(subparsers, parents)
    _add_list_parser(subparsers, parents)
    _add_status_parser(subparsers, parents)
    _add_deploy_parser(subparsers, parents)
    _add_rollback_parser(subparsers, parents)

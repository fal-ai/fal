from __future__ import annotations

import json

from fal.api.client import SyncServerlessClient

from .deploy import _apps_command_hint, _resolve_team_and_app_ref
from .parser import FalClientParser, RefAction, add_env_argument, get_output_parser


def _build(args):
    from fal.api.deploy import build as build_api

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
        auth=args.auth,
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
        from rich.markup import escape

        from fal.console.icons import get_check_icon

        args.console.print(
            f"{get_check_icon(args.console)} "
            + escape(f"Built revision {res.revision} of {res.app_name}"),
            style="bold green",
        )
        canary = _apps_command_hint(
            f"canary {res.app_name} {res.revision} --weight 10", args.env, team
        )
        promote = _apps_command_hint(
            f"set-rev {res.app_name} {res.revision}", args.env, team
        )
        args.console.print(
            "It is not serving traffic. Send it a share with "
            f"`{canary}`, or all of it with `{promote}`.",
            style="dim",
            markup=False,
        )
    else:
        raise AssertionError(f"Invalid output format: {args.output}")


def add_parser(main_subparsers, parents):
    from fal.sdk import ALIAS_AUTH_MODES

    build_help = (
        "Build a new revision of an application without deploying it. "
        "The app keeps serving its current revision."
    )

    epilog = (
        "Examples:\n"
        "  fal build\n"
        "  fal build path/to/myfile.py::MyApp\n"
        "  fal build my-app\n"
    )

    parser = main_subparsers.add_parser(
        "build",
        parents=[
            *parents,
            get_output_parser(),
            FalClientParser(add_help=False),
        ],
        description=build_help,
        help=build_help,
        epilog=epilog,
    )

    parser.add_argument(
        "app_ref",
        nargs="?",
        action=RefAction,
        help=(
            "Application reference. Either a file path or a file path and a "
            "function name separated by '::'. If no reference is provided, the "
            "command will look for a pyproject.toml file with a [tool.fal.apps] "
            "section and build the application specified with the provided app name.\n"
            "File path example: path/to/myfile.py::MyApp\n"
            "App name example: my-app (configure team in pyproject.toml)\n"
        ),
    )
    parser.add_argument(
        "--app-name",
        help="Application name to build for.",
    )
    parser.add_argument(
        "--auth",
        choices=ALIAS_AUTH_MODES,
        help="Application authentication mode.",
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

    parser.set_defaults(func=_build)

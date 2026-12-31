from __future__ import annotations

import json
from http import HTTPStatus

import httpx

from .parser import FalClientParser, get_output_parser


def _queue_size(args):
    from fal.api.client import SyncServerlessClient
    from fal.api.deploy import _get_user

    client = SyncServerlessClient(host=args.host, team=args.team)._create_rest_client()
    user = _get_user(client)

    url = f"{client.base_url}/applications/{user.username}/{args.app_name}/queue"
    headers = client.get_headers()

    if args.by_user is True:
        url += "?by_user=true"

    with httpx.Client(base_url=client.base_url, headers=headers, timeout=300) as c:
        resp = c.get(url)

    if resp.status_code != HTTPStatus.OK:
        try:
            detail = resp.json().get("detail", resp.text)
        except Exception:
            detail = resp.text
        raise RuntimeError(f"Failed to get queue size: {detail}")

    data = resp.json()
    size = data.get("size", data.get("queue_size", 0))
    in_progress = data.get("in_progress")

    if args.output == "json":
        output = {"size": size}

        if in_progress is not None:
            output["in_progress"] = in_progress

        if data.get("by_user") is not None:
            output["by_user"] = data["by_user"]

        args.console.print(json.dumps(output))
    else:
        if data.get("by_user") is not None and size > 0:
            from rich.table import Table

            table = Table()
            table.add_column("Name", no_wrap=True)
            table.add_column("Count")

            for user, count in data["by_user"].items():
                table.add_row(user, str(count))

            args.console.print(table)

        args.console.print(f"Total queue size: {size}")
        if in_progress is not None:
            args.console.print(
                f"Active requests: {in_progress} "
                "(including requests waiting for a runner)"
            )


def _queue_flush(args):
    from fal.api.client import SyncServerlessClient
    from fal.api.deploy import _get_user
    from fal.flags import FAL_QUEUE_RUN_HOST

    client = SyncServerlessClient(host=args.host, team=args.team)._create_rest_client()
    user = _get_user(client)
    caller_user_id = args.caller_user_id

    url = f"{client.base_url}/applications/{user.username}/{args.app_name}/queue"
    headers = client.get_headers()

    with httpx.Client(base_url=client.base_url, headers=headers, timeout=300) as c:
        resp = c.delete(
            url, params={"caller_user_id": caller_user_id} if caller_user_id else None
        )

    if resp.status_code != HTTPStatus.OK:
        try:
            detail = resp.json().get("detail", resp.text)
        except Exception:
            detail = resp.text
        raise RuntimeError(f"Failed to flush queue: {detail}")

    cancel_url = (
        f"https://{FAL_QUEUE_RUN_HOST}/{user.username}/{args.app_name}"
        "/requests/<request-id>/cancel"
    )
    args.console.print(
        "Waiting requests flushed. Running requests are not cancelled. "
        "On older servers, requests waiting for a runner may survive. "
        f"Cancel one by request ID with PUT {cancel_url}."
    )


def add_parser(main_subparsers, parents):
    queue_help = "Manage application queues."
    parser = main_subparsers.add_parser(
        "queue",
        description=queue_help,
        help=queue_help,
        parents=parents,
    )

    subparsers = parser.add_subparsers(
        title="Commands",
        metavar="command",
        required=True,
        parser_class=FalClientParser,
    )

    size_help = "Show waiting queue size and active requests (including runner waits)."
    size_parser = subparsers.add_parser(
        "size",
        description=size_help,
        help=size_help,
        parents=[*parents, get_output_parser()],
    )
    size_parser.add_argument(
        "app_name",
        help="Application name (do not prefix with owner).",
    )
    size_parser.add_argument(
        "--by-user",
        action="store_true",
        default=False,
        help="Group waiting queue size by user.",
    )
    size_parser.set_defaults(func=_queue_size)

    flush_help = (
        "Flush waiting requests (including scheduled retries). Running requests "
        "are not cancelled; on older servers, requests waiting for a runner may "
        "survive. Cancel a single request by ID with PUT "
        "/<owner>/<app>/requests/<request-id>/cancel."
    )
    flush_parser = subparsers.add_parser(
        "flush",
        description=flush_help,
        help=flush_help,
        parents=parents,
    )
    flush_parser.add_argument(
        "app_name",
        help="Application name.",
    )
    flush_parser.add_argument(
        "--caller-user-id",
        default=None,
        type=str,
        help=(
            "Only flush waiting requests from this user ID. "
            "If not provided, all waiting requests are flushed."
        ),
    )
    flush_parser.set_defaults(func=_queue_flush)

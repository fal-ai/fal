"""Every `fal sandbox` argument definition.

`fal` builds all parsers on each run, so this module imports nothing heavy. A
command's handler (`cmd_<name>` in box.py, dash.py or view.py) is only imported
once that command runs.
"""

from __future__ import annotations

import argparse
import functools
import importlib
import sys
from typing import Callable

from fal.cli.parser import FalClientParser
from fal.dev import config
from fal.dev.errors import (
    EXIT_AUTH,
    EXIT_INTERRUPTED,
    EXIT_NO_BOX,
    EXIT_USAGE,
    DevError,
)

EXPERIMENTAL = "(experimental) "

# `up` may build the image, deploy and wait for a machine; a proxy start only
# wakes a deployed box.
UP_TIMEOUT = 1800
PROXY_START_TIMEOUT = 900

NAME_HELP = "Sandbox name (default: this folder's sandbox)"
TEAM_HELP = "Team the sandbox runs as (remembered per sandbox)"
SSH_CONFIG_TEAM_HELP = (
    "Write --team into the entry's ProxyCommand. Nothing is remembered until "
    "ssh-proxy runs."
)
# Each command's --yes skips one thing; the help names it.
YES_DEPLOY_HELP = (
    "Skip the confirmation before deploying into a team that has production "
    "apps (needed without a terminal)."
)
YES_DOWN_HELP = (
    "Skip the confirmation when the GPU is busy or a job is running (needed "
    "without a terminal)."
)
YES_DESTROY_HELP = (
    "Skip typing the sandbox name to confirm the delete (needed without a "
    "terminal). Requires --name."
)
VERBOSE_HELP = "Show more detail, such as the account the sandbox runs as."
JSON_HELP = "Print the result as one JSON object on stdout (errors too)."

# Each dashboard refresh is a runner exec; faster only loads the box and the API.
MIN_INTERVAL = 1.0

EXEC_DESCRIPTION = """\
Run one command on the sandbox: fal sandbox exec -- nvidia-smi

The words after -- run as one program, not through a shell, so pipes, && and ;
need bash -c. Output streams as it arrives (use python -u for python).
"""

DASH_DESCRIPTION = (
    "Live dashboard for a running sandbox: GPU, idle shutdown, connections, /work and "
    "recent logs. Keys: s shell, h hold, d down, q quit. Watching "
    "does not keep the sandbox awake."
)

ENV_NOTE = (
    "--secret passes a team secret by name (create it with `fal secrets set`); "
    "values are never shown. --set-env values are stored in the sandbox's settings, "
    "so use --secret for anything sensitive."
)

STARSHIP_HELP = (
    "Use your local starship prompt on the sandbox (copies your starship.toml into "
    "the sandbox's settings, so keep secrets out of it). Not remembered across deploys."
)

NAME_RULES = (
    "Which sandbox and team\n"
    "  Sandbox:  --name, else the sandbox this folder last used (remembered once\n"
    f"            it exists), else ${config.ENV_DEFAULT_NAME}, else your OS username\n"
    "            (lowercased, other characters become dashes, 40 characters at\n"
    "            most). Names use lowercase letters, digits and dashes; the app\n"
    f"            is {config.APP_PREFIX}<name> ({config.LEGACY_APP_PREFIX}<name> for\n"
    "            a sandbox made before the rename).\n"
    "  Team:     --team, else the team remembered for the sandbox, else your\n"
    "            personal account. `fal account set` never applies to a sandbox.\n"
    "            Under an API key the key's own account is used and --team is\n"
    "            ignored.\n"
    "  State is kept in ~/.fal/dev on this machine."
)

EXIT_CODES = (
    "Exit codes\n"
    "  0 ok, 1 error, 2 usage, 3 sandbox not found or stopped, 4 auth or team,\n"
    "  5 timeout, 130 interrupted with Ctrl-C. `exec` returns the remote\n"
    "  command's own code. With --json, a failure also prints\n"
    '  {"error": {"title", "message", "fixes"}} on stdout.'
)

QUICK_START = (
    "Quick start\n"
    "  fal sandbox up           start your sandbox (creates it the first time)\n"
    "  fal sandbox shell        open a shell on it\n"
    "  fal sandbox down         save /work and stop it (stops billing)"
)


def examples(*rows: tuple[str, str], notes: str = "") -> str:
    """An `examples:` epilog: (command, what it does) rows, then optional notes."""
    width = max(len(command) for command, _ in rows)
    lines = [f"  {command.ljust(width)}   {what}" for command, what in rows]
    text = "examples:\n" + "\n".join(lines)
    return f"{text}\n\n{notes}" if notes else text


def box_name(value: str) -> str:
    if not config.NAME_PATTERN.fullmatch(value):
        raise argparse.ArgumentTypeError(
            f"{value!r} is not a valid sandbox name: use lowercase letters, digits and "
            f"dashes (set one with --name or ${config.ENV_DEFAULT_NAME})"
        )
    return value


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return number


NETWORK_NOTE = (
    "Behind a corporate proxy: set HTTPS_PROXY (an http:// URL) and NO_PROXY; "
    "for a custom CA, SSL_CERT_FILE."
)


def env_name(value: str) -> str:
    # Never echo the argument: `--secret NAME=value` is an easy slip, and the
    # value would land in terminals and CI logs.
    if not config.ENV_VAR_PATTERN.fullmatch(value):
        raise argparse.ArgumentTypeError(
            "expected a NAME of letters, digits and underscores (no '=' or value)"
        )
    try:
        return config.check_env_name(value, "name")
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


def env_pair(value: str) -> tuple[str, str]:
    name, sep, text = value.partition("=")
    if not sep:
        raise argparse.ArgumentTypeError("expected KEY=VALUE")
    return env_name(name), text


def add_user_env_arguments(p: argparse.ArgumentParser, *, removable: bool) -> None:
    """--secret and --set-env (and, on deploy, their --unset-* counterparts).

    On `up` these apply only when the box is created; its epilog says so once.
    """
    kept = " Remembered for later deploys." if removable else ""
    p.add_argument(
        "--secret",
        action="append",
        default=[],
        metavar="NAME",
        type=env_name,
        help=(
            "Give the sandbox a team secret, by name (repeatable), e.g. HF_TOKEN; "
            f"create it with `fal secrets set`.{kept}"
        ),
    )
    p.add_argument(
        "--set-env",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        type=env_pair,
        help=(
            "Set an environment variable on the sandbox (repeatable; not for "
            f"secrets).{kept}"
        ),
    )
    if not removable:
        return
    p.add_argument(
        "--unset-secret",
        action="append",
        default=[],
        metavar="NAME",
        help=(
            "Stop giving the sandbox this secret (repeatable). The secret itself "
            "stays."
        ),
    )
    p.add_argument(
        "--unset-env",
        action="append",
        default=[],
        metavar="KEY",
        help="Stop setting this environment variable on the sandbox (repeatable).",
    )


def interval(value: str) -> float:
    seconds = float(value)
    if seconds < MIN_INTERVAL:
        raise argparse.ArgumentTypeError(f"must be at least {MIN_INTERVAL:g} seconds")
    return seconds


class DevParser(FalClientParser):
    """A `fal sandbox` parser: its own usage and a `try:` fix on a parse error."""

    def error(self, message):
        _parse_error(self, message)


def _parse_fixes(parser: argparse.ArgumentParser, message: str) -> list:
    import difflib
    import re

    fixes = []
    wrong = re.search(r"invalid choice: '([^']+)'", message)
    if wrong:
        names = [
            name
            for action in parser._actions
            if isinstance(action.choices, dict)
            for name in action.choices
        ]
    else:
        wrong = re.search(r"unrecognized arguments: (--[^\s=]+)", message)
        names = [o for a in parser._actions for o in a.option_strings]
    if wrong:
        # Strict enough that an unrelated word ("bogus") suggests nothing.
        close = difflib.get_close_matches(wrong.group(1), names, n=1, cutoff=0.75)
        if close:
            fixes.append((f"{parser.prog} {close[0]}", "did you mean this?"))
    fixes.append((f"{parser.prog} --help", "see the options and examples"))
    return fixes


def _parse_error(parser: argparse.ArgumentParser, message: str) -> None:
    """Show a parse error with the command's own usage, then exit 2."""
    from fal.dev.cli import error_panel

    exc = DevError(
        message,
        title=parser.prog,
        fixes=_parse_fixes(parser, message),
        code=EXIT_USAGE,
        usage=parser.format_usage(),
    )
    if "--json" in sys.argv[1:]:
        print(error_panel.as_json(exc, parser.prog))
    error_panel.show(exc, _stderr_console())
    parser.exit(EXIT_USAGE)


def _command(
    module: str, handler: str, command: str | None = None
) -> Callable[[argparse.Namespace], object]:
    """A command that imports its handler `cmd_<handler>` when it runs.

    `command` names it in error panels. Failures become an error panel on
    stderr and the error's exit code (and a JSON error object on stdout under
    --json); Ctrl-C exits 130.
    """

    def run(args: argparse.Namespace) -> object:
        err = _stderr_console()
        if args is not None:
            args.err = err
            # ssh-proxy is spoken to by ssh entries written before the rename;
            # a note there would land in every ssh session's output.
            if getattr(args, LEGACY_FLAG, False) and handler != "ssh_proxy":
                err.print(LEGACY_NOTE, highlight=False)
        implementation = importlib.import_module(f"fal.dev.cli.{module}")
        try:
            return getattr(implementation, f"cmd_{handler}")(args)
        except DevError as exc:
            return _fail(args, exc, command, err)
        except KeyboardInterrupt:
            err.print("interrupted", highlight=False)
            return EXIT_INTERRUPTED
        except Exception as exc:
            wrapped = known_failure(exc)
            if wrapped is None:
                raise
            wrapped.__cause__ = exc
            return _fail(args, wrapped, command, err)

    run.__name__ = f"{module}.{handler}"
    return run


def _stderr_console():
    from rich.console import Console

    return Console(stderr=True, soft_wrap=True)


def known_failure(exc: Exception) -> DevError | None:
    """Logged out, box not deployed or host unreachable, as a DevError; else None."""
    return _not_logged_in(exc) or _not_deployed(exc) or _unreachable(exc)


def _not_logged_in(exc: Exception) -> DevError | None:
    from fal.exceptions.auth import UnauthenticatedException

    if not isinstance(exc, UnauthenticatedException):
        return None
    return DevError(
        "you are not logged in, and no API key is set",
        title="not logged in",
        fixes=[
            ("fal auth login", "log in with your browser"),
            ("fal profile key", "or set an API key"),
        ],
        code=EXIT_AUTH,
    )


def _not_deployed(exc: Exception) -> DevError | None:
    """The platform's NOT_FOUND for the box's app, said in box terms."""
    import re

    import grpc

    if not (
        isinstance(exc, grpc.RpcError)
        and callable(getattr(exc, "code", None))
        and exc.code() == grpc.StatusCode.NOT_FOUND
        and "Application" in (exc.details() or "")
    ):
        return None
    found = re.search(r"'name': '([^']+)'", exc.details())
    app = found.group(1) if found else ""
    name = config.box_name_of(app) if app else None
    flag = f" --name {name}" if name else ""
    return DevError(
        f"sandbox {name} is not deployed" if name else "this sandbox is not deployed",
        title="no such sandbox",
        fixes=[
            (f"fal sandbox up{flag}", "create and start it"),
            ("fal sandbox list", "see your sandboxes"),
        ],
        code=EXIT_NO_BOX,
    )


def _fail(
    args: argparse.Namespace | None, exc: DevError, command: str | None, err
) -> int:
    """Show a failure on stderr, plus a JSON error object on stdout under --json."""
    from fal.dev.cli import error_panel

    if args is not None and getattr(args, "json", False) is True:
        args.console.print_json(error_panel.as_json(exc, command))
    error_panel.show(exc, err, command)
    return exc.code


def _hold_hours(text: str) -> float:
    """Hours from `2`, `0.5`, `30m` or `2h`."""
    value = text.strip().lower()
    scale = 1.0
    if value.endswith("m"):
        value, scale = value[:-1], 1 / 60
    elif value.endswith("h"):
        value = value[:-1]
    try:
        return float(value) * scale
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"{text!r} is not a duration; use hours (2, 0.5) or 30m, 2h"
        ) from None


def _add_take_over(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--take-over",
        action="store_true",
        help=(
            "Deploy over a sandbox that another owner created. Without it a deploy "
            "refuses; owners are recorded on each deploy."
        ),
    )


def _unreachable(exc: Exception) -> DevError | None:
    """A connect failure that no `fal sandbox` call wrapped, with host and proxy."""
    from urllib.error import HTTPError, URLError
    from urllib.parse import urlsplit

    import grpc
    import httpx

    from fal import flags
    from fal._proxy import https_proxy_for, unreachable_message
    from fal.exceptions import FalServerlessException

    if isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout, httpx.ProxyError)):
        try:
            host = exc.request.url.host
        except RuntimeError:
            host = "fal"
        message = unreachable_message(host, exc)
    elif (
        isinstance(exc, grpc.RpcError)
        and callable(getattr(exc, "code", None))
        and exc.code() == grpc.StatusCode.UNAVAILABLE
    ):
        host = flags.GRPC_HOST.partition(":")[0]
        if https_proxy_for(host) is None:
            # Not proxied: `fal`'s own handler already explains UNAVAILABLE.
            return None
        message = unreachable_message(host, exc.details())
    elif (
        isinstance(exc, FalServerlessException)
        and isinstance(exc.__context__, URLError)
        and not isinstance(exc.__context__, HTTPError)
    ):
        # The account lookup could not connect and already wrote the message
        # (fal.auth); an HTTP error answer is not a network problem.
        host = urlsplit(flags.REST_URL).hostname or flags.REST_URL
        message = str(exc)
    else:
        return None
    proxied = https_proxy_for(host) is not None
    return DevError(
        message,
        title="the proxy is not reachable" if proxied else "the network is unreachable",
    )


def _add_yes(parser: argparse.ArgumentParser, help_text: str) -> None:
    parser.add_argument("--yes", action="store_true", help=help_text)


def _add_json(parser: argparse.ArgumentParser, help_text: str = JSON_HELP) -> None:
    parser.add_argument("--json", action="store_true", help=help_text)


def add(
    subparsers,
    module: str,
    parents: list,
    cmd: str,
    help_text: str,
    *,
    handler: str | None = None,
    extra_parents: tuple = (),
    team_help: str | None = None,
    **kwargs,
) -> argparse.ArgumentParser:
    """Add command `cmd`, run by `cmd_<handler>` (default: the command's name)."""
    kwargs.setdefault("description", help_text)
    if team_help is None:
        team_help = TEAM_HELP
    parser = subparsers.add_parser(
        cmd,
        help=help_text,
        parents=[*parents, *extra_parents],
        team_help=team_help,
        **kwargs,
    )
    parser.set_defaults(
        func=_command(module, handler or cmd.replace("-", "_"), parser.prog)
    )
    return parser


def _group(subparsers, cmd: str, help_text: str, parents: list, **kwargs):
    """Add a command that only holds subcommands; returns their subparsers."""
    kwargs.setdefault("description", help_text)
    parser = subparsers.add_parser(
        cmd, help=help_text, parents=parents, team_help=TEAM_HELP, **kwargs
    )
    return parser.add_subparsers(
        title="Commands",
        metavar="command",
        dest=f"{cmd}_cmd",
        required=True,
        parser_class=DevParser,
    )


def _name_parser(
    help_text: str, type_=None, *, verbose: bool = True
) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--name", type=type_, help=help_text)
    if verbose:
        parser.add_argument("-v", "--verbose", action="store_true", help=VERBOSE_HELP)
    return parser


def _preview_parser() -> argparse.ArgumentParser:
    """Flags for showing image and video results inline (fal.dev.media.preview)."""
    parser = argparse.ArgumentParser(add_help=False)
    group = parser.add_argument_group("Preview")
    group.add_argument(
        "--preview",
        action="store_true",
        default=None,
        help=(
            "Show image and video results inline in the terminal (default: on "
            "when it is a terminal; $FAL_SANDBOX_PREVIEW=kitty|iterm|sixel|blocks|off "
            "forces a protocol)."
        ),
    )
    group.add_argument(
        "--no-preview",
        dest="preview",
        action="store_false",
        help="Only print where results were saved.",
    )
    group.add_argument(
        "--play",
        action="store_true",
        help="Loop a small preview of video results (kitty, iTerm2, WezTerm).",
    )
    return parser


def _project_flags(parser, *, up: bool = False) -> None:
    source = parser.add_mutually_exclusive_group()
    # Positional like `fal deploy`, so swapping the command is the whole change.
    source.add_argument(
        "app",
        nargs="?",
        metavar="APP",
        help=(
            "A fal app name or file.py::Class, as for `fal deploy` (default: the "
            "app in this folder's pyproject.toml or fal.sandbox.toml; `.` means "
            "the same)."
        ),
    )
    source.add_argument(
        "--classic", action="store_true", help="Skip project discovery."
    )
    sandbox = ["--sandbox", "--dockerfile"] if up else ["--sandbox"]
    source.add_argument(
        *sandbox,
        metavar="DOCKERFILE",
        help="Start a standalone Dockerfile workspace (requires python3).",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--workspace",
        action="store_false",
        dest="serve",
        default=None,
        help="Keep the app stopped for interactive development.",
    )
    mode.add_argument(
        "--serve",
        action="store_true",
        default=None,
        help=(
            "Run the project's service privately. A served project may set "
            "idle_timeout in fal.sandbox.toml for request-idle shutdown."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview source selection without login, app imports or deployment.",
    )


def _add_box_commands(subparsers, parents) -> None:
    box = _name_parser(NAME_HELP, box_name)
    # `up` has its own --verbose (the whole deploy log).
    box_up = _name_parser(NAME_HELP, box_name, verbose=False)
    add_box = functools.partial(add, subparsers, "box", [*parents, box])
    no_save_help = (
        f"Skip saving {config.LOCAL_WORK} first; changes since the last save are lost."
    )
    # What keeps a box from idle shutdown; stated once, in the hold help.
    activity = (
        "Idle shutdown counts terminal input, a connected SSH client or editor, "
        "GPU use of 10% or more, Claude sessions and holds as activity."
    )

    p = add_box(
        "deploy",
        "Build the image and (re)deploy your sandbox as a private app. Ends open "
        "shells.",
        description=(
            "Build the image and (re)deploy your sandbox as a private app. Ends open "
            f"shells.\n\n{ENV_NOTE}"
        ),
        epilog=examples(
            ("fal sandbox deploy", "redeploy with the current settings"),
            (
                "fal sandbox deploy --machine-type GPU-H100",
                "switch the machine type (restarts the sandbox)",
            ),
            ("fal sandbox deploy --secret HF_TOKEN", "give the sandbox a secret"),
        ),
    )
    _project_flags(p)
    _add_json(p, "Print the --dry-run deployment preview as JSON.")
    p.add_argument(
        "--machine-type",
        type=config.machine_type_name,
        help=(
            "Machine type, e.g. GPU-H100 "
            f"(default: the current one, else {config.DEFAULT_GPU}). "
            f"Limited by ${config.ENV_ALLOWED_MACHINES} (comma list); "
            "a client-side guardrail, not enforcement."
        ),
    )
    p.add_argument(
        "--num-gpus",
        type=positive_int,
        default=None,
        help=(
            "GPUs per sandbox (default: app setting or 1). Capped by "
            f"${config.ENV_MAX_GPUS}; a client-side guardrail, not enforcement."
        ),
    )
    p.add_argument(
        "--idle-minutes",
        type=positive_int,
        default=None,
        help=(
            "Minutes without input or GPU use before the sandbox stops itself "
            f"(default: {config.DEFAULT_IDLE_MINUTES}); CPU sandboxes count input "
            "only. "
            "A GPU sandbox "
            "whose GPUs cannot be queried never stops itself: stop it with "
            "`fal sandbox down`."
        ),
    )
    p.add_argument("--no-save", action="store_true", help=no_save_help)
    p.add_argument(
        "--claude",
        action="store_true",
        help=(
            "Run `claude remote-control` on the sandbox, to use it from the Claude app "
            "(not remembered)."
        ),
    )
    p.add_argument("--starship", action="store_true", help=STARSHIP_HELP)
    p.add_argument(
        "--dockerfile",
        help=(
            "Build the sandbox from your own Dockerfile. It replaces the default "
            "image, so start from a copy of the default Dockerfile "
            "(fal/dev/remote/Dockerfile). Remembered on this machine for later "
            "deploys; `--dockerfile default` goes back to the default image."
        ),
    )
    add_user_env_arguments(p, removable=True)
    _add_yes(p, YES_DEPLOY_HELP)
    _add_take_over(p)
    p.add_argument(
        "--team-data",
        action="store_true",
        help=(
            "Mount the team-shared /data instead of the sandbox's own volume (not "
            "remembered: pass it on every deploy)."
        ),
    )

    p = add(
        subparsers,
        "box",
        [*parents, box_up],
        "up",
        "Start the sandbox (deploying it the first time) and wait until ready.",
        epilog=examples(
            ("fal sandbox up", "start this folder's sandbox"),
            (
                "fal sandbox up --dry-run",
                "preview fal.sandbox.toml or a single fal app",
            ),
            (
                "fal sandbox up path/to/app.py::MyApp",
                "a sandbox of an app, like `fal deploy path/to/app.py::MyApp`",
            ),
            ("fal sandbox up demo --serve", "start the app on a private sandbox"),
            (
                "fal sandbox up --sandbox Dockerfile",
                "start a Python container workspace",
            ),
            ("fal sandbox up --name demo", "start (or create) a sandbox named demo"),
            (
                "fal sandbox up --machine-type GPU-H100",
                "start it on another machine type",
            ),
            ("fal sandbox up --json", "print the result as JSON (scripts)"),
            notes=(
                "Starting takes a few minutes. --secret, --set-env and --starship "
                "apply only when up creates the sandbox; to change them later use "
                "`fal sandbox deploy`."
            ),
        ),
    )
    _project_flags(p, up=True)
    p.add_argument(
        "--machine-type",
        type=config.machine_type_name,
        help=(
            "Switch the machine type of a stopped sandbox; it stays until changed "
            f"again (default: the sandbox's current type, else {config.DEFAULT_GPU} "
            f"for a new sandbox). Limited by ${config.ENV_ALLOWED_MACHINES}."
        ),
    )
    p.add_argument(
        "--dash",
        action="store_true",
        help="Open the live dashboard (fal sandbox dash) once the sandbox is ready.",
    )
    p.add_argument("--starship", action="store_true", help=STARSHIP_HELP)
    add_user_env_arguments(p, removable=False)
    _add_yes(p, YES_DEPLOY_HELP)
    _add_take_over(p)
    p.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help=(
            "Show the whole deploy log after the run, not its last lines on "
            "failure, and the account the sandbox runs as."
        ),
    )
    _add_json(p)
    p.add_argument(
        "--timeout",
        type=positive_int,
        default=UP_TIMEOUT,
        help=(
            "Seconds to wait for the sandbox to be ready (default: %(default)s; the "
            "first deploy builds the image)."
        ),
    )

    p = add_box(
        "down",
        f"Save {config.LOCAL_WORK}, then stop the sandbox. /data is kept.",
        epilog=examples(
            ("fal sandbox down", f"save {config.LOCAL_WORK}, then stop the sandbox"),
            ("fal sandbox down --no-save", "stop without saving"),
            ("fal sandbox down --yes", "stop even if the GPU is busy"),
            ("fal sandbox down --json", "print the result as JSON"),
        ),
    )
    p.add_argument("--no-save", action="store_true", help=no_save_help)
    _add_yes(p, YES_DOWN_HELP)
    _add_json(p)
    p = add_box(
        "status",
        "Show the sandbox's state, machine, uptime and hold.",
        epilog=examples(
            ("fal sandbox status", "one line: state, machine, uptime, hold"),
            ("fal sandbox status --json", "the full snapshot for scripts"),
            ("fal sandbox status --name demo", "another sandbox"),
        ),
    )
    p.add_argument(
        "--json",
        action="store_true",
        help="Print the same snapshot as `fal sandbox dash --json` and exit.",
    )
    p = add(
        subparsers,
        "box",
        parents,
        "list",
        "List the sandboxes of your account or team.",
        team_help=(
            "List this team's sandboxes (default: your personal account). Not "
            "remembered: pass it each time."
        ),
        epilog=examples(
            ("fal sandbox list", "your sandboxes, running first"),
            ("fal sandbox list --team acme", "a team's sandboxes"),
            ("fal sandbox list --all --json", "every sandbox, for scripts"),
            notes=(
                "Running sandboxes come first, then the rest by how recently this "
                "machine used them. The sandbox of this folder is highlighted."
            ),
        ),
    )
    p.add_argument(
        "--all",
        action="store_true",
        help="Show every stopped sandbox, not just the 10 most recent.",
    )
    p.add_argument(
        "--json",
        action="store_true",
        help="Print a JSON list, one object per sandbox (all of them).",
    )
    p = add_box(
        "destroy",
        "Delete the sandbox's app. Its /data volume is kept: there is no delete API "
        "yet.",
        epilog=examples(
            (
                "fal sandbox destroy",
                "delete this folder's sandbox (asks you to type its name)",
            ),
            ("fal sandbox destroy --name demo --yes", "delete demo without asking"),
            (
                "fal sandbox destroy --name demo --yes --json",
                "print the result as JSON",
            ),
            notes=(
                "--yes needs --name, so a remembered sandbox is never deleted by "
                "accident."
            ),
        ),
    )
    _add_yes(p, YES_DESTROY_HELP)
    _add_json(p)
    add_box(
        "shell",
        "Open an interactive shell on the sandbox.",
        epilog=examples(
            ("fal sandbox shell", "a shell on this folder's sandbox"),
            ("fal sandbox shell --name demo", "a shell on another sandbox"),
        ),
        description=(
            "Open an interactive shell on a running sandbox (start it with `fal "
            "sandbox up`). "
            "Put your shell setup in ~/.sandboxrc on the sandbox; it survives "
            "restarts (one made before the rename also reads ~/.devboxrc)."
        ),
    )

    p = add(
        subparsers,
        "agent",
        [*parents, box],
        "login",
        "Sign the sandbox's coding agent in, so the sandbox shows in the Claude app.",
        description=(
            "Starts the agent's sign-in on the sandbox, prints its link, and types "
            "the code you paste back into it, as the dashboard's Sign in card "
            "does. Claude Code's Remote Control needs this full sign-in: a "
            "CLAUDE_CODE_OAUTH_TOKEN secret is limited to inference. The sandbox "
            "must be deployed with --claude."
        ),
        epilog=examples(
            (
                "fal sandbox login claude",
                "sign in and list the sandbox in the Claude app",
            ),
            ("fal sandbox login claude --status", "show the sign-in state"),
        ),
    )
    p.add_argument("agent", choices=["claude"], help="The agent to sign in.")
    p.add_argument(
        "--status", action="store_true", help="Show the state; start nothing."
    )
    p.add_argument(
        "--force", action="store_true", help="Sign in again, even if signed in."
    )
    _add_json(p)

    p = add_box(
        "exec",
        "Run one command on the sandbox: fal sandbox exec -- nvidia-smi",
        description=EXEC_DESCRIPTION,
        epilog=examples(
            ("fal sandbox exec -- nvidia-smi", "run one command and print its output"),
            (
                "fal sandbox exec -- bash -c 'df -h && ls /work'",
                "use a shell for pipes",
            ),
            ("echo hi | fal sandbox exec -i -- cat", "forward piped input"),
            notes=(
                "Needs a running sandbox. Exit code: the command's own; 75 means the "
                "output may be incomplete (run it again)."
            ),
        ),
    )
    p.add_argument(
        "-i",
        "--stdin",
        action="store_true",
        help="Forward piped input to the command (needs input piped in).",
    )
    p.add_argument(
        "command", nargs=argparse.REMAINDER, help="The command to run, after --."
    )

    p = add_box(
        "logs",
        "Follow the sandbox's logs.",
        epilog=examples(
            ("fal sandbox logs", "last 20 lines, then follow"),
            ("fal sandbox logs -n 100 --no-follow", "last 100 lines, then exit"),
            ("fal sandbox logs --all", "the latest runner's whole log"),
            notes=(
                "The platform keeps only the last 23 hours of start times, so --all "
                "cannot reach a runner older than that."
            ),
        ),
    )
    p.add_argument(
        "--all",
        action="store_true",
        help=(
            "Show the full log of the latest runner (a live one if there is one), "
            "even if it stopped. Only runners started in the last 23 hours."
        ),
    )
    p.add_argument(
        "-n",
        "--tail",
        type=int,
        metavar="N",
        help=(
            "Lines of history to show first (default: 20; with --all, the whole log)."
        ),
    )
    p.add_argument(
        "--no-follow",
        action="store_true",
        help="Print the history and exit instead of following new lines.",
    )
    p.add_argument(
        "--full",
        action="store_true",
        help="Show log lines over 500 characters in full instead of cut short.",
    )

    p = add_box(
        "hold",
        f"Suspend idle shutdown for N hours (at most {config.MAX_HOLD_HOURS}); "
        "--off clears the hold.",
        epilog=(
            "examples:\n"
            "  fal sandbox hold 4       keep the sandbox up for 4 hours\n"
            "  fal sandbox hold --off   let idle shutdown apply again\n"
            f"\n{activity} Stopping the sandbox clears a hold; a shorter hold never "
            "replaces a longer one."
        ),
    )
    p.add_argument(
        "hours",
        type=_hold_hours,
        nargs="?",
        help=(
            "How long to keep the sandbox up regardless of activity: hours (2, 0.5) "
            "or a duration (30m, 2h)."
        ),
    )
    p.add_argument(
        "--off",
        action="store_true",
        help=(
            "Clear the hold so idle shutdown applies again. The sandbox keeps "
            "running."
        ),
    )
    _add_json(p)

    p = add_box(
        "ssh-config",
        "Print an ~/.ssh/config entry for Cursor / VS Code Remote-SSH.",
        team_help=SSH_CONFIG_TEAM_HELP,
        epilog=(
            "examples:\n"
            "  fal sandbox ssh-config               print the entry\n"
            "  fal sandbox ssh-config --install     add it to ~/.ssh/config, then: "
            "ssh sandbox-<name>\n"
            "A sandbox made before the rename keeps the host devbox-<name>. "
            "--host (the fal API host, as for every fal command) is written into "
            "the entry's ProxyCommand, so ssh reaches the same environment. "
            "--install adds the entry between marker comments in ~/.ssh/config "
            "(running it again replaces the entry) and keeps the previous file as "
            "~/.ssh/config.fal-dev.bak."
        ),
    )
    p.add_argument(
        "--install",
        action="store_true",
        help=(
            "Add or replace this sandbox's entry in ~/.ssh/config instead of "
            "printing."
        ),
    )
    p = add_box(
        "cp",
        "Copy files between this laptop and the sandbox; ':' marks the sandbox side. "
        "Starts a stopped sandbox.",
        epilog=(
            "examples:\n"
            "  fal sandbox cp :/work/out.mp4 .      download a file\n"
            "  fal sandbox cp -r ./data :/data/x    upload a folder\n"
            "A folder copied onto an existing folder lands inside it. Each call "
            "opens its own connection (about 6 s), so copy a folder rather than "
            "many files."
        ),
    )
    p.add_argument("src", help="Source: a local path, or :path on the sandbox.")
    p.add_argument("dst", help="Destination: a local path, or :path on the sandbox.")
    p.add_argument(
        "-r",
        "--recursive",
        action="store_true",
        help="Copy a folder and what is in it.",
    )
    p = add_box(
        "ssh-proxy",
        "Used by the ssh-config entry, not for direct use; starts a stopped sandbox.",
        description=(
            "The ProxyCommand that the `fal sandbox ssh-config` entry runs: it carries "
            "the ssh connection over the sandbox and starts a stopped sandbox first. "
            "It is "
            "not for direct use (stdout is the ssh connection); run `fal sandbox "
            "ssh-config --install` and use ssh."
        ),
    )
    p.add_argument(
        "--timeout",
        type=positive_int,
        default=PROXY_START_TIMEOUT,
        help=(
            "Seconds to wait for a stopped sandbox to start (default: %(default)s; "
            "no image build, unlike `up`)."
        ),
    )


def _add_dash_command(subparsers, parents) -> None:
    box = _name_parser(NAME_HELP, box_name)
    p = add(
        subparsers,
        "dash",
        parents,
        "dash",
        "Live dashboard for a running sandbox.",
        description=DASH_DESCRIPTION,
        extra_parents=(box,),
        epilog=examples(
            ("fal sandbox dash", "live view of this folder's sandbox (q quits)"),
            ("fal sandbox dash --once", "print one frame and exit"),
            ("fal sandbox dash --json", "the raw status for scripts"),
        ),
    )
    p.add_argument(
        "--interval",
        type=interval,
        default=3.0,
        help="Seconds between refreshes (default: %(default)s).",
    )
    p.add_argument("--once", action="store_true", help="Print one frame and exit.")
    p.add_argument(
        "--json", action="store_true", help="Print the raw status as JSON and exit."
    )


def _add_view_command(subparsers, parents) -> None:
    p = add(
        subparsers,
        "view",
        parents,
        "view",
        "Show images or videos (files or URLs) inline in the terminal.",
        extra_parents=(_preview_parser(),),
        team_help=argparse.SUPPRESS,
        epilog=examples(
            ("fal sandbox view fox.png", "a local file"),
            ("fal sandbox view https://example.com/clip.mp4", "a URL"),
        ),
    )
    p.add_argument("files", nargs="+", help="Image or video files, or URLs.")


# `fal sandbox --help` lists commands in the order of a session; plumbing comes last.
COMMAND_ORDER = (
    "up",
    "shell",
    "login",
    "exec",
    "cp",
    "status",
    "list",
    "logs",
    "dash",
    "hold",
    "view",
    "down",
    "destroy",
    "deploy",
    "ssh-config",
    "ssh-proxy",
)


def _order_commands(subparsers) -> None:
    """Put the commands in COMMAND_ORDER, in `--help` and everywhere else."""
    rank = {name: i for i, name in enumerate(COMMAND_ORDER)}
    last = len(rank)
    choices = subparsers._name_parser_map
    ordered = sorted(choices.items(), key=lambda kv: rank.get(kv[0], last))
    # In place: `choices` is the same dict, and argparse lists it in errors.
    choices.clear()
    choices.update(ordered)
    subparsers._choices_actions.sort(key=lambda a: rank.get(a.dest, last))


def _epilog() -> str:
    import textwrap

    animation = textwrap.fill(
        "Waits animate on a terminal; set FAL_SANDBOX_NO_ANIMATION=1 for plain "
        "status lines.",
        78,
    )
    network = textwrap.fill(NETWORK_NOTE, 78)
    return "\n\n".join(
        [QUICK_START, NAME_RULES, EXIT_CODES, f"{animation}\n\n{network}"]
    )


# The command's name before the rename. It still works, but is left out of
# `fal --help`, and each run prints LEGACY_NOTE to stderr.
COMMAND = "sandbox"
LEGACY_COMMAND = "dev"
LEGACY_FLAG = "legacy_dev_command"
LEGACY_NOTE = "note: `fal dev` is now `fal sandbox`; the old name still works for now."


def add_parser(main_subparsers, parents) -> None:
    sandbox_help = (
        f"{EXPERIMENTAL}Personal sandboxes (CPU or GPU): a persistent sandbox you "
        "shell or SSH into."
    )
    parser = main_subparsers.add_parser(
        COMMAND,
        description=sandbox_help,
        epilog=_epilog(),
        help=sandbox_help,
        parents=parents,
    )
    _add_commands(parser, parents)
    # No help=: argparse then leaves it out of the command list.
    legacy = main_subparsers.add_parser(
        LEGACY_COMMAND,
        description=f"{LEGACY_NOTE}\n\n{sandbox_help}",
        epilog=_epilog(),
        parents=parents,
    )
    legacy.set_defaults(**{LEGACY_FLAG: True})
    _add_commands(legacy, parents)


def _add_commands(parser, parents) -> None:
    # This parser is built by `fal`, so its errors are routed here.
    parser.error = functools.partial(_parse_error, parser)
    subparsers = parser.add_subparsers(
        title="Commands",
        metavar="command",
        required=True,
        parser_class=DevParser,
    )
    _add_box_commands(subparsers, parents)
    _add_dash_command(subparsers, parents)
    _add_view_command(subparsers, parents)
    _order_commands(subparsers)

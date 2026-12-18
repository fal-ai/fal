"""Choosing the account a `fal sandbox` box runs as, and guarding production teams.

Without a team, fal uses the one set with `fal account set`. A box never does:
it runs as the team passed with --team (remembered per box), else as your
personal account, and the account's name is always handed to fal explicitly, so
that default cannot apply. Under an API key the key picks the account; its name
is handed over too, so fal has nothing to say about ignoring a team.
"""

from __future__ import annotations

import contextlib
import sys

from rich.console import Console
from rich.prompt import Confirm

from fal.api.client import SyncServerlessClient
from fal.dev import config, state
from fal.dev.account import Account
from fal.dev.box import log
from fal.dev.cli.error_panel import warn
from fal.dev.errors import EXIT_AUTH, DevError

SHOWN_APPS = 5


def accounts() -> list[dict]:
    """The accounts you can act as, personal first."""
    from fal.auth import UserAccess

    return UserAccess().accounts


def key_account() -> Account | None:
    """The account an API key belongs to; None when you are logged in as a user."""
    from urllib.error import HTTPError, URLError

    from fal.auth import current_user_info, key_credentials
    from fal.exceptions import FalServerlessException
    from fal.sdk import FalServerlessKeyCredentials, is_permission_denied

    key = key_credentials()
    if not key:
        return None
    headers = FalServerlessKeyCredentials(*key).to_headers()
    try:
        nickname = current_user_info(headers)["nickname"]
    except FalServerlessException as exc:
        # A key without permission to read its account still works.
        if not is_permission_denied(exc.__cause__):
            raise DevError(
                f"could not read the API key's account: {exc.__cause__ or exc}",
                code=EXIT_AUTH,
            ) from exc
        nickname = None
    except OSError as exc:
        if isinstance(exc, URLError) and not isinstance(exc, HTTPError):
            raise  # a connect failure: the sandbox error handler names host and proxy
        raise DevError(
            f"could not read the API key's account: {exc}", code=EXIT_AUTH
        ) from exc
    except (KeyError, TypeError, ValueError) as exc:
        raise DevError(
            f"could not read the API key's account: unexpected response ({exc!r})",
            code=EXIT_AUTH,
        ) from exc
    return Account(nickname, False, via_key=True)


def resolve_account(
    explicit: str | None, app: str, host: str | None, *, remember: bool = True
) -> Account:
    """--team, else the box's remembered team, else your personal account.

    A team is remembered for the box once it has proved to be one of yours.
    """
    if key := key_account():
        if explicit and explicit.lower() != (key.team or "").lower():
            log(f"--team {explicit} is ignored: an API key runs as its own account")
        return key
    listed = accounts()
    personal = next((a for a in listed if a["is_personal"]), None)
    if personal is None:
        raise DevError(
            "your fal login has no personal account",
            title="not logged in as a user",
            fixes=[("fal auth login", "log in again")],
            code=EXIT_AUTH,
        )
    wanted = explicit or state.load_box(app, host).get("team")
    if not wanted:
        return Account(personal["nickname"], True)
    found = next((a for a in listed if a["nickname"].lower() == wanted.lower()), None)
    if found is None:
        names = ", ".join(a["nickname"] for a in listed)
        message = f"you have no team named {wanted!r} (yours: {names})"
        if not explicit:
            message += (
                f". It was remembered for {app}: pass --team <name>, or "
                f"--team {personal['nickname']} for your personal account"
            )
        others = [a["nickname"] for a in listed if not a["is_personal"]]
        fixes = [(f"--team {personal['nickname']}", "your personal account")]
        if others:
            fixes.append((f"--team {others[0]}", "a team you are in"))
        raise DevError(message, title="wrong team", fixes=fixes, code=EXIT_AUTH)
    if explicit and remember:
        # Best effort: a read-only home must not break the command.
        with contextlib.suppress(OSError):
            state.update_box(app, host, team=found["nickname"])
    return Account(found["nickname"], found["is_personal"])


def announce(
    account: Account, name: str | None = None, *, verbose: bool = False
) -> None:
    """Say which account a command runs as, on stderr (stdout carries data).

    One line with the box name ("box demo, team red"), only when the account is
    not your personal default. Off a terminal it is left out unless `verbose`,
    which also says it for the personal account.
    """
    if not verbose and (account.personal or not sys.stderr.isatty()):
        return
    where = f"sandbox {name}, " if name else ""
    log(f"{where}team {account}")


def production_apps(client: SyncServerlessClient) -> list[str]:
    """The team's apps that are not dev boxes.

    Sandboxes are recognised by their sandbox- name prefix, so a production app
    named that way is not counted.
    """
    return sorted(
        app.alias for app in client.apps.list() if config.box_name_of(app.alias) is None
    )


def confirm_deploy(
    client: SyncServerlessClient,
    account: Account,
    app: str,
    host: str | None,
    *,
    yes: bool,
    name: str | None = None,
) -> None:
    """Before deploying box app `app`, have the user accept a team with production apps.

    Asked once per box and team: the answer is remembered. `name` is the box as
    the user knows it, when that differs from the app's name.
    """
    if yes or account.personal:
        return
    # An API key whose account could not be named has no identity to remember
    # a confirmation under: it is asked again each time.
    confirmed = account.team
    if confirmed and state.load_box(app, host).get("confirmed_team") == confirmed:
        return
    import grpc

    from fal.exceptions.auth import UnauthenticatedException

    try:
        apps = production_apps(client)
    except (UnauthenticatedException, grpc.RpcError):
        raise  # The CLI says these with their own fixes and exit codes.
    except Exception as exc:
        raise DevError(f"could not list the apps of {account.runs_as}: {exc}") from exc
    if not apps:
        return
    shown = ", ".join(apps[:SHOWN_APPS])
    shown += f" and {len(apps) - SHOWN_APPS} more" if len(apps) > SHOWN_APPS else ""
    owner = f"{account.runs_as} has production apps ({shown})"
    box = f"{name} ({app})" if name else app
    if not sys.stdin.isatty():
        raise DevError(
            f"{owner}; pass --yes to update {box} anyway",
            title="team has production apps",
            fixes=[("--yes", "update next to them")],
            code=EXIT_AUTH,
        )
    err = Console(stderr=True)
    warn(f"{owner}. {box} would be updated next to them.", err)
    if not Confirm.ask("Continue?", default=False, console=err):
        raise DevError("cancelled")
    if confirmed:
        with contextlib.suppress(OSError):
            state.update_box(app, host, confirmed_team=confirmed)

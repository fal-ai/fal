from __future__ import annotations

import os
from dataclasses import dataclass, field
from threading import Lock
from typing import Optional

from fal._tls import create_ssl_context
from fal.auth import auth0, local
from fal.config import Config
from fal.exceptions import FalServerlessException
from fal.exceptions.auth import UnauthenticatedException


class GoogleColabState:
    def __init__(self):
        self.is_checked = False
        self.lock = Lock()
        self.secret: Optional[str] = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state["lock"] = None  # type: ignore
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.lock = Lock()


_colab_state = GoogleColabState()


def is_google_colab() -> bool:
    try:
        from IPython import get_ipython  # noqa: PLC0415

        return "google.colab" in str(get_ipython())
    except ModuleNotFoundError:
        return False
    except NameError:
        return False


def get_colab_token() -> Optional[str]:
    if not is_google_colab():
        return None
    with _colab_state.lock:
        if _colab_state.is_checked:  # request access only once
            return _colab_state.secret

        try:
            from google.colab import userdata  # noqa: I001, PLC0415
        except ImportError:
            return None

        try:
            token = userdata.get("FAL_KEY")
            _colab_state.secret = token.strip()
        except Exception:
            _colab_state.secret = None

        _colab_state.is_checked = True
        return _colab_state.secret


@dataclass(frozen=True, repr=False)
class AuthCredentials:
    """Authorization header value, either a key or an auth0 bearer token."""

    scheme: str
    token: str

    @property
    def header_value(self) -> str:
        return f"{self.scheme} {self.token}"

    def __repr__(self) -> str:
        return f"{type(self).__name__}(scheme={self.scheme!r}, token='***')"


def fetch_auth_credentials() -> AuthCredentials:
    """Return key credentials when available, otherwise an auth0 bearer token.

    Mirrors fal_client.auth.fetch_auth_credentials so toolkit code can
    authenticate with `fal auth login` tokens, not only FAL_KEY. Raises
    `UnauthenticatedException` when neither is available.

    Honors `FAL_PROFILE` (via `key_credentials` → `Config`).
    """
    key_creds = key_credentials()
    if key_creds:
        key_id, key_secret = key_creds
        return AuthCredentials("Key", f"{key_id}:{key_secret}")

    return AuthCredentials("Bearer", _fetch_access_token())


def key_credentials(profile: str | None = None) -> tuple[str, str] | None:
    # Ignore key credentials when the user forces auth by user.
    if os.environ.get("FAL_FORCE_AUTH_BY_USER") == "1":
        return None

    config = Config(profile=profile)

    def _check_key(key: str, key_name: str) -> tuple[str, str] | None:
        try:
            key_id, key_secret = key.split(":", 1)
            return (key_id, key_secret)
        except ValueError:
            print(f"Invalid key format for {key_name}. Expected '<id>:<secret>'.")
            return None

    env_key = os.environ.get("FAL_KEY")
    if env_key:
        return _check_key(env_key, "FAL_KEY environment variable")

    config_key = config.get("key")
    if config_key:
        return _check_key(config_key, f"key in fal config {config.config_path}")

    colab_key = get_colab_token()
    if colab_key:
        return _check_key(colab_key, "FAL_KEY in google colab")

    if "FAL_KEY_ID" in os.environ and "FAL_KEY_SECRET" in os.environ:
        return (os.environ["FAL_KEY_ID"], os.environ["FAL_KEY_SECRET"])

    return None


def key_credentials_source(profile: str | None = None) -> str | None:
    """Describe where key credentials come from, mirroring key_credentials."""
    if os.environ.get("FAL_FORCE_AUTH_BY_USER") == "1":
        return None
    # Like key_credentials, the first key found wins; a malformed one disables keys.
    env_key = os.environ.get("FAL_KEY")
    if env_key:
        return "FAL_KEY environment variable" if ":" in env_key else None
    config = Config(profile=profile)
    config_key = config.get("key")
    if config_key:
        if ":" not in config_key:
            return None
        if config.profile:
            return f"key in fal profile {config.profile!r}"
        return f"key in fal config {config.config_path}"
    colab_key = get_colab_token()
    if colab_key:
        return "FAL_KEY in google colab" if ":" in colab_key else None
    if "FAL_KEY_ID" in os.environ and "FAL_KEY_SECRET" in os.environ:
        return "FAL_KEY_ID/FAL_KEY_SECRET environment variables"
    return None


def _fetch_access_token() -> str:
    """
    Load the refresh token, request a new access_token (refreshing the refresh token)
    and return the access_token.
    """
    # We need to lock both read and write access because we could be reading a soon
    # invalid refresh_token
    with local.lock_token():
        refresh_token, access_token = local.load_token()

        if refresh_token is None:
            raise UnauthenticatedException()

        if access_token is not None:
            try:
                auth0.verify_access_token_expiration(access_token)
                return access_token
            except Exception:
                # access_token expired, will refresh
                pass

        try:
            token_data = auth0.refresh(refresh_token)

            # NOTE: Auth0 Refresh Token Rotation enabled
            # So the old refresh_token is no longer valid
            local.save_token(token_data["refresh_token"], token_data["access_token"])
        except:
            local.delete_token()
            raise

        return token_data["access_token"]


_ARCHIVE_REASON = "This account has been archived. Please contact support@fal.ai."


def _fetch_teams(bearer_token: str) -> list[dict]:
    import json  # noqa: PLC0415
    from urllib.error import HTTPError  # noqa: PLC0415
    from urllib.request import Request, urlopen  # noqa: PLC0415

    from fal.exceptions import FalServerlessException  # noqa: PLC0415
    from fal.flags import REST_URL  # noqa: PLC0415

    request = Request(
        method="GET",
        url=f"{REST_URL}/users/teams",
        headers={"Authorization": bearer_token},
    )
    try:
        with urlopen(request, timeout=30, context=create_ssl_context()) as response:
            return json.load(response)
    except HTTPError as exc:
        raise FalServerlessException("Failed to fetch teams") from exc


def current_user_info(headers: dict[str, str]) -> dict:
    import json  # noqa: PLC0415
    from urllib.error import HTTPError  # noqa: PLC0415
    from urllib.request import Request, urlopen  # noqa: PLC0415

    from fal.exceptions import FalServerlessException  # noqa: PLC0415
    from fal.flags import REST_URL  # noqa: PLC0415

    request = Request(
        method="GET",
        url=f"{REST_URL}/users/current",
        headers=headers,
    )
    try:
        with urlopen(request, timeout=30, context=create_ssl_context()) as response:
            return json.load(response)
    except HTTPError as exc:
        raise FalServerlessException("Failed to fetch user info") from exc


def login(console, connection: str | None = None, *, no_browser: bool = False):
    token_data = auth0.login(console, connection=connection, no_browser=no_browser)
    with local.lock_token():
        local.save_token(token_data["refresh_token"])


def logout(console, *, no_browser: bool = False):
    refresh_token, _ = local.load_token()
    if refresh_token is None:
        raise FalServerlessException("You're not logged in")
    auth0.revoke(refresh_token, console, no_browser=no_browser)
    with local.lock_token():
        local.delete_token()


@dataclass
class UserAccess:
    _access_token: str | None = field(repr=False, default=None)
    _user_info: dict | None = field(repr=False, default=None)
    _exc: Exception | None = field(repr=False, default=None)
    _accounts: list[dict] | None = field(repr=False, default=None)

    @property
    def info(self) -> dict:
        if self._user_info is None:
            self._user_info = auth0.get_user_info(self.bearer_token)

        return self._user_info

    @property
    def access_token(self) -> str:
        if self._exc is not None:
            # We access this several times, so we want to raise the
            # original exception instead of the newer exceptions we
            # would get from the effects of the original exception.
            raise self._exc

        if self._access_token is None:
            try:
                self._access_token = _fetch_access_token()
            except Exception as e:
                self._exc = e
                raise

        return self._access_token

    @property
    def bearer_token(self) -> str:
        return "Bearer " + self.access_token

    @property
    def accounts(self) -> list[dict]:
        if self._accounts is None:
            self._accounts = _fetch_teams(self.bearer_token)
            self._accounts = [
                a for a in self._accounts if a.get("lock_reason") != _ARCHIVE_REASON
            ]
            self._accounts = sorted(
                self._accounts, key=lambda x: (not x["is_personal"], x["nickname"])
            )

        return self._accounts

    def get_account(self, team: str) -> dict:
        for t in self.accounts:
            if t["nickname"].lower() == team.lower():
                return t
        raise ValueError(f"Team {team} not found")

from unittest.mock import MagicMock, patch

from fal.auth import key_credentials_source
from fal.cli.auth import _login, _logout, _set_account, _whoami
from fal.cli.main import parse_args


def test_login():
    args = parse_args(["auth", "login"])
    assert args.func == _login


def test_login_with_connection():
    args = parse_args(["auth", "login", "--connection", "github"])
    assert args.func == _login
    assert args.connection == "github"


def test_login_connection_default_is_none():
    args = parse_args(["auth", "login"])
    assert args.connection is None


def test_logout():
    args = parse_args(["auth", "logout"])
    assert args.func == _logout


def test_whoami():
    args = parse_args(["auth", "whoami"])
    assert args.func == _whoami


def test_login_with_connection_runs_auth_flow():
    args = parse_args(["auth", "login", "--connection", "github", "--no-browser"])
    args.console = MagicMock()

    with patch("fal.auth.login") as mock_login, patch(
        "fal.config.Config"
    ) as mock_config_cls, patch(
        "fal.cli.auth._prompt_connection"
    ) as mock_prompt_connection, patch(
        "fal.cli.auth._save_last_connection"
    ) as mock_save_last_connection, patch(
        "fal.cli.auth._set_account"
    ) as mock_set_account:
        mock_config_cls.return_value.get_internal.return_value = None

        assert args.func(args) is None

    mock_prompt_connection.assert_not_called()
    mock_save_last_connection.assert_called_once_with("github")
    mock_login.assert_called_once_with(
        args.console,
        connection="github",
        no_browser=True,
    )
    mock_config_cls.return_value.get_internal.assert_called_once_with("team")
    mock_set_account.assert_called_once_with(args)


def test_logout_runs_auth_flow():
    args = parse_args(["auth", "logout", "--no-browser"])
    args.console = MagicMock()

    with patch("fal.auth.logout") as mock_logout, patch(
        "fal.cli.auth._unset_account"
    ) as mock_unset_account:
        assert args.func(args) is None

    mock_logout.assert_called_once_with(args.console, no_browser=True)
    mock_unset_account.assert_called_once_with(args)


def test_whoami_fetches_current_user_from_credentials():
    args = parse_args(["auth", "whoami"])
    args.console = MagicMock()
    credentials = MagicMock()
    credentials.to_headers.return_value = {"Authorization": "Bearer access-token"}
    user_info = {
        "full_name": "Jane Doe",
        "nickname": "jane",
        "user_id": "user-123",
    }

    with patch("fal.cli.auth.get_credentials", return_value=credentials), patch(
        "fal.cli.auth.current_user_info", return_value=user_info
    ) as mock_current_user_info, patch(
        "fal.cli.auth.key_credentials_source", return_value=None
    ):
        assert args.func(args) is None

    credentials.to_headers.assert_called_once_with()
    mock_current_user_info.assert_called_once_with(
        {"Authorization": "Bearer access-token"}
    )
    args.console.print.assert_any_call("Hello, Jane Doe: 'jane' - 'user-123'")
    args.console.print.assert_any_call("Authenticated via user login.")


def test_whoami_reports_key_source():
    args = parse_args(["auth", "whoami"])
    args.console = MagicMock()
    user_info = {"full_name": "Jane Doe", "nickname": "jane", "user_id": "u"}

    with patch("fal.cli.auth.get_credentials"), patch(
        "fal.cli.auth.current_user_info", return_value=user_info
    ), patch(
        "fal.cli.auth.key_credentials_source",
        return_value="FAL_KEY environment variable",
    ):
        args.func(args)

    args.console.print.assert_any_call(
        "Authenticated via FAL_KEY environment variable."
    )


def test_key_credentials_source(monkeypatch):
    monkeypatch.setenv("FAL_KEY", "id:secret")
    monkeypatch.delenv("FAL_FORCE_AUTH_BY_USER", raising=False)
    assert key_credentials_source() == "FAL_KEY environment variable"

    monkeypatch.setenv("FAL_FORCE_AUTH_BY_USER", "1")
    assert key_credentials_source() is None

    # key_credentials rejects malformed keys, so they are not an active source.
    monkeypatch.delenv("FAL_FORCE_AUTH_BY_USER")
    monkeypatch.setenv("FAL_KEY", "malformed")
    assert key_credentials_source() is None


def test_key_credentials_source_profile_and_key_id(monkeypatch, tmp_path):
    config_path = tmp_path / "config.toml"
    config_path.write_text('[work]\nkey = "id:secret"\n')
    for var in ("FAL_KEY", "FAL_FORCE_AUTH_BY_USER", "FAL_KEY_ID", "FAL_KEY_SECRET"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("FAL_CONFIG_PATH", str(config_path))
    monkeypatch.setenv("FAL_PROFILE", "work")
    assert key_credentials_source() == "key from fal profile 'work'"

    monkeypatch.delenv("FAL_PROFILE")
    monkeypatch.setenv("FAL_KEY_ID", "id")
    monkeypatch.setenv("FAL_KEY_SECRET", "secret")
    assert key_credentials_source() == "FAL_KEY_ID/FAL_KEY_SECRET environment variables"


def test_set_account_warns_when_key_takes_precedence():
    args = MagicMock()
    args.account = "team-a"
    account = {
        "nickname": "team-a",
        "full_name": "Team A",
        "is_personal": False,
        "is_org": False,
    }

    with patch("fal.auth.UserAccess") as mock_access, patch(
        "fal.config.Config"
    ) as mock_config_cls, patch(
        "fal.cli.auth.key_credentials_source",
        return_value="FAL_KEY environment variable",
    ):
        mock_access.return_value.get_account.return_value = account
        edit = mock_config_cls.return_value.edit.return_value.__enter__.return_value
        edit.get_internal.return_value = None
        _set_account(args)

    printed = " ".join(str(c.args[0]) for c in args.console.print.call_args_list)
    assert "FAL_KEY environment variable" in printed
    assert "FAL_FORCE_AUTH_BY_USER=1" in printed

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from fal.cli.main import parse_args
from fal.cli.parser import FalParserExit
from fal.cli.versions import _deploy, _rollback, _traffic


def _mock_connection(mock_get_client, *aliases):
    connection = MagicMock()
    connection.list_aliases.return_value = list(aliases)
    mock_get_client.return_value.connect.return_value.__enter__.return_value = (
        connection
    )
    return connection


def _alias(revision="v1", revisions=None):
    return SimpleNamespace(
        alias="myapp",
        environment_name="main",
        revision=revision,
        revisions=revisions or {},
    )


def _run(argv):
    args = parse_args(argv)
    args.console = MagicMock()
    args.func(args)


@patch("fal.cli.versions._apps_table")
@patch("fal.cli.versions.get_client")
def test_deploy_splits_traffic_around_the_current_revision(mock_get_client, _table):
    connection = _mock_connection(mock_get_client, _alias())

    _run(["versions", "deploy", "myapp", "v1@90", "v2@10"])

    connection.create_alias.assert_called_once_with(
        "myapp",
        "v1",
        None,
        environment_name=None,
        revisions={"v1": 90, "v2": 10},
    )


@patch("fal.cli.versions._apps_table")
@patch("fal.cli.versions.get_client")
def test_deploy_single_revision_gets_all_traffic(mock_get_client, _table):
    connection = _mock_connection(mock_get_client, _alias())

    _run(["versions", "deploy", "myapp", "v2", "--env", "prod"])

    connection.create_alias.assert_called_once_with(
        "myapp", "v2", None, environment_name="prod"
    )


@pytest.mark.parametrize(
    "revisions, error",
    [
        (["v1@90", "v2@20"], "add up to 100, not 110"),
        (["v1@90", "v2"], "Give every revision of a split a percent"),
        (["v1@50", "v1@50"], "once each"),
        (["v2@90", "v3@10"], "must include the current revision v1"),
        (["v2@50"], "single revision gets all traffic"),
    ],
)
@patch("fal.cli.versions.get_client")
def test_deploy_rejects_invalid_splits(mock_get_client, revisions, error):
    connection = _mock_connection(mock_get_client, _alias())

    with pytest.raises(ValueError, match=error):
        _run(["versions", "deploy", "myapp", *revisions])
    connection.create_alias.assert_not_called()


def test_deploy_rejects_bad_percent():
    with pytest.raises(FalParserExit):
        parse_args(["versions", "deploy", "myapp", "v1@101"])


@patch("fal.cli.versions._apps_table")
@patch("fal.cli.versions.get_client")
def test_rollback_returns_to_the_current_revision(mock_get_client, _table):
    connection = _mock_connection(
        mock_get_client, _alias(revisions={"v1": 90, "v2": 10})
    )

    args = parse_args(["versions", "rollback", "myapp"])
    assert args.func == _rollback
    args.console = MagicMock()
    _rollback(args)

    connection.create_alias.assert_called_once_with(
        "myapp", "v1", None, environment_name=None
    )


@patch("fal.cli.versions.get_client")
def test_rollback_rejects_an_unsplit_app(mock_get_client):
    connection = _mock_connection(mock_get_client, _alias())

    with pytest.raises(ValueError, match="not split"):
        _run(["versions", "rollback", "myapp"])
    connection.create_alias.assert_not_called()


def test_traffic():
    split = _alias(revisions={"v1": 3, "v2": 1})
    assert _traffic(split, "v1") == "75%"
    assert _traffic(split, "v3") == ""
    assert _traffic(_alias(), "v1") == "100%"
    assert _traffic(_alias(), "v2") == ""
    assert _traffic(None, "v1") == ""


def test_version_alias_parses():
    assert parse_args(["version", "deploy", "myapp", "v1"]).func == _deploy


@patch("fal.cli.versions.get_client")
def test_status_lists_the_current_revision_first(mock_get_client):
    _mock_connection(mock_get_client, _alias(revisions={"v2": 9, "v1": 1}))

    args = parse_args(["versions", "status", "myapp", "--json"])
    args.console = MagicMock()
    args.func(args)

    (output,), _ = args.console.print.call_args
    status = json.loads(output)
    assert status == {
        "app_name": "myapp",
        "current": "v1",
        "traffic": {"v1": 10, "v2": 90},
    }
    assert list(status["traffic"]) == ["v1", "v2"]

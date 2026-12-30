import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from fal.cli.main import parse_args
from fal.cli.parser import FalParserExit
from fal.cli.versions import _rollback, _traffic
from fal.sdk import RunnerState


def _mock_connection(mock_get_client, *aliases):
    connection = MagicMock()
    connection.list_aliases.return_value = list(aliases)
    connection.create_alias.return_value = aliases[0]
    connection.list_alias_runners.return_value = []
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


@patch("fal.cli.versions.get_client")
def test_deploy_splits_traffic_around_the_current_revision(mock_get_client):
    connection = _mock_connection(mock_get_client, _alias())

    _run(["versions", "deploy", "myapp", "v1@90", "v2@10"])

    connection.create_alias.assert_called_once_with(
        "myapp",
        "v1",
        None,
        environment_name=None,
        revisions={"v1": 90, "v2": 10},
    )


@patch("fal.cli.versions.get_client")
def test_deploy_single_revision_gets_all_traffic(mock_get_client):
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


def _runner(revision, state=RunnerState.IDLE):
    return SimpleNamespace(revision=revision, state=state)


def _printed(console):
    return [call.args[0] for call in console.print.call_args_list]


@patch("fal.cli.versions.time.sleep")
@patch("fal.cli.versions.get_client")
def test_deploy_waits_for_the_canary_runner(mock_get_client, mock_sleep):
    split = _alias(revisions={"v1": 90, "v2": 10})
    connection = _mock_connection(mock_get_client, split)
    connection.list_alias_runners.side_effect = [
        [_runner("v1")],
        [_runner("v1"), _runner("v2", RunnerState.SETUP)],
        [_runner("v1"), _runner("v2")],
    ]

    args = parse_args(["versions", "deploy", "myapp", "v1@90", "v2@10"])
    args.console = MagicMock()
    args.func(args)

    printed = _printed(args.console)
    assert "Starting runner for revision v2." in printed
    assert "Runner for revision v2 up." in printed
    assert printed[-1].endswith("Deployed successfully")
    assert mock_sleep.call_count == 2


@patch("fal.cli.versions.time.sleep")
@patch("fal.cli.versions.get_client")
def test_deploy_waits_for_every_new_revision(mock_get_client, mock_sleep):
    split = _alias(revisions={"v1": 80, "v2": 10, "v3": 10})
    connection = _mock_connection(mock_get_client, split)
    connection.list_alias_runners.side_effect = [
        [_runner("v1")],
        [_runner("v1"), _runner("v2")],
        [_runner("v1"), _runner("v2"), _runner("v3")],
    ]

    args = parse_args(["versions", "deploy", "myapp", "v1@80", "v2@10", "v3@10"])
    args.console = MagicMock()
    args.func(args)

    printed = _printed(args.console)
    assert printed.index("Runner for revision v2 up.") < printed.index(
        "Runner for revision v3 up."
    )
    assert printed[-1].endswith("Deployed successfully")
    assert mock_sleep.call_count == 2


@patch("fal.cli.versions.time.sleep")
@patch("fal.cli.versions.get_client")
def test_deploy_fails_when_the_canary_is_removed(mock_get_client, _sleep):
    connection = _mock_connection(
        mock_get_client, _alias(revisions={"v1": 90, "v2": 10})
    )
    connection.list_alias_runners.return_value = [_runner("v1")]
    connection.list_aliases.return_value = [_alias()]

    with pytest.raises(RuntimeError, match="v2 was removed from myapp"):
        _run(["versions", "deploy", "myapp", "v1@90", "v2@10"])


@pytest.mark.parametrize(
    "argv, runners",
    [
        ([], []),
        (["--detach"], [_runner("v1")]),
    ],
)
@patch("fal.cli.versions.time.sleep")
@patch("fal.cli.versions.get_client")
def test_deploy_does_not_wait(mock_get_client, mock_sleep, argv, runners):
    connection = _mock_connection(
        mock_get_client, _alias(revisions={"v1": 90, "v2": 10})
    )
    connection.list_alias_runners.return_value = runners

    _run(["versions", "deploy", "myapp", "v1@90", "v2@10", *argv])

    mock_sleep.assert_not_called()


def test_deploy_rejects_bad_percent():
    with pytest.raises(FalParserExit):
        parse_args(["versions", "deploy", "myapp", "v1@101"])


@patch("fal.cli.versions.get_client")
def test_rollback_returns_to_the_current_revision(mock_get_client):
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
    assert _printed(args.console)[-1].endswith("Rolled back successfully")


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

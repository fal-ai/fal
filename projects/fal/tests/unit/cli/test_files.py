from unittest.mock import MagicMock, patch

import pytest
from rich.console import Console

from fal.cli.files import _usage
from fal.cli.main import parse_args


@pytest.mark.parametrize(
    "used, quota, expected",
    [
        (2_000_000_000_000, 5_000_000_000_000, "Used: 2.00 TB of 5.00 TB (40.0%)\n"),
        (2_000_000_000_000, None, "Used: 2.00 TB (no quota)\n"),
        (999_999_999_999, None, "Used: 1.00 TB (no quota)\n"),
    ],
)
def test_usage(used, quota, expected):
    args = parse_args(["files", "usage"])
    assert args.func == _usage
    args.console = Console(record=True, width=200)
    fs = MagicMock()
    fs._request.return_value.json.return_value = {
        "used_bytes": used,
        "quota_bytes": quota,
    }
    with patch("fal.cli.files._get_fs", return_value=fs):
        _usage(args)
    fs._request.assert_called_once_with("GET", "/files/usage")
    assert args.console.export_text() == expected

import pytest

from fal.cli.main import parse_args
from fal.cli.volumes import _create, _list


def test_create():
    args = parse_args(["volumes", "create", "my-volume"])
    assert args.func == _create
    assert args.name == "my-volume"


@pytest.mark.parametrize("command", ["list", "ls"])
def test_list(command):
    args = parse_args(["volumes", command])
    assert args.func == _list

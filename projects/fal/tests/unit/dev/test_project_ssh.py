from unittest.mock import MagicMock

import pytest

from dev.fakes import make_box
from fal.dev.errors import DevError
from fal.dev.project_box import prepare_ssh


def test_project_ssh_setup_includes_runner_error():
    box = make_box()
    box.run = MagicMock(
        return_value=(1, "Project SSH requires root, openssh-server and ssh-keygen.\n")
    )

    with pytest.raises(DevError, match="openssh-server"):
        prepare_ssh(box, "cpu", {"environment": "container"})

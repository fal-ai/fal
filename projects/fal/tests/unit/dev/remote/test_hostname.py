import shlex
import socket
import subprocess
import sys

import pytest

from fal.dev.remote import hostname

SOURCE = (
    __import__("pathlib").Path(hostname.__file__).with_name("scripts")
    / "hostname_shim.c"
).read_text()


def test_env_words_name_the_sandbox_and_preload_the_shim(tmp_path):
    lib = tmp_path / "hostname_shim.so"

    words = hostname.env_words(lib, "my-box")

    assert shlex.split(words) == ["SANDBOX_HOSTNAME=my-box", f"LD_PRELOAD={lib}"]


def test_without_a_shim_the_command_is_unchanged():
    assert hostname.env_words(None, "my-box") == ""


def _runner(tmp_path, probe_output, probe_code=0):
    def runner(argv, timeout=30, env=None):
        if argv[0] == "cc":
            (tmp_path / "hostname_shim.so").write_text("")
            return 0, ""
        return probe_code, probe_output

    return runner


def test_a_failed_compile_gives_no_shim_and_says_why(tmp_path):
    said = []

    def broken(argv, timeout=30, env=None):
        return 1, "cc: not found"

    assert hostname.build(SOURCE, tmp_path, runner=broken, log=said.append) is None
    assert "cc: not found" in said[0]


def test_a_compile_that_leaves_no_library_gives_no_shim(tmp_path):
    said = []
    runner = lambda *a, **k: (0, "")  # noqa: E731

    assert hostname.build(SOURCE, tmp_path, runner=runner, log=said.append) is None
    assert said


def test_a_library_that_reports_the_sandbox_name_is_the_shim(tmp_path):
    runner = _runner(tmp_path, hostname.PROBE_NAME + "\n")

    assert hostname.build(SOURCE, tmp_path, runner=runner) == (
        tmp_path / "hostname_shim.so"
    )


def test_a_library_ld_so_refuses_gives_no_shim_even_with_exit_zero(tmp_path):
    """ld.so prints "cannot be preloaded: ignored" and still exits 0."""
    said = []
    runner = _runner(
        tmp_path,
        "ERROR: ld.so: object 'x.so' from LD_PRELOAD cannot be preloaded "
        "(failed to map segment from shared object): ignored.\nsome-uuid\n",
    )

    assert hostname.build(SOURCE, tmp_path, runner=runner, log=said.append) is None
    assert "does not load" in said[0]


def test_an_unwritable_folder_gives_no_shim_and_says_why(tmp_path):
    said = []
    blocker = tmp_path / "file"
    blocker.write_text("")

    assert hostname.build(SOURCE, blocker / "sub", log=said.append) is None
    assert "cannot write" in said[0]


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="LD_PRELOAD")
def test_a_preloaded_process_reports_the_sandbox_name(tmp_path):
    lib = hostname.build(SOURCE, tmp_path)
    if lib is None:
        pytest.skip("no C compiler")

    out = subprocess.run(
        [
            "env",
            *hostname.env_words(lib, "my-box").split(),
            sys.executable,
            "-c",
            "import socket; print(socket.gethostname())",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()

    assert out == "my-box"


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="LD_PRELOAD")
def test_a_child_of_a_preloaded_process_keeps_the_real_name_and_no_preload(tmp_path):
    lib = hostname.build(SOURCE, tmp_path)
    if lib is None:
        pytest.skip("no C compiler")
    child = (
        "import os, socket, subprocess, sys;"
        "r = subprocess.run([sys.executable, '-c', "
        "'import os, socket; print(socket.gethostname(), "
        "os.environ.get(\\'LD_PRELOAD\\'), "
        "os.environ.get(\\'SANDBOX_HOSTNAME\\'))'], "
        "capture_output=True, text=True).stdout.split();"
        "print(socket.gethostname(), *r)"
    )

    out = subprocess.run(
        [
            "env",
            *hostname.env_words(lib, "my-box").split(),
            sys.executable,
            "-c",
            child,
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()

    assert out[0] == "my-box"
    assert out[1] == socket.gethostname()
    assert out[2:] == ["None", "None"]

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

    assert words == f"SANDBOX_HOSTNAME=my-box LD_PRELOAD={lib} "


def test_without_a_shim_the_command_is_unchanged():
    assert hostname.env_words(None, "my-box") == ""


def test_a_failed_compile_gives_no_shim(tmp_path):
    def broken(argv, timeout=30, env=None):
        return 1, "cc: not found"

    assert hostname.build(SOURCE, tmp_path, runner=broken) is None


def test_a_compile_that_leaves_no_library_gives_no_shim(tmp_path):
    assert hostname.build(SOURCE, tmp_path, runner=lambda *a, **k: (0, "")) is None


def test_a_loadable_library_is_the_shim(tmp_path):
    def runner(argv, timeout=30, env=None):
        if argv[0] == "cc":
            (tmp_path / "hostname_shim.so").write_text("")
        return 0, ""

    assert hostname.build(SOURCE, tmp_path, runner=runner) == (
        tmp_path / "hostname_shim.so"
    )


def test_a_library_that_cannot_load_gives_no_shim(tmp_path):
    def runner(argv, timeout=30, env=None):
        if argv[0] == "cc":
            (tmp_path / "hostname_shim.so").write_text("")
            return 0, ""
        return 1, "cannot be preloaded"

    assert hostname.build(SOURCE, tmp_path, runner=runner) is None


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

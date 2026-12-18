import io
import subprocess
import sys

from rich.console import Console

from fal.dev import loading
from fal.dev.loading import Loading


class _Tty(io.StringIO):
    encoding = "utf-8"

    def isatty(self):
        return True


def _text(renderable, width=80) -> str:
    console = Console(record=True, width=width, force_terminal=False, color_system=None)
    console.print(renderable)
    return console.export_text()


def test_import_is_free():
    # Only what `fal` itself loads: no rich.live or rich.panel for a wait.
    code = (
        "import sys, fal; before = set(sys.modules); import fal.dev.loading; "
        "new = set(sys.modules) - before; "
        "new -= {'fal.dev', 'fal.dev.envvars', 'fal.dev.loading'}; "
        "assert not new, sorted(new)"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_frames_are_deterministic():
    a = _text(loading.panel_body(12.5, "model load", expected=35))
    b = _text(loading.panel_body(12.5, "model load", expected=35))
    assert a == b
    assert a != _text(loading.panel_body(13.5, "model load", expected=35))


def test_panel_body_shows_status_elapsed_and_typical_time():
    text = _text(
        loading.panel_body(64, "waiting for a runner: requested", expected=100)
    )
    assert "waiting for a runner: requested  1m04s  typically ~1m40s" in text


def test_panel_body_has_the_headline_and_status():
    headline, expected = loading.STATES["weights"]
    text = _text(
        loading.panel_body(9, "model load", expected=expected, headline=headline)
    )
    lines = text.splitlines()
    assert lines[0].strip() == "loading the model"
    assert "model load  9s  typically ~35s" in text


def test_status_text_is_never_scrambled():
    for t in (0.0, 1.3, 3.15, 6.2, 9.31):
        text = _text(loading.panel_body(t, "model load", headline="keep me"))
        assert "keep me" in text and "model load" in text


def test_narrow_terminals_get_one_line():
    wait = Loading("waiting for a runner", expected=100, animate=False)
    text = _text(wait.renderable(50, 40), width=50)
    assert len(text.strip().splitlines()) == 1
    assert "waiting for a runner" in text


def test_wide_terminals_get_the_panel_with_title_and_subtitle():
    wait = Loading(
        "waiting", title="GPU", subtitle="runner pending", hint="hint", animate=False
    )
    text = _text(wait.renderable(100, 40), width=100)
    assert " GPU " in text.splitlines()[0]
    assert "runner pending" in text and "hint" in text


def test_animation_switches():
    env = {"TERM": "xterm-256color"}
    assert loading.animation_enabled(_Tty(), env)
    assert not loading.animation_enabled(io.StringIO(), env)
    assert not loading.animation_enabled(_Tty(), {**env, "NO_COLOR": "1"})
    assert not loading.animation_enabled(_Tty(), {"TERM": "dumb"})
    assert not loading.animation_enabled(
        _Tty(), {**env, "FAL_SANDBOX_NO_ANIMATION": "1"}
    )
    latin = _Tty()
    latin.encoding = "latin-1"
    assert not loading.animation_enabled(latin, env)


def test_plain_mode_prints_status_changes():
    out = io.StringIO()
    wait = Loading("waiting", stream=out, animate=False)
    wait.update("not shown before start")
    with wait:
        wait.update("waiting: provisioning")
        wait.say("  a log line")
    assert out.getvalue().splitlines() == [
        "not shown before start ...",
        "waiting: provisioning ...",
        "  a log line",
    ]


def test_plain_and_narrow_modes_keep_the_headline():
    headline = "loading the model"
    out = io.StringIO()
    with Loading("model load", headline=headline, stream=out, animate=False) as wait:
        assert headline in _text(wait.renderable(59, 40), width=59)
    assert out.getvalue() == f"{headline} ...\n"


def test_narrow_line_drops_the_hint_instead_of_cutting_it():
    text = _text(loading.one_line(0, 50, "waiting for a runner: pending", 100), 50)
    assert "typically" not in text and "\u2026" not in text


def test_start_is_idempotent_and_close_is_safe():
    out = io.StringIO()
    wait = Loading("waiting", stream=out, animate=False)
    wait.start()
    wait.start()
    wait.close()
    wait.close()
    assert out.getvalue() == "waiting ...\n"


def test_animated_wait_clears_itself():
    out = _Tty()
    with Loading("waiting", stream=out, animate=True) as wait:
        wait.say("above the panel")
    assert "above the panel" in out.getvalue()


def test_panel_drops_the_hint_rather_than_cut_it():
    body = loading.panel_body(42, "waiting for a runner: pending", expected=100)
    assert "typically" not in _text(body, width=48)
    assert "typically ~1m40s" in _text(body, width=80)


def test_without_animation_the_body_is_text_only():
    body = loading.panel_body(
        9, "model load", expected=35, headline="restarting", animate=False
    )
    text = _text(body)
    assert text.splitlines() == ["restarting", "model load  9s  typically ~35s"]
    assert all(ord(ch) < 0x2800 for ch in text)


def test_plain_start_line_says_how_long_it_usually_takes():
    out = io.StringIO()
    with Loading("waiting for a runner", expected=100, stream=out, animate=False):
        pass
    assert out.getvalue() == "waiting for a runner ... (typically ~1m40s)\n"

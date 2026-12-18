"""Loading states for `fal sandbox` waits.

A panel with a spinner, the real status, the elapsed time and the typical
duration while something slow happens.

`Loading` runs a wait in a terminal (`fal sandbox up`); `panel_body` draws one
frame for a caller's own render loop. Without a TTY, with ``NO_COLOR``,
``TERM=dumb``, a non-UTF-8 stream or ``FAL_SANDBOX_NO_ANIMATION=1``, `Loading`
prints plain status lines instead.

rich is imported only when something is drawn: importing this module is free.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from typing import TYPE_CHECKING, Callable, Mapping

from fal.dev import envvars

if TYPE_CHECKING:
    from rich.console import Console, RenderableType
    from rich.live import Live
    from rich.text import Text

FPS = 12
HEARTBEAT_SECONDS = 30
NO_ANIMATION_ENV = "FAL_SANDBOX_NO_ANIMATION"
# Narrower or shorter terminals get one line instead of the panel.
MIN_PANEL_WIDTH = 60
MIN_PANEL_HEIGHT = 12

# Waits of `fal sandbox`: label and typical seconds, from real runs.
STATES: dict[str, tuple[str, int]] = {
    "gpu-runner": ("waiting for a runner", 100),
    "weights": ("loading the model", 35),
}

# Runner states, as the platform names them, in words.
RUNNER_PHASES = {
    "pending": "queued",
    "docker_pull": "pulling the image",
    "setup": "starting the sandbox",
}
# A wait at least this long ends with the terminal bell, for whoever looked away.
BELL_SECONDS = 20


def runner_phase(states: str) -> str:
    """'docker_pull, setup' -> 'pulling the image, starting the box'."""
    return ", ".join(RUNNER_PHASES.get(s.strip(), s.strip()) for s in states.split(","))


# Named ANSI colors: the terminal's palette keeps them readable.
BORDER = "bright_black"
ACCENT = "cyan"
ERROR = "red"
MUTED = "dim"
TITLE = "bold default"


def format_elapsed(seconds: float) -> str:
    total = int(seconds)
    if total < 60:
        return f"{total}s"
    return f"{total // 60}m{total % 60:02d}s"


def status_line(
    t: float, text: str, elapsed: float, hint: str = "", *, spinner: bool = True
) -> Text:
    """Spinner, status, elapsed time and a dim hint such as 'typically ~35s'."""
    from rich.text import Text

    from fal.console.icons import BRAILLE_SPINNER

    line = Text(no_wrap=True, overflow="ellipsis")
    if spinner:
        frame = BRAILLE_SPINNER[int(t * 10) % len(BRAILLE_SPINNER)]
        line.append(f"{frame} ", ACCENT)
    line.append(text)
    line.append(f"  {format_elapsed(elapsed)}", style="bold")
    if hint:
        line.append(f"  {hint}", style=f"default {MUTED}")
    return line


def typically(expected: float | None) -> str:
    return f"typically ~{format_elapsed(expected)}" if expected else ""


class StatusLine:
    """status_line that drops its hint rather than cut it when space is short."""

    def __init__(self, t: float, text: str, hint: str, spinner: bool = True):
        self.t, self.text, self.hint, self.spinner = t, text, hint, spinner

    def __rich_console__(self, console, options):
        t, text, spinner = self.t, self.text, self.spinner
        line = status_line(t, text, t, self.hint, spinner=spinner)
        if line.cell_len > options.max_width:
            line = status_line(t, text, t, spinner=spinner)
        yield line


def panel_body(
    t: float,
    status: str,
    *,
    expected: float | None = None,
    headline: str | None = None,
    extra: list | None = None,
    animate: bool = True,
) -> RenderableType:
    """What goes inside a panel while waiting: [headline], status, [extra].

    `t` is the seconds since the wait began. Without `animate` (the switches
    in animation_enabled), the spinner is left out.
    """
    from rich.console import Group
    from rich.text import Text

    parts: list = []
    if headline:
        parts.append(Text(headline, style="bold"))
    parts.append(StatusLine(t, status, typically(expected), spinner=animate))
    return Group(*parts, *(extra or []))


def one_line(t: float, width: int, status: str, expected: float | None) -> Text:
    """The status on one line, for narrow terminals."""
    line = status_line(t, status, t, typically(expected))
    if line.cell_len > width:
        line = status_line(t, status, t)  # drop the hint rather than cut it
    line.truncate(width, overflow="ellipsis")
    return line


def panel(content: RenderableType, title: str | Text, **kwargs):
    """A frame: rounded, muted, bold title on the left."""
    from rich.box import ROUNDED
    from rich.panel import Panel
    from rich.text import Text

    if isinstance(title, str):
        title = Text(title, style=TITLE)
    return Panel(
        content,
        title=title,
        title_align="left",
        box=ROUNDED,
        border_style=BORDER,
        **kwargs,
    )


# --- switches and the runner ---------------------------------------------


def animation_enabled(stream=None, environ: Mapping[str, str] | None = None) -> bool:
    """False for non-TTYs, NO_COLOR, TERM=dumb, non-UTF-8 and the off switch."""
    env = os.environ if environ is None else environ
    stream = sys.stderr if stream is None else stream
    if envvars.get(NO_ANIMATION_ENV, env).strip().lower() not in (
        "",
        "0",
        "false",
        "no",
    ):
        return False
    if env.get("NO_COLOR") or env.get("TERM", "").lower() == "dumb":
        return False
    try:
        if not stream.isatty():
            return False
    except (AttributeError, ValueError):
        return False
    encoding = (getattr(stream, "encoding", None) or "").lower().replace("-", "")
    return encoding.startswith("utf")


class Loading:
    """Context manager for a wait: a panel when animating, else plain lines.

    Messages written with `say` while the panel is up print above it.
    """

    def __init__(
        self,
        status: str,
        *,
        title: str = "",
        expected: float | None = None,
        headline: str | None = None,
        hint: str | None = None,
        subtitle: str | None = None,
        stream=None,
        animate: bool | None = None,
        environ: Mapping[str, str] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.status = status
        self.title = title
        self.expected = expected
        self.headline = headline
        self.hint = hint
        self.subtitle = subtitle
        self._stream = sys.stderr if stream is None else stream
        self._clock = clock
        self._animate = (
            animation_enabled(self._stream, environ) if animate is None else animate
        )
        self._start = clock()
        self._live: Live | None = None
        self._console: Console | None = None
        self._stop = threading.Event()
        self._started = False
        self._closed = False

    @property
    def started(self) -> bool:
        return self._started

    @property
    def elapsed(self) -> float:
        return self._clock() - self._start

    def update(self, status: str) -> None:
        if status != self.status:
            self.status = status
            if self._started and not self._animate:
                self.say(f"{status} ...")

    def say(self, line: str) -> None:
        if self._console is not None:
            self._console.print(line, markup=False, highlight=False)
        else:
            # One write, so a heartbeat from its thread cannot split a log line.
            self._stream.write(line + "\n")
            self._stream.flush()

    @property
    def summary(self) -> str:
        """The wait in one line: the headline when there is one."""
        return self.headline or self.status

    def renderable(self, width: int, height: int) -> RenderableType:
        from rich.text import Text

        t = self.elapsed
        if width < MIN_PANEL_WIDTH or height < MIN_PANEL_HEIGHT:
            return one_line(t, width, self.summary, self.expected)
        extra = [Text(self.hint, style=f"default {MUTED}")] if self.hint else None
        body = panel_body(
            t,
            self.status,
            expected=self.expected,
            headline=self.headline,
            extra=extra,
        )
        subtitle = (
            Text(self.subtitle, style=f"default {MUTED}") if self.subtitle else None
        )
        return panel(
            body,
            self.title,
            subtitle=subtitle,
            subtitle_align="right",
            width=min(width, 100),
        )

    def _renderable(self):
        assert self._console is not None
        width, height = self._console.size
        return self.renderable(width, height)

    def start(self) -> Loading:
        """Begin showing the wait (once); the elapsed time counts from here."""
        if self._started:
            return self
        self._started = True
        self._start = self._clock()
        if self._animate:
            from rich.console import Console
            from rich.live import Live

            self._console = Console(file=self._stream, highlight=False)
            self._live = Live(
                get_renderable=self._renderable,
                console=self._console,
                refresh_per_second=FPS,
                transient=True,
            )
            self._live.start()
        else:
            hint = typically(self.expected)
            self.say(f"{self.summary} ..." + (f" ({hint})" if hint else ""))
            threading.Thread(target=self._beat, daemon=True).start()
        return self

    def __enter__(self) -> Loading:
        return self.start()

    def _beat(self) -> None:
        while not self._stop.wait(HEARTBEAT_SECONDS):
            self.say(f"still {self.summary} ({format_elapsed(self.elapsed)})")

    def close(self) -> None:
        """Clear the animation without a final line."""
        if self._closed:
            return
        self._closed = True
        self._stop.set()
        if self._live is not None:
            self._live.stop()
            self._live = None
            self._console = None

    def done(self) -> None:
        """Clear the wait after success; ring the bell if it was a long one."""
        self.close()
        if self._started and self.elapsed >= BELL_SECONDS:
            try:
                if self._stream.isatty():
                    self._stream.write("\a")
                    self._stream.flush()
            except (AttributeError, ValueError, OSError):
                pass

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

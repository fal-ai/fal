"""Status rendering helpers for `fal sandbox`: state colors and time formatting."""

from __future__ import annotations

SUCCESS = "green"
WARNING = "yellow"
ERROR = "red"

STATE_STYLES = {
    "running": SUCCESS,
    "starting": WARNING,
    "stopping": WARNING,
    "stopped": ERROR,
    "failed": ERROR,
}


def duration(seconds: float | None) -> str:
    if seconds is None:
        return "-"
    seconds = int(max(seconds, 0))
    if seconds < 60:
        return f"{seconds}s"
    minutes, seconds = divmod(seconds, 60)
    if minutes < 60:
        return f"{minutes}m {seconds:02d}s"
    hours, minutes = divmod(minutes, 60)
    if hours < 48:
        return f"{hours}h {minutes:02d}m"
    return f"{hours // 24}d {hours % 24}h"


def ago(then: float | None, now: float) -> str:
    return "never" if not then else f"{duration(now - then)} ago"

"""Personal GPU dev boxes on fal, driven by `fal sandbox` (experimental).

Layout:

- cli/: the `fal sandbox` command line. parser.py defines every command and
  imports nothing heavy; a command's handler is imported only when it runs.
- box.py, state.py: the laptop side of a box.
- dash/: the `fal sandbox dash` terminal dashboard.
- media/: image and video results shown inline in the terminal
  (`fal sandbox view`).
- remote/: what runs on the box (its fal App, the dashboard probe). It never
  imports the laptop side.

The package is self-contained and only imported when `fal sandbox` runs, so it can
move to a separate plugin package without code changes. Optional heavy
dependencies belong behind a `fal[sandbox]` extra (none exists yet).

A box is one trust domain: everything on it runs as root, including the idle
watchdog that holds the team's FAL_SANDBOX_ADMIN_KEY, so code you run there (your
model, Claude) can read that key.
"""

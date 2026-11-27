#!/bin/bash
# Saves $WORK to $SNAPSHOT.
# The box runs it every $INTERVAL min and before it stops; `fal dev down` runs it
# too. --force saves even without changes. When the snapshot could not be
# restored, saves go beside it; --overwrite replaces it instead.
# box_app.py fills in the capitalized names when it installs this script.
set -euo pipefail
exec 9>/tmp/devbox-save.lock
flock 9
stamp=$STAMP
me=$(hostname)
if [ -f $WORK_PENDING ]; then
    echo "devbox-save: $WORK is not restored on this runner yet; nothing to save"
    exit $PENDING_EXIT
fi
dest=$SNAPSHOT
if [ -f $SAVES_BLOCKED ] && [ "${1:-}" != --overwrite ]; then
    dest=$SNAPSHOT.unrestored-$me
fi
if [ "${1:-}" != --force ] && [ "${1:-}" != --overwrite ] && [ -f "$stamp" ] \
        && [ -z "$(find $WORK \( -newer "$stamp" -o -cnewer "$stamp" \) -print -quit)" ]; then
    echo "devbox-save: no changes since the last save"
    exit 0
fi
start=$(date +%s)
touch "$stamp.next"
tmp=$SNAPSHOT.$me.tmp
# tar exits 1 when a file changes while it is read; the next save picks that up.
{ tar -C $WORK_PARENT -cf - $WORK_NAME || [ $? -eq 1 ]; } \
    | zstd -q -1 -T0 -f -o "$tmp"
# Only the lease owner replaces the snapshot; a newer runner has taken over otherwise.
owner=$(cut -d' ' -f1 $LEASE 2>/dev/null || true)
if [ -n "$owner" ] && [ "$owner" != "$me" ]; then
    kept=$SNAPSHOT.orphan-$me-$(date +%s)
    mv -f "$tmp" "$kept"
    echo "devbox-save: runner $owner now owns $WORK;" \
        "this copy was kept at $kept" >&2
    exit 1
fi
mv -f "$tmp" "$dest"
mv -f "$stamp.next" "$stamp"
size=$(du -h "$dest" | cut -f1)
if [ "$dest" != $SNAPSHOT ]; then
    echo "devbox-save: saved $WORK ($size) to $dest; $SNAPSHOT could not be" \
        "restored, so it is kept. Run devbox-save --overwrite to replace it"
    exit 0
fi
rm -f $SAVES_BLOCKED
echo "devbox-save: saved $WORK ($size) in $(( $(date +%s) - start ))s"

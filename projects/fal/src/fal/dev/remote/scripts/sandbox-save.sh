#!/bin/bash
# Saves $WORK to $SNAPSHOT.
# The box runs it every $INTERVAL min and before it stops; `fal sandbox down` runs it
# too. --force saves even without changes. --final is for a save before the
# runner stops: files changing while they are read fail it instead of passing.
# When the snapshot could not be restored, saves go beside it; --overwrite
# replaces it instead.
# box_app.py fills in the capitalized names when it installs this script.
set -euo pipefail
exec 9>/tmp/devbox-save.lock
flock 9
stamp=$STAMP
me=$(hostname)
if [ -f $WORK_PENDING ]; then
    echo "sandbox-save: $WORK is not restored on this runner yet; nothing to save"
    exit $PENDING_EXIT
fi
dest=$SNAPSHOT
if [ -f $SAVES_BLOCKED ] && [ "${1:-}" != --overwrite ]; then
    dest=$SNAPSHOT.unrestored-$me
fi
if [ "${1:-}" != --force ] && [ "${1:-}" != --overwrite ] && [ -f "$stamp" ] \
        && [ -z "$(find $WORK \( -newer "$stamp" -o -cnewer "$stamp" \) -print -quit)" ]; then
    echo "sandbox-save: no changes since the last save"
    exit 0
fi
start=$(date +%s)
touch "$stamp.next"
tmp=$SNAPSHOT.$me.tmp
# Returns tar's status, or 2 when zstd fails, so only tar's "changed" exit is 1.
pack() {
    tar -C $WORK_PARENT -cf - $WORK_NAME | zstd -q -1 -T0 -f -o "$tmp" && return 0
    local codes=("${PIPESTATUS[@]}")
    [ "${codes[1]}" -ne 0 ] && return 2
    return "${codes[0]}"
}
# tar exits 1 when a file changes while it is read; the next periodic save picks
# that up, but a final save is retried once and then fails.
rc=0
pack || rc=$?
if [ $rc -eq 1 ] && [ "${1:-}" = --final ]; then
    rc=0
    pack || rc=$?
    if [ $rc -eq 1 ]; then
        rm -f "$tmp"
        echo "sandbox-save: files in $WORK kept changing while they were saved" >&2
        exit 1
    fi
fi
if [ $rc -gt 1 ]; then
    rm -f "$tmp"
    exit $rc
fi
# Only the lease owner replaces the snapshot; a newer runner has taken over, or
# the lease cannot be read, otherwise.
owner=
for attempt in 1 2 3; do
    owner=$(cut -d' ' -f1 $LEASE 2>/dev/null || true)
    if [ -n "$owner" ] || [ $attempt -eq 3 ]; then
        break
    fi
    sleep 2
done
if [ -z "$owner" ]; then
    # One fixed name, so a lease that stays unreadable does not pile up copies.
    kept=$SNAPSHOT.unverified-$me
    mv -f "$tmp" "$kept"
    echo "sandbox-save: could not read $LEASE to confirm this runner owns $WORK;" \
        "this copy was kept at $kept" >&2
    exit 1
fi
if [ "$owner" != "$me" ]; then
    kept=$SNAPSHOT.orphan-$me
    mv -f "$tmp" "$kept"
    echo "sandbox-save: runner ${owner:-unknown} owns $WORK, not this one;" \
        "this copy was kept at $kept" >&2
    exit 1
fi
mv -f "$tmp" "$dest"
mv -f "$stamp.next" "$stamp"
size=$(du -h "$dest" | cut -f1)
if [ "$dest" != $SNAPSHOT ]; then
    echo "sandbox-save: saved $WORK ($size) to $dest; $SNAPSHOT could not be" \
        "restored, so it is kept. Run sandbox-save --overwrite to replace it"
    exit 0
fi
rm -f $SAVES_BLOCKED
echo "sandbox-save: saved $WORK ($size) in $(( $(date +%s) - start ))s"

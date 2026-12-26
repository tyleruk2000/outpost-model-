#!/usr/bin/env bash
# Make a disposable copy of a lab's data folder, enrol only the copy for saved-file
# limits, and start a second lab on it, so removing saved files can be tried without
# touching the real data. See docs/saved-file-limits.md, "Try it on a disposable copy".
#
#   scripts/retention-tryout.sh [--no-start] [SOURCE [COPY]]
#
# SOURCE is the data folder to copy (default: the repository's `data`). It is only
# read. COPY is a new folder to make (default: a new folder in the temporary
# directory); it must not exist yet. PORT is the try-out lab's port (default 18330);
# 8321 and 8399 are refused. --no-start prepares the copy and stops there.
#
# Left out of the copy: `access-token` (the real lab's sign-in secret), `fleet-key` and
# `fleet-machine-id` (its fleet key and machine identity, which a copy must not share), the
# `fleet` folder (the machines it added with their keys, and fleet records), and any
# enrolment record (`.retention-enrolment`, `.retention-admission`); the copy gets its
# own. Removed from the copy's `settings.json`: the archive folder and the named storage
# locations, so the copy cannot reach files the real lab keeps outside its data folder.
# Removed from the copy: any link that points outside the copy (for example a downloads
# folder kept on another drive); what the link pointed to is not touched.
# Paused in the copy: every download left queued, running or verifying, so the try-out
# lab makes no request to the network that the person did not ask for.
# On a Mac the copy is made of clones when it is on the same volume as SOURCE; otherwise
# the free space there is checked before copying, because the copy takes the full size,
# and a tenth of that size (at least 1 MB) must be left to spare.
#
# Written for the bash 3.2 that macOS ships: no arrays, no `[[ ]]`.
set -eu

root="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd -P)"
python="$root/server/.venv/bin/python"

say() { printf '%s\n' "$*"; }
fail() { printf '%s\n' "$*" >&2; exit 1; }

start=yes
if [ "${1:-}" = "--no-start" ]; then start=no; shift; fi
case "${1:-}" in -*) fail "Unknown option '$1'. Usage: scripts/retention-tryout.sh [--no-start] [SOURCE [COPY]]" ;; esac
[ "$#" -le 2 ] || fail "Too many arguments. Usage: scripts/retention-tryout.sh [--no-start] [SOURCE [COPY]]"

port="${PORT:-18330}"
case "$port" in
  "" | *[!0123456789]*) fail "PORT is '$port', which is not a port number." ;;
esac
# The lab reads PORT as a number, so 08321 means 8321: drop leading zeros before comparing.
while :; do case "$port" in 0?*) port="${port#0}" ;; *) break ;; esac; done
if [ "${#port}" -gt 5 ] || [ "$port" -lt 1024 ] || [ "$port" -gt 65535 ]; then
  fail "PORT is '$port'. Choose a whole number from 1024 to 65535."
fi
if [ "$port" = 8321 ] || [ "$port" = 8399 ]; then
  fail "Port $port belongs to your own lab or its try-out copy. Choose another, for example PORT=18330."
fi

[ -x "$python" ] || fail "The server's Python is not installed yet. Run: (cd server && uv sync), then this again."

source_dir="${1:-$root/data}"
[ -d "$source_dir" ] || fail "There is no data folder at '$source_dir'."
source_dir="$(CDPATH= cd -P -- "$source_dir" && pwd -P)"
[ -d "$source_dir/runs" ] || fail "'$source_dir' has no 'runs' folder, so it does not look like a lab's data folder."

# Nothing is listening on the port (connecting succeeds only if something is).
if "$python" -I -c 'import socket, sys; s = socket.socket(); s.settimeout(1); sys.exit(0 if s.connect_ex(("127.0.0.1", int(sys.argv[1]))) == 0 else 1)' "$port"; then
  fail "Something is already listening on port $port. Choose another with PORT=..."
fi

if [ "$#" -ge 2 ]; then
  copy="$2"
  [ ! -e "$copy" ] && [ ! -L "$copy" ] || fail "'$copy' already exists. Name a folder that does not exist yet."
  parent="$(dirname -- "$copy")"
  [ -d "$parent" ] || fail "The folder '$parent' does not exist."
  parent="$(CDPATH= cd -P -- "$parent" && pwd -P)"
  copy="$parent/$(basename -- "$copy")"
  case "$copy/" in "$source_dir/"*) fail "The copy cannot go inside the data folder it copies." ;; esac
  case "$source_dir/" in "$copy/"*) fail "The copy cannot contain the data folder it copies." ;; esac
  # The same folder can have more than one name (letter case on a Mac, hard-linked
  # mounts): compare each folder above the copy with the source by device and inode.
  above="$parent"
  while :; do
    [ ! "$above" -ef "$source_dir" ] || fail "The copy cannot go inside the data folder it copies."
    [ "$above" != / ] || break
    above="$(dirname -- "$above")"
  done
  mkdir -m 700 "$copy"
else
  copy="$(mktemp -d "${TMPDIR:-/tmp}/modellab-retention-tryout.XXXXXX")"
  copy="$(CDPATH= cd -P -- "$copy" && pwd -P)"
  chmod 700 "$copy"
fi

# On a Mac, cp -c makes clones: the copy shares the original's blocks until one side
# changes, so it takes almost no space and removing a file in it frees nothing of the original's.
# Clones work only within one volume. Anywhere else (another volume, or not a Mac) the copy
# takes the source's full size, so the free space there is measured first.
# Each measurement is checked here, not left to `set -e`: a command that fails must not
# stop the script without saying why, or leave the empty copy folder behind (lab-6se).
not_measured() {
  rmdir "$copy"
  fail "The space the copy needs, or the free space there, could not be measured, so nothing was copied."
}
same_volume="$("$python" -I -c 'import os, sys; print("yes" if os.stat(sys.argv[1]).st_dev == os.stat(sys.argv[2]).st_dev else "no")' "$source_dir" "$copy")" || not_measured
system="$(uname -s)" || not_measured
if [ "$system" = Darwin ] && [ "$same_volume" = yes ]; then
  copy_flags="-cRp"
else
  # du exits non-zero when it could not read part of the folder; what it printed then is
  # too little, so it is not used.
  measured="$(du -sk "$source_dir")" || not_measured
  needed="${measured%%[!0123456789]*}"
  free="$("$python" -I -c 'import os, sys; s = os.statvfs(sys.argv[1]); print(s.f_bavail * s.f_frsize // 1024)' "$copy")" || not_measured
  case "$needed" in "" | *[!0123456789]*) not_measured ;; esac
  case "$free" in "" | *[!0123456789]*) not_measured ;; esac
  # Something to spare after the copy, for the try-out lab's own new saves and for anything
  # else on that disk, and because du counts blocks as this disk lays them out, which another
  # disk may not: a tenth of the copy's size, and at least 1 MB.
  spare=$((needed / 10))
  [ "$spare" -ge 1024 ] || spare=1024
  if [ "$((needed + spare))" -gt "$free" ]; then
    rmdir "$copy"
    fail "The copy needs about ${needed} KB, with ${spare} KB to spare, and only ${free} KB is free there."
  fi
  copy_flags="-Rp"
fi

say "Copying $source_dir"
say "     to $copy"
for entry in "$source_dir"/* "$source_dir"/.[!.]* "$source_dir"/..?*; do
  [ -e "$entry" ] || [ -L "$entry" ] || continue
  case "$(basename -- "$entry")" in
    access-token | fleet-key | fleet-machine-id | fleet | .retention-enrolment | .retention-admission) continue ;;
  esac
  cp $copy_flags "$entry" "$copy/" ||
    fail "Copying '$entry' failed. Nothing in '$source_dir' was changed; delete the partial copy with: rm -rf '$copy'"
done

# A link copied as a link still points where the original did: a downloads folder the lab
# keeps on another drive, say. The try-out lab must not write or delete there, so every
# link in the copy whose target is outside the copy is removed from the copy (only the
# link; what it pointed to is not touched).
"$python" -I - "$copy" <<'PY'
import os, sys
copy = os.path.realpath(sys.argv[1])
dropped = []
for folder, folders, files in os.walk(copy, followlinks=False):
    for name in folders + files:
        path = os.path.join(folder, name)
        if os.path.islink(path):
            target = os.path.realpath(path)
            if os.path.commonpath([copy, target]) != copy:
                os.unlink(path)
                dropped.append(os.path.relpath(path, copy))
for name in sorted(dropped):
    print(f"Left out a link to storage outside the copy: {name}")
PY

# The copy's settings keep everything but the archive folder and named locations.
"$python" -I - "$copy/settings.json" <<'PY'
import json, os, sys
path = sys.argv[1]
if os.path.lexists(path):
    try:
        with open(path, encoding="utf-8") as file:
            settings = json.load(file)
    except (OSError, ValueError):
        settings = None
    if isinstance(settings, dict):
        for key in ("archive_dir", "archive_id", "storage_locations", "location_benchmarks"):
            settings.pop(key, None)
        with open(path + ".new", "w", encoding="utf-8") as file:
            json.dump(settings, file, indent=2)
        os.replace(path + ".new", path)
    else:
        # A damaged settings file reads as all defaults in the lab; the copy drops it.
        os.remove(path)
PY

# A download left queued, running or verifying carries on when a lab starts, which would
# make the try-out lab reach the network without being asked. In the copy each one is
# paused (records are `downloads/<id>.json`, see server/modellab/downloads/records.py);
# the person can resume it there if they want it. Records that cannot be read are left as
# they are: the lab sets those aside and never starts them.
"$python" -I - "$copy/downloads" <<'PY'
import json, os, stat, sys
from datetime import UTC, datetime
folder = sys.argv[1]
paused = 0
if os.path.isdir(folder) and not os.path.islink(folder):
    for name in sorted(os.listdir(folder)):
        path = os.path.join(folder, name)
        if not name.endswith(".json") or name.startswith(".") or name == "settings.json":
            continue
        try:
            if not stat.S_ISREG(os.lstat(path).st_mode):
                continue
            with open(path, encoding="utf-8") as file:
                record = json.load(file)
        except (OSError, ValueError):
            continue
        if not isinstance(record, dict) or record.get("state") not in ("queued", "running", "verifying"):
            continue
        now = datetime.now(UTC).isoformat(timespec="seconds")
        events = record.get("events") if isinstance(record.get("events"), list) else []
        record.update(state="paused", next_attempt_at=None, updated_at=now, events=[*events, {
            "at": now, "state": "paused",
            "detail": "Paused in the try-out copy, so it does not start by itself. Resume it here if you want it."}])
        with open(path + ".new", "w", encoding="utf-8") as file:
            json.dump(record, file, indent=2)
        os.replace(path + ".new", path)
        paused += 1
if paused:
    print(f"Paused {paused} unfinished download{'s' if paused != 1 else ''} in the copy, so the try-out lab starts none by itself.")
PY

# Enrol the copy, and only the copy.
(cd "$root/server" && "$python" -c 'import sys; from pathlib import Path; from modellab.catalogue.admission import enrol; enrol(Path(sys.argv[1]))' "$copy")

say ""
say "The copy is ready and enrolled: $copy"
say "Your own data folder was only read and is not enrolled."
say "Runs copied from it keep every saved file in the copy: the lab's record of each save names"
say "the original folders, so in the copy no copied save counts as written by the lab."
say "To try removing files, train a new small run in the try-out lab first."
say ""
say "To start the try-out lab on the copy again later:"
say "  MODELLAB_DATA='$copy' PORT=$port MODELLAB_NETWORK=0 MODELLAB_BIND=127.0.0.1 scripts/start.sh"
say "When you have finished, stop the try-out lab and delete the copy:"
say "  rm -rf '$copy'"
[ "$start" = yes ] || exit 0
say ""
say "Starting the try-out lab at http://127.0.0.1:$port (Ctrl-C stops it)."
MODELLAB_DATA="$copy" PORT="$port" MODELLAB_NETWORK=0 MODELLAB_BIND=127.0.0.1 exec "$root/scripts/start.sh"

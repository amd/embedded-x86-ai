#!/usr/bin/env bash
# Everything the automated tests and the notebooks need, in order (make setup). Each step is a make target
# of its own and runs again without redoing what is done, so a second `make setup` takes seconds.
#
# While it runs it keeps .setup/status.json (which step, how long it usually takes), which the notebooks read
# to say "setup is running" instead of failing, and .setup/setup.log. Only one setup runs at a time.
#
# The one thing it cannot do is install FastFlowLM, which needs your sudo password: it stops before
# the first step and names `make install-flm`.
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p .setup
exec 9>.setup/lock
flock -n 9 || { echo "setup: another setup is running (see .setup/status.json and .setup/setup.log)" >&2; exit 1; }

# target | what it does | how long it takes the first time
steps=(
  "setup-env|the Python environment: ROCm, PyTorch, LeRobot|10 to 20 minutes"
  "setup-voice|the Gemma 4 voice path: FastFlowLM's model|about 10 minutes"
  "setup-sapien|the SAPIEN twin|about 5 minutes"
  "setup-motion|SmolVLA: the arm's checkpoint and its language model|about 5 minutes"
  "setup-sam3|SAM 3: the reference, its weights, the model build|30 minutes or more"
  "setup-kernel|the notebooks' kernel|seconds"
)
total=${#steps[@]}
status=.setup/status.json

write_status() { # write_status <state> <step> <name> <note>
  /usr/bin/python3 - "$status" "$1" "$2" "$total" "$3" "$4" "$$" <<'PY'
import json, sys, time
path, state, step, total, name, note, pid = sys.argv[1:]
with open(path + ".tmp", "w", encoding="utf-8") as handle:
    json.dump({"state": state, "step": int(step), "steps": int(total), "name": name, "note": note,
               "pid": int(pid), "time": time.strftime("%Y-%m-%d %H:%M:%S")}, handle)
import os; os.replace(path + ".tmp", path)
PY
}

# A wheel cache on a nearly full disk fails an install half way: use one on the workshop's disk instead.
cache="${UV_CACHE_DIR:-$HOME/.cache/uv}"
mkdir -p "$cache"
if [[ "$(df --output=avail -BG "$cache" | tail -n1 | tr -d ' G')" -lt 20 ]]; then
  export UV_CACHE_DIR="$HOME/.cache/uv-so101"
  echo "setup: less than 20 GB free where uv's cache is ($cache); using $UV_CACHE_DIR"
fi

exec > >(tee -a .setup/setup.log) 2>&1
echo "== setup started $(date '+%F %T')"

write_status running 0 "checking what the setup needs" ""
if ! ./scripts/check_setup.py --prerequisites; then
  write_status failed 0 "prerequisites" ""
  echo "setup: fix the above, then run make setup again" >&2
  exit 1
fi

n=0
for row in "${steps[@]}"; do
  IFS='|' read -r target name note <<<"$row"
  n=$((n + 1))
  echo "== step $n of $total: $name ($note) [make $target]"
  write_status running "$n" "$name" "$note"
  if ! make --no-print-directory "$target"; then
    write_status failed "$n" "$name" "$note"
    echo "setup: step $n of $total, $name, failed; the log is .setup/setup.log" >&2
    exit 1
  fi
done
write_status ok "$total" "done" ""
echo "== setup finished $(date '+%F %T')"

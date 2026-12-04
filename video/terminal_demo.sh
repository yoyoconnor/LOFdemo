#!/usr/bin/env bash
# terminal_demo.sh: runs the terminal part of the video (Isabella 4, Kinnari 1-2).
#
#   bash video/terminal_demo.sh
#
# Each step types its command on screen and runs it for real. Press any key to
# go to the next step, so you can keep pace with the voiceovers.
#   Step 1  Isabella 4a  node cli/run_cases.js
#   Step 2  Isabella 4b  unit tests (worked example from the paper)
#   Step 3  Kinnari 1    node cli/run_cases.js  (false-alarm section)
#   Step 4  Kinnari 2    scikit-learn cross-check
set -u
cd "$(dirname "$0")/.." || exit 1

PROMPT=$'\e[1m'"${USER:-you}@$(hostname -s 2>/dev/null || echo mac) lof-field %"$'\e[0m '
TYPE_DELAY=${TYPE_DELAY:-0.035}

wait_key() { read -rsn1 _ 2>/dev/null </dev/tty || read -rsn1 _; }
type_out() { local s=$1 i; for ((i = 0; i < ${#s}; i++)); do printf '%s' "${s:i:1}"; sleep "$TYPE_DELAY"; done; }
step() {   # step <command shown and run>
  clear
  printf '%s' "$PROMPT"; sleep 0.4
  type_out "$1"; sleep 0.25; printf '\n'
  eval "$1"
  printf '\n%s' "$PROMPT"
}

# --- preflight: catch problems before you start recording ---------------------
fail=0
command -v node >/dev/null || { echo "Node.js is not installed. Install it with: brew install node"; fail=1; }
command -v python3 >/dev/null || { echo "python3 is not installed."; fail=1; }
python3 -c 'import sklearn, numpy' 2>/dev/null || { echo "scikit-learn is missing. Install it with: pip3 install -r requirements.txt"; fail=1; }
[ "$fail" = 0 ] || exit 1
if node --test --test-reporter=spec --help >/dev/null 2>&1 && [ "$(node -p 'process.versions.node.split(".")[0]')" -ge 20 ]; then
  TEST_CMD='node --test --test-reporter=spec tests/test_lof.js'
else
  TEST_CMD='node --test tests/test_lof.js'
fi
node cli/export_data.js >/dev/null   # make sure the cross-check data is current

clear
echo "Ready. Start the screen recording, then press any key to clear this message."
echo "After that, press any key to run each step (4 steps)."
wait_key
clear; printf '%s' "$PROMPT"

wait_key; step 'node cli/run_cases.js'                    # Isabella 4: "We also run every case..."
wait_key; step "$TEST_CMD"                                # Isabella 4: "...our unit tests reproduce the worked example"
wait_key; step 'node cli/run_cases.js'                    # Kinnari 1: false alarms on ordinary traffic
wait_key; step 'python3 tests/crosscheck_sklearn.py'      # Kinnari 2: matches scikit-learn
wait_key; clear

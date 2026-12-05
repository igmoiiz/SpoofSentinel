#!/usr/bin/env bash
# Train one experiment, then evaluate its best checkpoint on dev / eval / itw.
#   scripts/run_experiment.sh configs/experiments/E01.yaml [--override extra.yaml ...]
# Rerunning after a crash or power cut continues the latest unfinished run of that experiment
# (one with last.pt but no metrics.json) instead of starting a new one.
# PY selects the interpreter (default: the project venv, else python).
set -euo pipefail
cfg="$1"; shift
PY="${PY:-.venv/Scripts/python.exe}"
[ -x "$PY" ] || PY=python
id=$("$PY" -c "import sys; from spoofsentinel.config import load_config; print(load_config(sys.argv[1]).exp_id)" "$cfg")
latest() { ls -td runs/"${id}"_* 2>/dev/null | head -1 || true; }
run=$(latest)
if [ -n "$run" ] && [ -f "$run/last.pt" ] && [ ! -f "$run/metrics.json" ]; then
    "$PY" -m spoofsentinel.train --resume "$run"
else
    "$PY" -m spoofsentinel.train --cfg "$cfg" "$@"
    run=$(latest)
fi
"$PY" -m spoofsentinel.evaluate --run "$run"

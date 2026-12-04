#!/usr/bin/env bash
# Train one experiment, then evaluate its best checkpoint on dev / eval / itw.
#   scripts/run_experiment.sh configs/experiments/E01.yaml [--override extra.yaml ...]
# PY selects the interpreter (default: the project venv, else python).
set -euo pipefail
cfg="$1"; shift
PY="${PY:-.venv/Scripts/python.exe}"
[ -x "$PY" ] || PY=python
"$PY" -m spoofsentinel.train --cfg "$cfg" "$@"
id=$("$PY" -c "import sys; from spoofsentinel.config import load_config; print(load_config(sys.argv[1]).exp_id)" "$cfg")
run=$(ls -td runs/"${id}"_* | head -1)
"$PY" -m spoofsentinel.evaluate --run "$run"

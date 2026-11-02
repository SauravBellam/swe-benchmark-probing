#!/usr/bin/env bash
# Compile every script and run every selftest (local CPU or the instance). Usage: bash code/test/run_selftests.sh [python]
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${1:-python}
$PY -m py_compile *.py test/*.py && echo "compile OK"
for t in "loc_agent.py --selftest" "hop_depth.py --selftest" "tooldag_probe.py selftest" "tooldag_causal.py selftest" \
         "label_audit.py selftest" "testset.py selftest" "runner.py selftest" "analysis_secondary.py selftest"; do
  $PY $t > /tmp/selftest.log 2>&1 || { cat /tmp/selftest.log; echo "FAILED: $t"; exit 1; }
  echo "$t: $(grep -i 'ok' /tmp/selftest.log | tail -1)"
done
echo "all selftests OK"

#!/usr/bin/env bash
# Every verification, in order, on the instance. Run inside the environment made by setup_instance.sh.
#   bash code/test/verify_vm.sh WORK pre    CPU tests: selftests, edge cases, synthetic validations, report integration,
#                                           harness -> exact replay end to end, H6 mechanics (Qwen3-0.6B on CPU)
#   bash code/test/verify_vm.sh WORK post   after `runner.py all --split dev --smoke`: checks on the smoke run's real
#                                           trajectories (with logged token ids) and its outputs
# Writes WORK/logs/verify_<phase>.log and stops at the first failure.
set -euo pipefail
WORK=${1:?usage: verify_vm.sh WORK pre|post}; PHASE=${2:?pre|post}
CODE=$(cd "$(dirname "$0")/.." && pwd); T="$WORK/verify"; mkdir -p "$T" "$WORK/logs"
exec > >(tee -a "$WORK/logs/verify_$PHASE.log") 2>&1
step() { echo; echo "=== $*"; }
cd "$CODE"

if [ "$PHASE" = pre ]; then
  step "selftests";                 bash test/run_selftests.sh python
  step "edge cases";                python test/edge_cases.py
  step "synthetic probe analysis";  python test/synth_tooldag.py "$T/syn" --check
  step "synthetic behaviour";       python test/synth_behaviour.py "$T/synb" --check
  step "report integration";        python test/report_integration.py "$T/repint"
  step "tiny models (Qwen3, Gemma 4 E2B, Gemma 4 12B architectures)"; python test/tiny_models.py "$T/tiny"
  step "harness -> exact replay (Hugging Face stand-in for vLLM)"
  python test/hf_server_sim.py Qwen/Qwen3-0.6B "$T/sim"
  python - "$T/sim" <<'EOF'
import argparse, json, sys, numpy as np, tooldag_probe as tp
d = sys.argv[1]
tp.extract(argparse.Namespace(model="Qwen/Qwen3-0.6B", traces=f"{d}/traces.jsonl", results=f"{d}/results.jsonl", ids=None, n=10, max_tok=24000,
                              device="cpu", random_init=False, foreign=False, think=False, no_cache=False, out=f"{d}/exact.npz"))
M = json.loads(str(np.load(f"{d}/exact.npz", allow_pickle=True)["meta"]))
assert M["trajs"], "no trajectory with >= 2 calls was generated; rerun with another issue"
for t in M["trajs"]:
    print(t["arm"], t["replay"], "agreement", round(t["token_agreement"], 4), "logprob gap", t["logprob_absdiff_mean"])
    assert t["replay"] == "exact" and t["token_agreement"] >= 0.99 and t["logprob_absdiff_mean"] < 1e-3
assert M["check"].get("prompt_mismatch", 0) == 0
print("exact replay OK")
EOF
  step "H6 mechanics on CPU (test-only relaxed units): dose 0 is a no-op, the cached path equals a fresh forward pass"
  python tooldag_causal.py h6 --model Qwen/Qwen3-0.6B --npz "$T/sim/exact.npz" --traces "$T/sim/traces.jsonl" --results "$T/sim/results.jsonl" \
    --units 2 --device cpu --relaxed --out "$T/sim/h6.json"
  python tooldag_causal.py h6stats --h6 "$T/sim/h6.json" --out "$T/sim/h6stats.json" --boot 50
  python - "$T/sim" <<'EOF'
import json, sys
R = json.load(open(f"{sys.argv[1]}/h6stats.json"))
print({k: R[k] for k in ("n_units", "zero_check_max_abs", "fresh_check_abs", "counts")})
assert R["n_units"] >= 1, "no H6 unit: the simulated trajectories need a submit call; rerun hf_server_sim.py"
assert R["zero_check_max_abs"] < 1e-3 and R["fresh_check_abs"] < 1e-2, "H6 patching or caching is wrong"
U = json.load(open(f"{sys.argv[1]}/h6.json"))["units"]
assert all("content_gold" in u["Y"] for u in U) or "render_differs_no_content_conditions" in R["counts"], "content condition missing"
print("H6 mechanics OK")
EOF
  echo; echo "verify pre: ALL OK"

else
  R="$WORK/results/B1"; P="$WORK/probe"
  step "render check on the smoke run's trajectories (every study model)"
  for d in "$R"/*/t07_seed1; do
    tag=$(basename "$(dirname "$d")")
    hf=$(python -c "import models; print(models.hf_id('$tag'))")
    python test/render_check.py "$hf" "$d/traces.jsonl" "$d/results.jsonl" 1000
  done
  step "cached replay = fresh forward passes, per architecture, on the smoke trajectories"
  [ -d "$T/tiny" ] || python test/tiny_models.py "$T/tiny"
  for pair in "qwen3-tiny:qwen3-4b" "gemma-4-e2b-tiny:gemma-e2b" "gemma-4-12b-tiny:gemma-12b"; do
    tiny=${pair%%:*}; tag=${pair##*:}; d="$R/$tag/t07_seed1"
    [ -f "$d/traces.jsonl" ] && python test/replay_equivalence.py "$T/tiny/$tiny" "$d/traces.jsonl" "$d/results.jsonl" 3
  done
  step "replay-serving agreement (pre-specified: log-prob gap <= 0.05 nats, greedy token agreement >= 0.98)"
  python - "$P" <<'EOF'
import glob, json, sys, numpy as np, tooldag_probe as tp
bad = []
for f in sorted(glob.glob(f"{sys.argv[1]}/P1_*.npz")):
    M = json.loads(str(np.load(f, allow_pickle=True)["meta"])); s = tp.replay_summary(M)
    print(f.split("/")[-1], json.dumps({k: s[k] for k in ("n_traj", "exact_share", "token_agreement_exact_mean", "logprob_absdiff_mean", "agreement_criterion_met")}), s["check"])
    if s["check"].get("prompt_mismatch") or s["check"].get("dropped_render"): bad.append(f)
print("NOTE: the agreement criterion is a reported outcome, not a pass/fail gate; render failures are." if not bad else f"RENDER FAILURES: {bad}")
sys.exit(1 if bad else 0)
EOF
  step "PR5 / PR6 outputs (depth-0 patch must be a no-op; every depth and the dose-response present)"
  python - "$WORK/analysis" <<'EOF'
import glob, json, sys
fs = sorted(glob.glob(f"{sys.argv[1]}/pr6_*.json")); bad = []
for f in fs:
    R = json.load(open(f)); y2 = R.get("Y2", {}); z = y2.get("zero_check_depth0_max_abs")
    depths = [d for d in (".44", ".64", ".78") if any(k.startswith(f"struct@{d}_vs_") for k in y2)]
    print(f.split("/")[-1], "units", R.get("n_units"), "pairs", R.get("n_pairs"), "zero check", z, "depths", depths, "dose", R.get("dose_response"))
    if z is None or z > 1e-3: bad.append((f, "zero check"))
for f in sorted(glob.glob(f"{sys.argv[1]}/pr5_*.json")):
    R = json.load(open(f)); print(f.split("/")[-1], "units", R.get("n_units"), "criterion", R.get("criterion_half_struct_minus_value"))
print(f"PR6 problems: {bad}" if bad else ("PR5 / PR6 outputs OK" if fs else "no PR6 outputs (smoke data may have no rule-B dependencies)"))
sys.exit(1 if bad else 0)
EOF
  step "GPU memory fit checks";      grep -h '"verdict"' "$WORK"/logs/FIT_*.log || echo "no fit-check logs"
  ! grep -h '"verdict": "FAIL"' "$WORK"/logs/FIT_*.log
  step "failed jobs";               python -c "
import json; J=[json.loads(l) for l in open('$WORK/logs/jobs.jsonl')]; F=[j for j in J if not j['ok']]
[print(j['job'], j.get('error')) for j in F]; print(len(J)-len(F), 'ok,', len(F), 'failed')"
  step "budget";                    python runner.py budget --work "$WORK"
  echo; echo "verify post: done (see failed jobs above)"
fi

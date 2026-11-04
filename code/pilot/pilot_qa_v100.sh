#!/usr/bin/env bash
# Manuscript 2 pilot, part that needs no agent trajectories: controlled graph questions (graphrep qa-build / qa-run) on
# one model (default Qwen3-4B) in float32 (GPUs without bf16, e.g. V100): clean accuracy (open-book 1-hop, 2-hop, closed-book),
# interchange interventions (full state, probe direction, random, DAS ranks 1/4/16) at depths .22-.89, attention-head
# importance by attribution patching (checked against exact ablation of the top heads), top-k vs random-k ablation; DAS at
# depths .44/.64/.78. Development tasks only.
#   bash code/pilot/pilot_qa_v100.sh WORK [models]     (WORK holds data/verified.parquet, graphs/, repos/)
# Output: WORK/qa/, copied to results/power_analysis/pilot_representation/qa_v100/ of this checkout.
set -uo pipefail
WORK=${1:?usage: pilot_qa_v100.sh WORK [models]}; MODELS=${2:-Qwen/Qwen3-4B}; ITEMS=${ITEMS:-800}; NAME=${NAME:-qa_wide}
# default: the wide search on one model (all probe depths for DAS, ranks 1/4/16/64, exhaustive exact head scan)
QA_FLAGS=${QA_FLAGS:---dtype float32 --das --das-ranks 1 4 16 64 --das-epochs 2 --heads --head-method exact --head-items 40 --head-k 1 4 16 --head-random-draws 10}
CODE=$(cd "$(dirname "$0")/.." && pwd); Q="$WORK/$NAME"; OUT="$CODE/../results/power_analysis/pilot_representation/$NAME"; mkdir -p "$Q" "$OUT"
cd "$CODE"; LOG="$Q/pilot.log"; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
stamp() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
step() { local name=$1; shift; [ -f "$Q/done_$name" ] && { stamp "$name already done"; return 0; }
         local t0=$SECONDS; "$@" >> "$Q/$name.log" 2>&1; local rc=$?; stamp "$name exit=$rc $((SECONDS - t0))s"; [ $rc -eq 0 ] && touch "$Q/done_$name"; return $rc; }
while [ -f "$HOME/clone_repos.sh" ] && ! grep -q CLONE_DONE "$WORK/logs/clone.log" 2>/dev/null; do sleep 30; done
stamp "QA pilot: models $MODELS, items $ITEMS, commit $(git rev-parse --short HEAD), $(python -c 'import torch; print(torch.cuda.get_device_name(0))')"
step selftest python graphrep.py selftest
step harness_selftest python loc_agent.py --selftest
step qa_build python graphrep.py qa-build --data "$WORK/data/verified.parquet" --repos "$WORK/repos" --graphs "$WORK/graphs" --out "$Q/qa_items.jsonl" --items "$ITEMS"
for m in ${MODELS//,/ }; do
  tag=$(basename "$m" | tr 'A-Z' 'a-z')
  step "qa_$tag" python graphrep.py qa-run --model "$m" --items "$Q/qa_items.jsonl" --out "$Q/QA_$tag.json" $QA_FLAGS \
    && step "stats_$tag" python graphrep.py stats --qa "$Q/QA_$tag.json" --out "$Q/qa_stats_$tag.json"
done
python - "$Q" "$OUT" <<'PY'
import glob, json, os, shutil, sys
Q, OUT = sys.argv[1], sys.argv[2]; L = ["# Controlled graph questions, V100 float32 pilot (development tasks)", ""]
for p in sorted(glob.glob(f"{Q}/qa_stats_*.json")):
    s = json.load(open(p)); L += [f"## {s.get('model')}", f"- clean accuracy: {s.get('clean')}", f"- self-swap check (must be ~0): {s.get('zero_check_max_abs')}"]
    f = lambda e: None if not e or e.get("est") is None else [round(e["est"], 3)] + [round(c, 3) for c in e.get("ci", [])]
    L.append("- flip rate toward the counterfactual (est, CI): " + json.dumps({c: f(v) for c, v in (s.get("flip_rate") or {}).items() if c.split("@")[0] in ("full", "probe_dir", "random_r1", "das_r1", "das_r4", "das_r16", "random_r16")}))
    L.append("- subspace minus random of equal rank (margin toward counterfactual): " + json.dumps({c: f(v) for c, v in (s.get("minus_random") or {}).items()}))
    if s.get("heads"): L.append(f"- heads: accuracy {s['heads']['accuracy']}; top-k minus random-k drop " + json.dumps({k: f(v) for k, v in s['heads']['top_minus_random_drop'].items()}))
    L.append("")
open(f"{OUT}/summary.md", "w").write("\n".join(L)); print("\n".join(L))
for p in glob.glob(f"{Q}/*.json") + glob.glob(f"{Q}/*.log"): shutil.copy(p, OUT)
PY
stamp "QA pilot done -> $OUT"

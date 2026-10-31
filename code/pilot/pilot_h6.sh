#!/usr/bin/env bash
# Development pilot for Paper B's tool-output probe (H5) and its causal test (H6), on the instance, development set only.
#   bash code/pilot/pilot_h6.sh WORK [models]          (default models: qwen3-0.6b,qwen3-4b,qwen3-32b-fp8,gemma-e4b)
#   UNITS=150 bash code/pilot/pilot_h6.sh WORK ...     (H6 units per model; default 150)
# Per model: B1 seed 1 on the development tasks (4 arms) -> P1 extraction (1,000 trajectories) -> H5 analysis -> H6
# patching -> H6 statistics. Runs in WORK/pilot_h6 (data, repositories, graphs and hop labels shared with WORK, outputs
# separate). A failed model is logged and the others continue. Results: WORK/pilot_h6/analysis/, and a copy in
# results/power_analysis/pilot_h6/ of this checkout (summary.md, summary.json, per-model JSON, log).
set -uo pipefail
WORK=${1:?usage: pilot_h6.sh WORK [models]}; MODELS=${2:-qwen3-0.6b,qwen3-4b,qwen3-32b-fp8,gemma-e4b}; UNITS=${UNITS:-150}
CODE=$(cd "$(dirname "$0")/.." && pwd); PW="$WORK/pilot_h6"; OUT="$CODE/../results/power_analysis/pilot_h6"
mkdir -p "$PW/analysis" "$PW/logs" "$OUT"
for d in data repos graphs hop; do [ -e "$PW/$d" ] || ln -s "$WORK/$d" "$PW/$d"; done
LOG="$PW/logs/pilot_h6.log"; cd "$CODE"
stamp() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
run() { local name=$1; shift; local t0=$SECONDS; "$@" >> "$PW/logs/$name.log" 2>&1; local rc=$?
        stamp "$name exit=$rc $((SECONDS - t0))s"; return $rc; }

stamp "pilot start: models $MODELS, units $UNITS, commit $(git rev-parse --short HEAD)"
run behaviour_P1 python runner.py all --work "$PW" --split dev --gpus 0 --only B1,P1 --models "$MODELS" --decodings t07_seed1
for tag in ${MODELS//,/ }; do
  hf=$(python -c "import models; print(models.hf_id('$tag'))"); R="$PW/results/B1/$tag/t07_seed1"; N="$PW/probe/P1_$tag.npz"
  [ -f "$N" ] || { stamp "$tag: no P1 extraction, skipped"; continue; }
  run "H5_$tag" python tooldag_probe.py analyze-responses --inputs "$N" --labels gold,uptake --graphs "$PW/graphs" --core \
      --out "$PW/analysis/probe_resp_$tag.json"
  run "H6_$tag" python tooldag_causal.py h6 --model "$hf" --npz "$N" --traces "$R/traces.jsonl" --results "$R/results.jsonl" \
      --graphs "$PW/graphs" --units "$UNITS" --out "$PW/probe/H6_$tag.json" \
    && run "H6stats_$tag" python tooldag_causal.py h6stats --h6 "$PW/probe/H6_$tag.json" --out "$PW/analysis/h6_$tag.json"
done

python - "$PW" "$OUT" <<'EOF'
import glob, json, os, shutil, sys
PW, OUT = sys.argv[1], sys.argv[2]; S = {}
J = lambda p: json.load(open(p)) if os.path.exists(p) else None
for p in sorted(glob.glob(f"{PW}/probe/P1_*.npz")):
    tag = os.path.basename(p)[3:-4]; s = S[tag] = {}
    r = J(f"{PW}/analysis/probe_resp_{tag}.json")
    if r:
        r = next(iter(r.values()))
        for lab in ("gold", "uptake"):
            e = r.get(lab, {})
            s[f"H5_{lab}"] = {k: e.get(k) for k in ("n_responses", "pos", "positive_rate", "n_tasks", "error")} | {"R": e.get("R")}
    h = J(f"{PW}/analysis/h6_{tag}.json")
    if h:
        s["H6"] = {k: h.get(k) for k in ("n_candidates", "n_units", "counts", "zero_check_max_abs", "fresh_check_abs", "direction_heldout_auroc_mean",
                                         "erase_minus_random", "erase_minus_random_close_only@all", "content_gold_minus_nongold",
                                         "erase_share_of_content_effect@all", "primary_single_exposure", "dose_mean_drop@all")}
        s["H6"]["readout_mean"] = {c: h["readout_mean"].get(c) for c in ("clean", "erase@.44", "random@.44", "erase@all", "content_gold")}
json.dump(S, open(f"{OUT}/summary.json", "w"), indent=1, default=float)
f = lambda e, k="tau": "n/a" if not e or e.get(k) is None else f"{e[k]:.3f}"
ci = lambda e: "" if not e or not e.get("ci") else f" [{e['ci'][0]:.3f}, {e['ci'][1]:.3f}]"
L = ["# H5 / H6 development pilot", "", "| model | H5 R_gold | H5 R_uptake | H6 units / candidates | erase − random @.44 | @.64 | @.78 | @all | close only @all | content gold − nongold | tasks for 80% (primary) |",
     "|---|---|---|---|---|---|---|---|---|---|---|"]
for tag, s in S.items():
    g, u, h = (s.get("H5_gold") or {}).get("R"), (s.get("H5_uptake") or {}).get("R"), s.get("H6") or {}
    e = h.get("erase_minus_random") or {}
    L.append(f"| {tag} | {f(g, 'est')}{ci(g)} | {f(u, 'est')}{ci(u)} | {h.get('n_units', 'n/a')} / {h.get('n_candidates', 'n/a')} | "
             + " | ".join(f"{f(e.get(F))} (p {f(e.get(F), 'p_signflip')})" for F in (".44", ".64", ".78", "all"))
             + f" | {f(h.get('erase_minus_random_close_only@all'))} | {f(h.get('content_gold_minus_nongold'))}{ci(h.get('content_gold_minus_nongold'))} | "
             + f"{(e.get('all') or {}).get('tasks_for_80pct_power_holm9', 'n/a')} |")
L += ["", "Checks per model (must hold): zero_check_max_abs < 1e-3, fresh_check_abs < 1e-2. Full numbers: summary.json, h6_<model>.json, probe_resp_<model>.json."]
open(f"{OUT}/summary.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
for p in glob.glob(f"{PW}/analysis/*.json") + [f"{PW}/logs/pilot_h6.log"]: shutil.copy(p, OUT)
EOF
stamp "pilot done -> $OUT"

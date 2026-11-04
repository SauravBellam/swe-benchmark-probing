#!/usr/bin/env bash
# Paper B development pilot (DESIGN_PAPER_B.md 6), development set (SWE-bench Verified) only. Phase 1 (PHASE=direction,
# default) is the direction check: is the size gap there and is it causally exposure headroom? Its verdict goes to
# results/power_analysis/pilot_paperB/DIRECTION.md. Manuscript 1 runs on the first instance; manuscript 2 on its own.
#   PHASE=direction      bash code/pilot/pilot_paperB.sh WORK   manuscript 1 (Paper B Part 1): is the size gap exposure headroom?
#   PHASE=uptake         bash code/pilot/pilot_paperB.sh WORK   manuscript 1 (Paper B Part 2): tool-output probe and erasure
#   PHASE=representation bash code/pilot/pilot_paperB.sh WORK   manuscript 2 (its own instance): how the tools are represented
#   [models] default: qwen3-1.7b,qwen3-4b,qwen3-32b-fp8,gemma-e4b (Gemma 4 is gated: hf auth login first)
#   env: N_TRAJ (1000) QA_ITEMS (400) NAV_UNITS (300) H6_UNITS (150) REPS (5) PERMS (10) CONTROL_MODEL (qwen3-4b)
# Steps (each leaves WORK/pilot_b/logs/done_<step>, so a rerun resumes; a failed step is logged and the rest continue):
#   agent   B1 (G, E, T, ET), B2 (N), B7 (PL) and M (GI, GIP, ETM), seed 1, development tasks
#   mechanism  Part 1: exposure effect, conversion (headroom) contrast, masking, substitution, termination
#   per model: extract (entity states) -> analyze (+ probe subspaces) -> qa-run (+ DAS, heads) -> navigate -> stats
#              P1 extraction -> tool-output probe (H5) -> its erasure test (H6)          [secondary]
#              U1 recognition vs selection on the P1 extraction (analysis_uptake.py)             [Part 2b]
#   interface  I1 on Paper A's own results (WORK/results, B1 + B9 + B8), descriptive          [Part 2b]
#   control: the untrained network (CONTROL_MODEL, random weights) through extract + analyze
# Outputs: WORK/pilot_b/analysis/, copied with the logs to results/power_analysis/pilot_paperB/ of this checkout.
set -uo pipefail
WORK=${1:?usage: pilot_paperB.sh WORK [models]}; MODELS=${2:-qwen3-1.7b,qwen3-4b,qwen3-32b-fp8,gemma-e4b}
N_TRAJ=${N_TRAJ:-1000}; QA_ITEMS=${QA_ITEMS:-400}; NAV_UNITS=${NAV_UNITS:-300}; H6_UNITS=${H6_UNITS:-150}
REPS=${REPS:-5}; PERMS=${PERMS:-10}; CONTROL_MODEL=${CONTROL_MODEL:-qwen3-4b}
if [ "${PHASE:-direction}" = representation ]; then   # manuscript 2 pilot: cheaper defaults (a direction, not the confirmatory run)
  MODELS=${2:-qwen3-1.7b,qwen3-4b,qwen3-32b-fp8}; N_TRAJ=${N_TRAJ_REP:-400}; NAV_UNITS=${NAV_UNITS_REP:-150}; REPS=${REPS_REP:-3}; PERMS=${PERMS_REP:-5}
fi
PHASE=${PHASE:-direction}
CODE=$(cd "$(dirname "$0")/.." && pwd)
if [ "$PHASE" = representation ]; then PW="$WORK/pilot_rep"; OUT="$CODE/../results/power_analysis/pilot_representation"   # manuscript 2
else PW="$WORK/pilot_b"; OUT="$CODE/../results/power_analysis/pilot_paperB"; fi                                         # manuscript 1
mkdir -p "$PW"/{analysis,logs,probe,graphrep} "$OUT"
for d in repos graphs hop; do [ -e "$PW/$d" ] || ln -s "$WORK/$d" "$PW/$d"; done
# development tasks, drawn before any run: tasks with a function or class gold (the only ones the canonical metric and the
# injection can use), then a fixed-seed random sample of PILOT_TASKS (default 300; 0 = all). Other data files are linked.
PILOT_TASKS=${PILOT_TASKS:-300}; mkdir -p "$PW/data"
for f in "$WORK"/data/*; do [ "$(basename "$f")" = verified.parquet ] || [ -e "$PW/data/$(basename "$f")" ] || ln -s "$f" "$PW/data/"; done
[ -f "$PW/data/verified.parquet" ] || (cd "$CODE" && python - "$WORK" "$PW" "$PILOT_TASKS" <<'PY'
import gzip, os, pickle, sys, pandas as pd, hop_depth as hd
W, PW, n = sys.argv[1], sys.argv[2], int(sys.argv[3]); df = pd.read_parquet(f"{W}/data/verified.parquet"); keep = []
for _, r in df.iterrows():
    p = f"{W}/graphs/{r.instance_id}.pkl.gz"
    if not os.path.exists(p): continue
    nodes, _, _, spans = pickle.loads(gzip.decompress(open(p, "rb").read()))
    if any(nodes[x][0] != "file" for x in hd.patch_targets(r["patch"], nodes, spans) if x in nodes): keep.append(r.instance_id)
sub = df[df.instance_id.isin(keep)]
if n and len(sub) > n: sub = sub.sample(n=n, random_state=20261104)
sub.to_parquet(f"{PW}/data/verified.parquet"); open(f"{PW}/data/pilot_task_ids.txt", "w").write("\n".join(sorted(sub.instance_id)) + "\n")
print(f"pilot tasks: {len(sub)} of {len(df)} ({len(keep)} with a function or class gold)", file=sys.stderr)
PY
)
LOG="$PW/logs/pilot.log"; G="$PW/graphrep"; A="$PW/analysis"; cd "$CODE"
stamp() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
step() {   # step NAME cmd...: skipped when done; logs exit code and seconds
  local name=$1; shift; [ -f "$PW/logs/done_$name" ] && { stamp "$name already done"; return 0; }
  local t0=$SECONDS; "$@" >> "$PW/logs/$name.log" 2>&1; local rc=$?
  stamp "$name exit=$rc $((SECONDS - t0))s"; [ $rc -eq 0 ] && touch "$PW/logs/done_$name"; return $rc; }
hf_of() { python -c "import models; print(models.hf_id('$1'))"; }

stamp "Paper B pilot: models $MODELS, commit $(git rev-parse --short HEAD), n_traj $N_TRAJ, qa $QA_ITEMS, nav $NAV_UNITS, reps $REPS"
step synthetic_mechanism python test/synth_mechanism.py "$PW/synth_mechanism"
step harness_selftest python loc_agent.py --selftest
# ---- phase 1, direction check (PHASE=direction, the default): is the size gap there, and is it causally exposure headroom?
# Qwen3-1.7B, 4B and 32B (the H2 contrast); arms G and ET (B1), N (B2) and GI, GIP, ETM (M), seeds 1-3; about 7,500 episodes a model
DIR_MODELS=${DIR_MODELS:-qwen3-1.7b,qwen3-4b,qwen3-32b-fp8}
if [ "$PHASE" = direction ]; then
step direction_agent python runner.py all --work "$PW" --split dev --gpus 0 --only B1,B2,M --arms G,ET,N,GI,GIP,ETM --models "$DIR_MODELS" \
     --decodings t07_seed1,t07_seed2,t07_seed3
step mechanism python analysis_mechanism.py --results "$PW/results" --graphs "$PW/graphs" --out "$A/mechanism.json" --reps 5000
python - "$A/mechanism.json" "$OUT/DIRECTION.md" <<'EOF'
# The decision rule, fixed before the data: which way Paper B goes.
import json, sys
R = json.load(open(sys.argv[1])); S = R["size_contrasts"]["qwen"]; P = R["per_model"]
g, c, m1 = S["tool_gain"], S["M1h_conversion_headroom_check"], {m: P[m]["M1_exposure_effect"] for m in P}
lo = lambda e: (e.get("ci95") or [None, None])[0]; hi = lambda e: (e.get("ci95") or [None, None])[1]
gap = lo(g) is not None and lo(g) > 0
expo = all(lo(e) is not None and lo(e) > 0 for e in m1.values())
if not gap:
    verdict = "NO SIZE GAP on the development set (tool-gain contrast CI covers 0): pivot Paper B to how the tools are represented (Part 3)."
elif not expo:
    verdict = "GAP, BUT FORCED EXPOSURE DOES NOT HELP every model: the gap is not explained through exposure; pivot to Part 3 (and Part 2 uptake)."
elif lo(c) is not None and lo(c) > 0:
    verdict = "GAP WITH A CONVERSION DIFFERENCE: small models also convert a shown answer better. Paper B = Part 1 + Part 2 (why large models do not use what they see)."
elif hi(c) is not None and hi(c) < 0:
    verdict = "GAP, LARGE MODELS CONVERT BETTER: exposure headroom more than explains the gap. Paper B = Part 1 (headroom), with Part 2 secondary."
else:
    verdict = "GAP EXPLAINED BY EXPOSURE HEADROOM (conversion equal across sizes within the CI). Paper B = Part 1 as the causal answer, Part 2 for uptake."
L = ["# Direction check (development set)", "", f"**Verdict:** {verdict}", "",
     f"- tool-gain contrast mean(1.7B, 4B) - 32B: {g.get('delta')} {g.get('ci95')}",
     f"- conversion contrast (headroom check): {c.get('delta')} {c.get('ci95')}; conversion per model: {c.get('conversion')}",
     f"- exposure effect GI - GIP: " + ", ".join(f"{m} {e.get('delta')} {e.get('ci95')}" for m, e in m1.items()),
     f"- masking ET - ETM: " + ", ".join(f"{m} {P[m]['M2_masking_ET_minus_ETM'].get('delta')}" for m in P),
     "", "Development data, one pilot: a direction, not a finding. The confirmatory Paper B run is on another instance, after the freeze."]
open(sys.argv[2], "w").write("\n".join(L) + "\n"); print("\n".join(L))
EOF
stamp "direction check done -> $OUT/DIRECTION.md"; exit 0
fi

# ---- PHASE=uptake (manuscript 1, Paper B Part 2, first instance) / PHASE=representation (manuscript 2, its own instance)
REP=$([ "$PHASE" != uptake ] && echo 1); UPT=$([ "$PHASE" != representation ] && echo 1)
[ -n "$REP" ] && step selftest python graphrep.py selftest
[ -n "$UPT" ] && step selftest_uptake python analysis_uptake.py selftest
# I1 (Part 2b): Paper A's test-set results, descriptive (exposure / uptake split of SET - SG vs ET - G, and post-release)
[ -n "$UPT" ] && [ -d "$WORK/results/B9" ] && step interface python analysis_uptake.py interface --results "$WORK/results" --graphs "$WORK/graphs" --out "$A/interface.json"
[ -n "$REP" ] && step synthetic python test/synth_graphrep.py --reps 3 --perms 3
step agent python runner.py all --work "$PW" --split dev --gpus 0 --only B1,B7 --models "$MODELS" --decodings t07_seed1
[ -n "$REP" ] && step qa_build python graphrep.py qa-build --data "$PW/data/verified.parquet" --repos "$PW/repos" --graphs "$PW/graphs" --out "$G/qa_items.jsonl" --items "$QA_ITEMS"

for tag in ${MODELS//,/ }; do
  hf=$(hf_of "$tag"); R1="$PW/results/B1/$tag/t07_seed1"; R7="$PW/results/B7/$tag/t07_seed1"; T="$G/traces_$tag.jsonl"; RS="$G/results_$tag.jsonl"
  [ -f "$R1/traces.jsonl" ] || { stamp "$tag: no B1 trajectories, skipped"; continue; }
  cat "$R1/traces.jsonl" $( [ -f "$R7/traces.jsonl" ] && echo "$R7/traces.jsonl" ) > "$T"
  cat "$R1/results.jsonl" $( [ -f "$R7/results.jsonl" ] && echo "$R7/results.jsonl" ) > "$RS"
  if [ -n "$REP" ]; then
  step "extract_$tag" python graphrep.py extract --model "$hf" --traces "$T" --results "$RS" --graphs "$PW/graphs" --n "$N_TRAJ" --out "$G/E_$tag.npz"
  step "analyze_$tag" python graphrep.py analyze --inputs "$G/E_$tag.npz" --graphs "$PW/graphs" --out "$A/graphrep_$tag.json" \
       --subspaces "$G/S_$tag.npz" --reps "$REPS" --perms "$PERMS"
  step "qa_$tag" python graphrep.py qa-run --model "$hf" --items "$G/qa_items.jsonl" --out "$G/QA_$tag.json" --das --heads --das-depths .44 .64 .78 \
    && step "qa_stats_$tag" python graphrep.py stats --qa "$G/QA_$tag.json" --out "$A/qa_$tag.json"
  [ -f "$G/S_$tag.npz" ] && step "navigate_$tag" python graphrep.py navigate --model "$hf" --traces "$T" --results "$RS" --graphs "$PW/graphs" \
       --subspaces "$G/S_$tag.npz" --units "$NAV_UNITS" --out "$G/NAV_$tag.json" \
    && step "nav_stats_$tag" python graphrep.py stats --nav "$G/NAV_$tag.json" --out "$A/nav_$tag.json"
  fi
  [ -z "$UPT" ] && continue
  # Paper B Part 2 (manuscript 1): tool-output probe (H5) and its erasure test (H6): tool-output probe (H5) and its erasure test (H6) on B1 trajectories
  step "P1_$tag" python tooldag_probe.py extract --traces "$R1/traces.jsonl" --results "$R1/results.jsonl" --model "$hf" --n "$N_TRAJ" --out "$PW/probe/P1_$tag.npz" \
    && step "H5_$tag" python tooldag_probe.py analyze-responses --inputs "$PW/probe/P1_$tag.npz" --labels gold,uptake --graphs "$PW/graphs" --core \
         --reps "$REPS" --perms "$PERMS" --out "$A/probe_resp_$tag.json" \
    && step "H6_$tag" python tooldag_causal.py h6 --model "$hf" --npz "$PW/probe/P1_$tag.npz" --traces "$R1/traces.jsonl" --results "$R1/results.jsonl" \
         --graphs "$PW/graphs" --units "$H6_UNITS" --out "$PW/probe/H6_$tag.json" \
    && step "H6stats_$tag" python tooldag_causal.py h6stats --h6 "$PW/probe/H6_$tag.json" --out "$A/h6_$tag.json"
  # Part 2b: recognition vs selection (U1) on the P1 extraction
  [ -f "$PW/probe/P1_$tag.npz" ] && step "U1_$tag" python analysis_uptake.py recognition --npz "$PW/probe/P1_$tag.npz" --graphs "$PW/graphs" --out "$A/U1_$tag.json"
done

# control: the untrained network, same trajectories as CONTROL_MODEL
if [ -n "$REP" ] && [ -f "$G/traces_$CONTROL_MODEL.jsonl" ]; then
  step "extract_rand_$CONTROL_MODEL" python graphrep.py extract --model "$(hf_of "$CONTROL_MODEL")" --traces "$G/traces_$CONTROL_MODEL.jsonl" \
       --results "$G/results_$CONTROL_MODEL.jsonl" --graphs "$PW/graphs" --n "$N_TRAJ" --random-init --out "$G/Erand_$CONTROL_MODEL.npz" \
    && step "analyze_rand_$CONTROL_MODEL" python graphrep.py analyze --inputs "$G/Erand_$CONTROL_MODEL.npz" --graphs "$PW/graphs" --core \
         --out "$A/graphrep_rand_$CONTROL_MODEL.json" --reps "$REPS" --perms "$PERMS"
fi

python - "$PW" "$OUT" <<'EOF'
import glob, json, os, shutil, sys
PW, OUT = sys.argv[1], sys.argv[2]; A = f"{PW}/analysis"; S = {}
J = lambda p: json.load(open(p)) if os.path.exists(p) else None
def est(e):
    if not isinstance(e, dict): return None
    v, ci = (e.get("est"), e.get("ci")) if e.get("est") is not None else (e.get("delta"), e.get("ci95"))
    return None if v is None else [round(v, 4)] + [round(c, 4) for c in (ci or [])]
mech = J(f"{A}/mechanism.json")
if mech:
    for tag, o in mech["per_model"].items():
        s = S.setdefault(tag, {}); s["mechanism"] = {k: (est(v) if isinstance(v, dict) and "delta" in v else v) for k, v in o.items()
                                                    if k in ("M1_exposure_effect", "M1_conversion", "tool_gain_ET_minus_G", "M2_masking_ET_minus_ETM")}
        s["mechanism"]["decomposition"] = o.get("D_decomposition"); s["mechanism"]["termination"] = o.get("M4_termination")
    S["size_contrasts"] = mech["size_contrasts"]
for p in sorted(glob.glob(f"{A}/graphrep_*.json")):
    tag = os.path.basename(p)[9:-5]; r = next(iter(J(p).values())); s = S.setdefault(tag, {})
    for k in ("G1_true_unseen", "G2_shown_graph", "G3_placebo_shown_given_true", "G3_placebo_true_given_shown", "G5_first_mention_true_unseen"):
        v = r.get(k) or {}; s[k] = {"n_pairs": v.get("n_pairs"), "pos": v.get("pos"), "D_rel": est(v.get("D_rel")), "D_node": est(v.get("D_node")),
                                    "by_arm": v.get("by_arm"), "error": v.get("error"),
                                    "iso_selectivity": (v.get("isomorphic_relabelling_control") or {}).get("selectivity")}
    g4 = r.get("G4_structural_distance") or {}; s["G4_structural_distance"] = {k: est(g4.get(k)) for k in ("DSpr_partial", "DSpr_covariates", "DSpr_probe", "DSpr_covariates_plus_probe")}
    s["extraction_check"] = r.get("check"); s["edge_counts"] = r.get("edge_counts")
for p in sorted(glob.glob(f"{A}/qa_*.json")):
    tag = os.path.basename(p)[3:-5]; q = J(p); s = S.setdefault(tag, {})
    s["qa_clean"] = q.get("clean"); s["qa_zero_check"] = q.get("zero_check_max_abs")
    s["qa_flip_rate"] = {c: est(v) for c, v in (q.get("flip_rate") or {}).items() if c.split("@")[0] in ("full", "probe_dir", "random_r1", "das_r1", "das_r4", "das_r16", "random_r4", "random_r16")}
    s["qa_minus_random"] = {c: est(v) for c, v in (q.get("minus_random") or {}).items()}
    if q.get("heads"): s["qa_heads"] = {"accuracy": q["heads"]["accuracy"], "top_minus_random": {k: est(v) for k, v in q["heads"]["top_minus_random_drop"].items()}}
for p in sorted(glob.glob(f"{A}/nav_*.json")):
    tag = os.path.basename(p)[4:-5]; n = J(p); s = S.setdefault(tag, {})
    s["nav"] = {"n_candidates": n.get("n_candidates"), "counts": n.get("counts"), "zero_check": n.get("zero_check_max_abs"),
                "struct_minus_random": {F: est(v["struct_minus_random"]) for F, v in (n.get("navigate") or {}).items()}, "rewire": est(n.get("rewire"))}
for p in sorted(glob.glob(f"{A}/h6_*.json")):
    tag = os.path.basename(p)[3:-5]; h = J(p); s = S.setdefault(tag, {})
    s["H6"] = {"n_units": h.get("n_units"), "zero_check": h.get("zero_check_max_abs"), "erase_minus_random": {F: est(v) for F, v in (h.get("erase_minus_random") or {}).items()},
               "content_gold_minus_nongold": est(h.get("content_gold_minus_nongold"))}
for p in sorted(glob.glob(f"{A}/probe_resp_*.json")):
    tag = os.path.basename(p)[11:-5]; r = next(iter(J(p).values())); s = S.setdefault(tag, {})
    s["H5"] = {lab: est((r.get(lab) or {}).get("R")) for lab in ("gold", "uptake")}
for p in sorted(glob.glob(f"{A}/U1_*.json")):
    tag = os.path.basename(p)[3:-5]; u = J(p); s = S.setdefault(tag, {})
    s["U1"] = {k: {kk: (u.get(k) or {}).get(kk) for kk in ("n_exposed_episodes", "r_success", "r_failure", "gap", "gap_ci", "r_failure_ci")}
               for k in ("state", "surface")} | {"reading": u.get("reading"), "error": u.get("error")}
if os.path.exists(f"{A}/interface.json"): S["I1_interface"] = J(f"{A}/interface.json")
json.dump(S, open(f"{OUT}/summary.json", "w"), indent=1, default=float)
L = ["# Paper B development pilot", "", "Estimates as [est, CI low, CI high]. Full outputs: summary.json and the per-model JSON files.", ""]
for tag, s in S.items():
    L += [f"## {tag}", "```", json.dumps(s, indent=1, default=float)[:6000], "```", ""]
open(f"{OUT}/summary.md", "w").write("\n".join(L)); print("\n".join(L)[:4000])
for p in glob.glob(f"{A}/*.json") + glob.glob(f"{PW}/logs/*.log"): shutil.copy(p, OUT)
EOF
stamp "pilot done -> $OUT"

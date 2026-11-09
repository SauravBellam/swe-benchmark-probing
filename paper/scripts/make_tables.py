"""Generate every table of the manuscript (paper/tables/*.tex) and the inline-number macros (paper/numbers.tex) from the
result files in results/. Nothing in the paper's tables is typed by hand.
  python paper/scripts/make_tables.py            (run from the repository root)
Sources: results/paperA/part1_B1-B7/behaviour/behaviour_analysis.json (frozen analysis, job REPORT),
         results/paperA/part2_mi350/mechanism_part2.json and patching/*_summary.json (Part 2),
         results/paperA/revision/revision.json, a100/ablate2_summary.json, a100/capsens.json, a100/repair/repair_summary.json,
         endings/episode_endings.json (revision analyses), code/models.py (parameter counts)."""
import json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "code"))
import models as MD

OUT = os.path.join(ROOT, "paper", "tables"); os.makedirs(OUT, exist_ok=True)
J = lambda *p: json.load(open(os.path.join(ROOT, *p)))
B = J("results", "paperA", "part1_B1-B7", "behaviour", "behaviour_analysis.json")
M2 = J("results", "paperA", "part2_mi350", "mechanism_part2.json")
PF = J("results", "paperA", "part2_mi350", "patching", "full_summary.json")
PP = J("results", "paperA", "part2_mi350", "patching", "pilot_summary.json")
RV = J("results", "paperA", "revision", "revision.json")
AB = J("results", "paperA", "revision", "a100", "ablate2_summary.json")
CS = J("results", "paperA", "revision", "a100", "capsens.json")
RP = J("results", "paperA", "revision", "a100", "repair", "repair_summary.json")
EN = J("results", "paperA", "revision", "endings", "episode_endings.json")

STUDY = ["qwen3-0.6b", "qwen3-1.7b", "qwen3-4b", "qwen3-8b", "qwen3-14b", "qwen3-32b-fp8", "gemma-e2b", "gemma-e4b", "gemma-12b"]
NAME = {"qwen3-0.6b": "Qwen3-0.6B", "qwen3-1.7b": "Qwen3-1.7B", "qwen3-4b": "Qwen3-4B", "qwen3-8b": "Qwen3-8B", "qwen3-14b": "Qwen3-14B",
        "qwen3-32b-fp8": "Qwen3-32B (FP8)", "gemma-e2b": "Gemma 4 E2B", "gemma-e4b": "Gemma 4 E4B", "gemma-12b": "Gemma 4 12B"}
KEY = {"qwen3-0.6b": "QzeroSix", "qwen3-1.7b": "QoneSeven", "qwen3-4b": "Qfour", "qwen3-8b": "Qeight", "qwen3-14b": "Qfourteen",
       "qwen3-32b-fp8": "QthirtyTwo", "gemma-e2b": "GEtwo", "gemma-e4b": "GEfour", "gemma-12b": "Gtwelve"}   # LaTeX macro names: letters only
SIZE = {"qwen3-0.6b": "0.6B", "qwen3-1.7b": "1.7B", "qwen3-4b": "4B", "qwen3-8b": "8B", "qwen3-14b": "14B", "qwen3-32b-fp8": "32B",
        "gemma-e2b": "E2B", "gemma-e4b": "E4B", "gemma-12b": "12B"}
HF = {"Qwen/Qwen3-1.7B": "qwen3-1.7b", "Qwen/Qwen3-4B": "qwen3-4b", "Qwen/Qwen3-32B": "qwen3-32b-fp8",
      "google/gemma-4-E2B-it": "gemma-e2b", "google/gemma-4-E4B-it": "gemma-e4b"}


def f(x, nd=3, sign=True):
    if x is None: return "--"
    s = f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"
    return s.replace("-", "$-$") if sign else s


def ci(c, nd=3):
    return f"[{f(c[0], nd)}, {f(c[1], nd)}]"


def pct(x, nd=1):
    return f"{100 * x:.{nd}f}"


def esc(s):
    return s.replace("%", "\\%").replace("_", "\\_")


def write(name, rows, header, align, caption=None, label=None, note=None, small=True, star=False, pos="t", size=None):
    """rows: list of lists of strings. Writes a complete table environment (caption/label when given) or a bare tabular."""
    body = "\n".join(" & ".join(r) + " \\\\" for r in rows)
    tab = f"\\setlength{{\\tabcolsep}}{{4pt}}\n\\begin{{tabular}}{{{align}}}\n\\toprule\n{' & '.join(header)} \\\\\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}"
    if caption is None:
        open(os.path.join(OUT, name + ".tex"), "w").write(tab + "\n"); return
    env = "table*" if star else "table"
    sz = ("\\" + size) if size else ("\\small" if small else "\\footnotesize")
    txt = f"\\begin{{{env}}}[{pos}]\n\\centering\n{sz}\n{tab}\n\\caption{{{caption}}}\n\\label{{{label}}}\n\\end{{{env}}}\n"
    if note: txt = txt.replace("\\caption{", "\\caption{").replace("}\n\\label", f" {note}}}\n\\label", 1) if False else txt
    open(os.path.join(OUT, name + ".tex"), "w").write(txt)


def by(lst, **kw):
    return [r for r in lst if all(r.get(k) == v for k, v in kw.items())]


def one(lst, **kw):
    r = by(lst, **kw); assert len(r) == 1, (kw, len(r)); return r[0]


def supp(r):
    return "\\checkmark" if r.get("supported") else "--"


macros = {}


def mac(name, val):
    macros[name] = val


# ---------------------------------------------------------------- descriptive accuracy per (model, arm)
D = B["descriptive"]["by_size_arm"]
acc = {}
for r in D:
    tag = next(t for t in STUDY if MD.family(t) == r["family"] and SIZE[t] == r["size"])
    acc[(tag, r["arm"])] = r
N = B["arm_N"]

# ---------------------------------------------------------------- Table 1: H1 main (canonical Acc@10)
rows = []
for t in STUDY:
    e, tt, et = (one(B["H1_canonical"], model=t, arm=a) for a in ("E", "T", "ET"))
    flag = N[t]["memorisation_flag"]
    flag_s = "yes" if flag else ("n/a" if flag is None else "no")
    rows.append([NAME[t], f"{MD.params(t) / 1e9:.1f}", f(acc[(t, 'G')]['canonical'], sign=False), f(acc[(t, 'ET')]['canonical'], sign=False),
                 f(e["delta"]) + ("" if e["supported"] else "$^{\\circ}$"), f(tt["delta"]) + ("" if tt["supported"] else "$^{\\circ}$"),
                 f(et["delta"]) + ("" if et["supported"] else "$^{\\circ}$"), ci(et["ci95"]), f(N[t]["N"], sign=False), flag_s])
write("tab_h1_main", rows,
      ["Model", "Params (B)", "G", "ET", "E$-$G", "T$-$G", "ET$-$G", "95\\% CI (ET$-$G)", "N", "Flag"], "llrrrrrlrl",
      caption="\\textbf{H1 and the memorisation flag.} Canonical function Acc@10 of the grep-only arm (G) and the full tool arm (ET), the per-model tool gains for the three tool arms (per-task paired differences, mean over five seeds, 500 held-out tasks), the 95\\% percentile-bootstrap CI of ET$-$G, the no-tool arm N (issue only, seeds 1--2) and the pre-registered memorisation flag (N $> 0.5\\,$G with G $\\geq 0.05$; n/a below the floor). $^{\\circ}$: not supported after Holm correction over the 27 H1 tests (all other gains have Holm-adjusted $p<0.05$ and CI $>0$).",
      label="tab:h1", star=True, size="footnotesize")

# ---------------------------------------------------------------- H1 all arms (appendix), canonical + the pre-registered variants
rows = []
for t in STUDY:
    for a in ("E", "T", "ET"):
        r = one(B["H1_canonical"], model=t, arm=a)
        rows.append([NAME[t] if a == "E" else "", a, f(r["delta"]), ci(r["ci95"]), f"{r['p_signflip']:.4f}", f"{r['p_holm']:.3f}", supp(r)])
write("tab_h1_all", rows, ["Model", "Arm", "$\\Delta$", "95\\% CI", "$p$ (sign-flip)", "Holm $p$", "Supported"], "llrlrrc",
      caption="\\textbf{H1, every pre-registered test} (canonical function Acc@10, tool arm minus G, 500 main tasks, seeds 1--5). Holm correction over the 27 tests; supported means Holm-adjusted $p<0.05$ and CI lower bound $>0$.",
      label="tab:h1all", small=False, star=True)

rows = []
for t in STUDY:
    cells = [NAME[t]]
    for key in ("H1_canonical", "H1_strict", "H1_exact", "H1_canonical_excl_hop0", "H1_canonical_valid_only"):
        r = one(B[key], model=t, arm="ET")
        cells.append(f(r["delta"]) + ("" if r["supported"] else "$^{\\circ}$") + (f" ($n$={r['n_tasks']})" if key.endswith(("hop0", "only")) else ""))
    r5 = one(RV["A_file_level"]["H1"], model=t, arm="ET")
    cells.append(f(r5["delta"]) + ("" if (r5["p_holm"] < 0.05 and r5["ci95"][0] > 0) else "$^{\\circ}$"))
    rows.append(cells)
write("tab_robust", rows, ["Model", "Canonical", "Strict", "Exact id", "Excl.\\ hop-0", "Valid-only", "File Acc@5"], "lrrrrrr",
      caption="\\textbf{The ET$-$G gain under the pre-registered sensitivity variants and the file-level metric.} Canonical (primary), strict (no repair), exact-id (no nesting match), hop-0 tasks excluded, episodes with a valid entry only ($n$ = tasks retained), and file Acc@5 (a pre-specified secondary metric that id formatting cannot inflate). $^{\\circ}$: not Holm-supported within its family of 27 tests.",
      label="tab:robust", star=True)

# ---------------------------------------------------------------- H4 placebo
rows = []
for r in B["H4_information_vs_placebo"]:
    t = r["model"]; pl = acc[(t, "ET")]["canonical"] - r["delta"]   # PL accuracy = ET - (ET - PL); descriptive only
    sh = r["information_share_of_gain"]
    rows.append([NAME[t], f(r["delta"]) + ("" if r["supported"] else "$^{\\circ}$"), ci(r["ci95"]), f"{r['p_holm']:.3f}",
                 f(r["placebo_minus_G"]["delta"]), ci(r["placebo_minus_G"]["ci95"]),
                 (f"{sh['est']:.2f} [{sh['ci95'][0]:.2f}, {sh['ci95'][1]:.2f}]" if abs(sh["ci95"][1] - sh["ci95"][0]) < 3 else "uninformative")])
write("tab_h4", rows, ["Model", "ET$-$PL", "95\\% CI", "Holm $p$", "PL$-$G", "95\\% CI", "Information share"], "lrlrrll",
      caption="\\textbf{H4, the placebo decomposition.} ET$-$PL is the effect of the information the structural tools return (same tools, schemas, output format and action budget; random entities in place of answers); PL$-$G is the effect of tool presence alone; the information share is (ET$-$PL)/(ET$-$G) with a bootstrap CI (uninformative where ET$-$G is near 0). Holm correction over the nine models. $^{\\circ}$: not supported.",
      label="tab:h4", star=True)

# ---------------------------------------------------------------- checks (appendix): thinking, FP8, H3 wording, H2 contrasts
rows = []
for t in ("qwen3-4b", "qwen3-14b"):
    th = B["thinking"][t]
    rows.append([NAME[t], f(th["gain_thinking_off"]), f(th["gain_thinking_on"]["delta"]), ci(th["gain_thinking_on"]["ci95"]),
                 f(th["difference_on_minus_off"]["delta"]), ci(th["difference_on_minus_off"]["ci95"])])
write("tab_thinking", rows, ["Model", "Gain, thinking off", "Gain, thinking on", "95\\% CI", "On $-$ off", "95\\% CI"], "lrrlrl",
      caption="\\textbf{Thinking mode} (block B5; Qwen3-4B and 14B; arms G and ET; seeds 1--5; \\texttt{max\\_tokens} 8,192). The ET$-$G gain with thinking on, beside the thinking-off gain of B1.", label="tab:thinking", star=True)
rows = [[a, f(B["fp8_control_14b"][a]["delta"]), ci(B["fp8_control_14b"][a]["ci95"]), f"{B['fp8_control_14b'][a]['p_signflip']:.2f}"] for a in ("G", "E", "T", "ET")]
write("tab_fp8", rows, ["Arm", "FP8 $-$ BF16", "95\\% CI", "$p$"], "lrlr",
      caption="\\textbf{Precision control} (block B3): Qwen3-14B-FP8 minus Qwen3-14B (BF16), canonical Acc@10, seeds 1--2, per arm.", label="tab:fp8")
H3 = B["H3"]
rows = [["main (1,250 tasks)", f(H3["delta"]), ci(H3["ci95"]), f(H3["lower95_one_sided"]), "no" if not H3["non_inferior"] else "yes"]]
for p in ("main", "p1", "p2"):
    w = H3["wording"][p]
    rows.append([f"prompt {p} (500 tasks)", f(w["delta"]), ci(w["ci95"]), f(w["lower95_one_sided"]), "yes" if w["direction_holds"] else "no"])
write("tab_h3", rows, ["Estimate", "4B-ET $-$ 32B-G", "95\\% CI", "One-sided LB", "Criterion holds"], "lrlrl",
      caption="\\textbf{H3 (non-inferiority, margin $-0.05$) and the wording check.} Per-task differences, seeds 1--5. The first row pools the 500 main and 750 extension tasks; the wording rows use the 500 main tasks under the main prompt and the two pre-registered paraphrases.", label="tab:h3", star=True)

# ---------------------------------------------------------------- descriptive by size and arm (appendix)
rows = []
for t in STUDY:
    for a in ("G", "E", "T", "ET"):
        r = acc[(t, a)]
        rows.append([NAME[t] if a == "G" else "", a, f(r["canonical"], sign=False), f(r["file5"], sign=False), f(r["recall10"], sign=False),
                     f(r["gold_revealed"], 2, sign=False), f"{r['tokens'] / 1000:.1f}", f"{r['steps']:.1f}", f"{r['seconds']:.0f}"])
write("tab_desc", rows, ["Model", "Arm", "Canon.\\ Acc@10", "File Acc@5", "Recall@10", "Gold shown", "Tokens (k)", "Steps", "Seconds"], "llrrrrrrr",
      caption="\\textbf{Descriptive results per model and arm} (B1, 500 main tasks, seeds 1--5): canonical function Acc@10, file Acc@5, function recall@10, the share of episodes in which some tool output showed every gold definition, and the mean prompt+completion tokens, steps and wall-clock seconds per episode (one RTX PRO 6000, 16--32 concurrent episodes).",
      label="tab:desc", small=False, star=True, size="scriptsize")

# ---------------------------------------------------------------- endings (appendix) from the relabelled table
rows = []
for t in STUDY:
    rs = [r for r in EN if r["block"] == "B1" and r["model"] == t]
    n = sum(r["n"] for r in rs); sub = sum(r["submitted"] for r in rs); cap = sum(r["step_cap"] for r in rs); ov = sum(r["overflow"] for r in rs); o4 = sum(r["other_400"] for r in rs)
    rows.append([NAME[t], f"{n:,}", pct(sub / n), pct(cap / n), pct(ov / n), str(o4)])
write("tab_endings", rows, ["Model", "Episodes", "Submitted (\\%)", "Step cap (\\%)", "Context overflow (\\%)", "Other HTTP 400"], "lrrrrr",
      caption="\\textbf{How B1 episodes end} (relabelled from the raw logs; one ending per episode). An episode that overflows the 32,768-token context on its last allowed step counts as an overflow. Every non-submitting episode scores 0 on every metric.",
      label="tab:endings", star=True)

# ---------------------------------------------------------------- file-level H1 (27) and H4 (appendix)
rows = []
for t in STUDY:
    for a in ("E", "T", "ET"):
        r = one(RV["A_file_level"]["H1"], model=t, arm=a)
        rows.append([NAME[t] if a == "E" else "", a, f(r["delta"]), ci(r["ci95"]), f"{r['p_holm']:.3f}", "\\checkmark" if (r["p_holm"] < 0.05 and r["ci95"][0] > 0) else "--"])
write("tab_file5_all", rows, ["Model", "Arm", "$\\Delta$ file Acc@5", "95\\% CI", "Holm $p$", "Supported"], "llrlrc",
      caption="\\textbf{H1 on file Acc@5} (pre-specified secondary metric; outside the registered Holm family, Holm over its own 27 tests).", label="tab:file5all", small=False, star=True)
rows = []
for r in RV["A_file_level"]["H4_ET_minus_PL"]:
    rows.append([NAME[r["model"]], f(r["delta"]), ci(r["ci95"]), f"{r['p_holm']:.4f}"])
write("tab_file5_h4", rows, ["Model", "ET$-$PL (file Acc@5)", "95\\% CI", "Holm $p$"], "lrlr",
      caption="\\textbf{H4 on file Acc@5}: ET minus the placebo arm, per model (Holm over nine models).", label="tab:file5h4", star=True)

# ---------------------------------------------------------------- ET - E (appendix)
rows = []
for t in STUDY:
    c = one(RV["B_ET_minus_E"]["canonical"], model=t); f5 = one(RV["B_ET_minus_E"]["file5"], model=t)
    rows.append([NAME[t], f(acc[(t, 'E')]['canonical'], sign=False), f(acc[(t, 'ET')]['canonical'], sign=False), f(c["delta"]), ci(c["ci95"]), f"{c['p_holm']:.3f}", f(f5["delta"]), ci(f5["ci95"]), f"{f5['p_holm']:.3f}"])
write("tab_ete", rows, ["Model", "E", "ET", "ET$-$E", "95\\% CI", "Holm $p$", "ET$-$E (file)", "95\\% CI", "Holm $p$"], "lrrrlrrlr",
      caption="\\textbf{What the graph tools add on top of the embedding index} (not pre-registered): ET minus E on canonical Acc@10 and on file Acc@5, Holm over the nine models within each metric.",
      label="tab:ete", star=True, size="scriptsize")

# ---------------------------------------------------------------- cross-vendor (appendix)
rows = []
for r in RV["C_cross_vendor"]["strict"]:
    r5 = one(RV["C_cross_vendor"]["file5"], model=r["model"])
    rows.append([NAME[r["model"]], f(r["delta"]), ci(r["ci90"]), "yes" if r["equivalent"] else "no", f(r5["delta"]), ci(r5["ci90"]), "yes" if r5["equivalent"] else "no"])
write("tab_xvendor", rows, ["Model", "$\\Delta$ strict", "90\\% CI", "$\\pm0.03$", "$\\Delta$ file Acc@5", "90\\% CI", "$\\pm0.03$"], "lrlcrlc",
      caption="\\textbf{Cross-vendor reproduction of arm ET} (exploratory; not the registered A100 check): block M on an AMD MI350X (ROCm build of vLLM 0.32.0) minus B1 on an NVIDIA RTX PRO 6000 (CUDA), seeds 1--3, per-task paired, 90\\% CI against the registered equivalence margin of $\\pm0.03$.",
      label="tab:xvendor", star=True)

# ---------------------------------------------------------------- Part 2 block M (main)
rows = []
for t in ["qwen3-1.7b", "qwen3-4b", "qwen3-32b-fp8", "gemma-e2b", "gemma-e4b"]:
    r = M2["per_model"][t]; d = r["D_decomposition"]
    sh = r["M2_share_of_tool_gain"]
    rows.append([NAME[t], f(d["exposure_G"], 2, sign=False), f(d["exposure_ET"], 2, sign=False),
                 f(r["M1_exposure_effect"]["delta"]) + " " + ci(r["M1_exposure_effect"]["ci95"]), f"{r['M1_conversion']:.2f}",
                 f(r["M2_masking_ET_minus_ETM"]["delta"]) + " " + ci(r["M2_masking_ET_minus_ETM"]["ci95"]),
                 (f"{sh['est']:.2f}" if abs(sh["ci95"][1] - sh["ci95"][0]) < 3 else "--")])
write("tab_mech", rows, ["Model", "Exposure G", "Exposure ET", "GI$-$GIP [95\\% CI]", "Conversion", "ET$-$ETM [95\\% CI]", "Share"], "lrrlrlr",
      caption="\\textbf{Part 2, block M (explanatory, not pre-registered; one AMD MI350X; 500 main tasks, seeds 1--3).} Exposure: share of G and ET episodes in which the tools showed every gold definition (B1 and block M). GI$-$GIP: the causal effect of one scripted grep line that shows the gold definitions (GI) against the same line with distractors (GIP), canonical Acc@10, Holm over the five models (all supported). Conversion: GI$-$GIP per unit of unexposed share (slope through the origin). ET$-$ETM: the part of the tool gain that passes through showing the gold (ETM masks gold lines in the structural tools' output), and its share of ET$-$G.",
      label="tab:mech", star=True, size="scriptsize")
rows = []
for t in ["qwen3-1.7b", "qwen3-4b", "qwen3-32b-fp8", "gemma-e2b", "gemma-e4b"]:
    r = M2["per_model"][t]["M1_by_own_exposure"]
    rows.append([NAME[t]] + sum([[f(r[s]["delta"]) + " " + ci(r[s]["ci95"]), str(r[s]["n_tasks_in_stratum"])] for s in ("never", "sometimes", "always")], []))
write("tab_mech_strata", rows, ["Model", "Never found [CI]", "$n$", "Sometimes [CI]", "$n$", "Always found [CI]", "$n$"], "llrlrlr",
      caption="\\textbf{GI$-$GIP by the model's own exposure rate in arm G} (B1, five seeds): tasks where G never, sometimes or always showed the gold.", label="tab:strata", star=True)

# ---------------------------------------------------------------- patching + ablation (appendix)
rows = []
for hf, r in PF.items():
    tag = HF[hf]
    rows.append([NAME[tag], str(r["n_tasks"]), pct(r["share_gap_gt_min"], 0), f"{r['spearman_atp_vs_real']:.2f}", pct(r["share_clean_prefers_gold"], 0), "pass" if r["pass"] else "fail"])
write("tab_patch", rows, ["Model", "Eligible tasks", "Gap $>1$ logit (\\%)", "Spearman (AtP vs real)", "Clean prefers gold (\\%)", "Gate"], "lrrrrc",
      caption="\\textbf{Activation patching, full run on the test set} (one task per eligible task, GI first turn, BF16 checkpoints). The pre-specified gate requires a $>1$-logit clean$-$corrupted gap on $\\geq60\\%$ of tasks and Spearman $\\rho\\geq0.5$ between attribution-patching estimates and real patches.",
      label="tab:patch", star=True)
rows = []
for hf, r in AB.items():
    tag = HF[hf]; hr = r["hit_rate"]; cr = r["call_rate"]
    rand_hit = sum(hr[f"rand{j}"] for j in range(3)) / 3
    rows.append([NAME[tag], pct(cr["none"], 0), pct(cr["top"], 0), pct(hr["none"], 0), pct(hr["top"], 0), pct(rand_hit, 0),
                 (f(r["extra_hit_drop_given_call"], 2) + " " + ci(r["ci95_hit_given_call"], 2)) if r["extra_hit_drop_given_call"] is not None else "not separable",
                 f(r["extra_metric_drop_top_vs_random"], 2) + " " + ci(r["ci95_metric"], 2)])
write("tab_ablate", rows, ["Model", "Calls, none", "Calls, top", "Hit, none", "Hit, top", "Hit, random", "Extra hit drop $\\mid$ call", "Extra logit drop"], "lrrrrrll",
      caption="\\textbf{Head ablation, fixed} (revision; one A100; 100 test tasks per model). The 10 heads with the largest real-patching restore outside the first quarter of layers are mean-ablated and compared with three draws of 10 random heads from the same layers. Call rate: share of greedy first actions that are well-formed tool calls. Gold hit: the first action names the gold file or definition. The last two columns give the drop beyond random heads (conditional on a well-formed call for the hit rate) with 95\\% CIs.",
      label="tab:ablate", star=True, size="scriptsize")

# ---------------------------------------------------------------- capsens + repair (appendix)
c30, c60 = CS["cap30_B1"], CS["cap60_F1"]
rows = [["No-submit, G", pct(c30["no_submit"]["G"]), pct(c60["no_submit"]["G"])], ["No-submit, ET", pct(c30["no_submit"]["ET"]), pct(c60["no_submit"]["ET"])],
        ["ET$-$G, strict Acc@10", f(c30["ET_minus_G_strict"]["delta"]) + " " + ci(c30["ET_minus_G_strict"]["ci95"]), f(c60["ET_minus_G_strict"]["delta"]) + " " + ci(c60["ET_minus_G_strict"]["ci95"])],
        ["ET$-$G, file Acc@5", f(c30["ET_minus_G_file5"]["delta"]) + " " + ci(c30["ET_minus_G_file5"]["ci95"]), f(c60["ET_minus_G_file5"]["delta"]) + " " + ci(c60["ET_minus_G_file5"]["ci95"])]]
write("tab_capsens", rows, ["Gemma 4 12B, seeds 1--2", "30 steps (B1, RTX PRO 6000)", "60 steps (F1, A100)"], "lll",
      caption="\\textbf{Step-cap sensitivity for Gemma 4 12B} (block F1, exploratory). Each column is computed within one platform. At 60 steps, 1,024 of 2,000 episodes submit, 279 hit the cap and 697 end at the context limit.",
      label="tab:capsens", star=True)
rr = RP["resolved_rate"]
rows = [["none (issue only)", "0", f"{int(round(rr['none'] * 100))}"], ["G files", "42", f"{int(round(rr['G'] * 100))}"], ["ET files", "63", f"{int(round(rr['ET'] * 100))}"], ["gold files", "64", f"{int(round(rr['oracle'] * 100))}"]]
write("tab_repair", rows, ["Files shown to the repairer", "Applicable patches / 100", "Resolved / 100"], "lrr",
      caption="\\textbf{Repair check} (exploratory; Qwen3-32B-FP8 writes one-shot SEARCH/REPLACE edits for 100 test tasks given the first three files that Qwen3-4B submitted in arm G or ET, seed 1; scored with the SWE-bench harness 4.1.0). With the gold files the repairer resolves 2 of 100, so the check is at floor and cannot show whether localisation helps repair.",
      label="tab:repair", star=True)

# ---------------------------------------------------------------- S2 / S3 (from the frozen secondary analysis, REPORTING_CAVEATS 13)
S2 = {"qwen3-4b": ("+0.114", "[+0.083, +0.146]", "0.177", "0.187"), "gemma-e4b": ("+0.051", "[+0.031, +0.073]", "0.027", "--"), "qwen3-32b-fp8": ("+0.007", "[$-$0.014, +0.027]", "0.207", "0.328")}
S3 = {"qwen3-4b": ("+0.128", "[+0.102, +0.156]", "+0.101"), "qwen3-32b-fp8": ("+0.102", "[+0.078, +0.126]", "+0.026")}
rows = [[NAME[t], S2[t][0].replace("+", "$+$").replace("-", "$-$") if False else S2[t][0], S2[t][1], S2[t][2], S2[t][3]] for t in ("qwen3-4b", "gemma-e4b", "qwen3-32b-fp8")]
write("tab_s2", rows, ["Model", "ET$-$G (post-release)", "95\\% CI", "N (post-release)", "G (post-release)"], "lrlrr",
      caption="\\textbf{S2, tasks created after every model's release} (block B8; 300 tasks from 155 repositories, PRs merged June--October 2026; seeds 1--5; N seeds 1--2). Gemma 4 E4B's arm N was 0.027 on these tasks; its G accuracy is not separately reported in the frozen secondary output.",
      label="tab:s2", star=True)
rows = [[NAME[t], S3[t][0], S3[t][1], S3[t][2]] for t in ("qwen3-4b", "qwen3-32b-fp8")]
write("tab_s3", rows, ["Model", "SET$-$SG (shell)", "95\\% CI", "ET$-$G (main harness)"], "lrlr",
      caption="\\textbf{S3, the same tools through a shell harness} (block B9; one \\texttt{bash} tool over a read-only snapshot; SET adds \\texttt{semsearch}, \\texttt{find\\_entity} and \\texttt{graph\\_neighbors} as commands; 500 main tasks, seeds 1--5).",
      label="tab:s3", star=True)

# ---------------------------------------------------------------- inline macros
H2 = B["H2"]["PRIMARY_directional"]; H2g = B["H2_gemma_replication"]["PRIMARY_directional"]
mac("HtwoQwen", f(H2["delta"])); mac("HtwoQwenCI", ci(H2["ci95"])); mac("HtwoQwenLB", f(H2["lower95_one_sided"]))
mac("HtwoGemma", f(H2g["delta"])); mac("HtwoGemmaCI", ci(H2g["ci95"])); mac("HtwoGemmaLB", f(H2g["lower95_one_sided"]))
mac("HtwoGEEp", "8\\times10^{-17}"); mac("HtwoGEElogp", f"{B['H2']['gee_log_total_params']['C(arm)[T.G]:logp']['coef']:.2f}")
mac("HthreeDelta", f(H3["delta"])); mac("HthreeCI", ci(H3["ci95"])); mac("HthreeLB", f(H3["lower95_one_sided"]))
mac("HoneSupported", str(sum(1 for r in B["H1_canonical"] if r["supported"])))
mac("HfourSupported", str(sum(1 for r in B["H4_information_vs_placebo"] if r["supported"])))
for t in STUDY:
    k = KEY[t]
    et = one(B["H1_canonical"], model=t, arm="ET"); mac(f"gainET{k}", f(et["delta"])); mac(f"gainETci{k}", ci(et["ci95"]))
    mac(f"accG{k}", f(acc[(t, 'G')]['canonical'], sign=False)); mac(f"accET{k}", f(acc[(t, 'ET')]['canonical'], sign=False))
    h4 = one(B["H4_information_vs_placebo"], model=t); mac(f"infoEff{k}", f(h4["delta"])); mac(f"plG{k}", f(h4["placebo_minus_G"]["delta"])); mac(f"plGci{k}", ci(h4["placebo_minus_G"]["ci95"]))
    r5 = one(RV["A_file_level"]["H1"], model=t, arm="ET"); mac(f"fileGain{k}", f(r5["delta"])); mac(f"fileGainci{k}", ci(r5["ci95"]))
    vo = one(B["H1_canonical_valid_only"], model=t, arm="ET"); mac(f"validGain{k}", f(vo["delta"]))
    ete = one(RV["B_ET_minus_E"]["canonical"], model=t); mac(f"ete{k}", f(ete["delta"])); mac(f"eteci{k}", ci(ete["ci95"]))
mac("fileHtwoQwen", f(RV["A_file_level"]["H2"]["qwen"]["delta"])); mac("fileHtwoQwenCI", ci(RV["A_file_level"]["H2"]["qwen"]["ci95"]))
mac("fileHtwoGemma", f(RV["A_file_level"]["H2"]["gemma"]["delta"])); mac("fileHtwoGemmaCI", ci(RV["A_file_level"]["H2"]["gemma"]["ci95"]))
mac("thinkFourOn", f(B["thinking"]["qwen3-4b"]["gain_thinking_on"]["delta"])); mac("thinkFourDiffCI", ci(B["thinking"]["qwen3-4b"]["difference_on_minus_off"]["ci95"]))
mac("thinkFourteenOn", f(B["thinking"]["qwen3-14b"]["gain_thinking_on"]["delta"])); mac("thinkFourteenDiffCI", ci(B["thinking"]["qwen3-14b"]["difference_on_minus_off"]["ci95"]))
for t in ["qwen3-1.7b", "qwen3-4b", "qwen3-32b-fp8", "gemma-e2b", "gemma-e4b"]:
    k = KEY[t]; r = M2["per_model"][t]
    mac(f"giEff{k}", f(r["M1_exposure_effect"]["delta"])); mac(f"conv{k}", f"{r['M1_conversion']:.2f}"); mac(f"expoG{k}", f"{r['D_decomposition']['exposure_G']:.2f}")
    mac(f"expoET{k}", f"{r['D_decomposition']['exposure_ET']:.2f}"); mac(f"mask{k}", f(r["M2_masking_ET_minus_ETM"]["delta"]))
sc = M2["size_contrasts"]["qwen"]
mac("convContrast", f(sc["M1h_conversion_headroom_check"]["delta"])); mac("convContrastCI", ci(sc["M1h_conversion_headroom_check"]["ci95"]))
mac("giContrast", f(sc["M1_exposure_effect"]["delta"])); mac("giContrastCI", ci(sc["M1_exposure_effect"]["ci95"]))
mac("expoChangeContrast", f(sc["exposure_change"]["delta"])); mac("expoChangeContrastCI", ci(sc["exposure_change"]["ci95"]))
mac("cleanPrefOne", pct(PF["Qwen/Qwen3-1.7B"]["share_clean_prefers_gold"], 0)); mac("cleanPrefFour", pct(PF["Qwen/Qwen3-4B"]["share_clean_prefers_gold"], 0)); mac("cleanPrefThirtyTwo", pct(PF["Qwen/Qwen3-32B"]["share_clean_prefers_gold"], 1))
a32 = AB["Qwen/Qwen3-32B"]; mac("ablHitThirtyTwo", f(a32["extra_hit_drop_given_call"], 2)); mac("ablHitThirtyTwoCI", ci(a32["ci95_hit_given_call"], 2))
mac("capNoSubmitGthirty", pct(c30["no_submit"]["G"], 0)); mac("capNoSubmitGsixty", pct(c60["no_submit"]["G"], 0))
mac("capGainSixty", f(c60["ET_minus_G_strict"]["delta"])); mac("capGainSixtyCI", ci(c60["ET_minus_G_strict"]["ci95"]))
tot = {t: sum(r["n"] for r in EN if r["block"] == "B1" and r["model"] == t) for t in STUDY}
ov = {t: sum(r["overflow"] for r in EN if r["block"] == "B1" and r["model"] == t) for t in STUDY}
cap = {t: sum(r["step_cap"] for r in EN if r["block"] == "B1" and r["model"] == t) for t in STUDY}
mac("gTwelveOverflowPct", pct(ov["gemma-12b"] / tot["gemma-12b"])); mac("gTwelveCapPct", pct(cap["gemma-12b"] / tot["gemma-12b"]))
mac("bOneOverflows", f"{sum(ov.values()):,}")
mac("nEpisodesPartOne", f"{B['n_episodes']:,}")
mac("nEpisodesAll", f"{B['n_episodes'] + 13500 + 1800 + 10000 + 30000 + 2000:,}")   # + B8, B8N, B9, block M, F1
open(os.path.join(ROOT, "paper", "numbers.tex"), "w").write("% generated by paper/scripts/make_tables.py; do not edit\n" +
                                                            "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()) + "\n")
print(len(macros), "macros;", len(os.listdir(OUT)), "table files")

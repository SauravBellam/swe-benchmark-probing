"""Generate every table of the manuscript (paper/tables/*.tex) and the inline-number macros (paper/numbers.tex) from the
result files in results/. Nothing in the paper's tables is typed by hand.
  python paper/scripts/make_tables.py            (run from the repository root)
Sources: results/paperA/part1_B1-B7/behaviour/behaviour_analysis.json (frozen analysis, job REPORT),
         results/paperA/part2_mi350/mechanism_part2.json and patching/*_summary.json (Part 2),
         results/paperA/revision/revision.json, a100/ablate2_summary.json, a100/capsens.json, a100/repair/repair_summary.json,
         endings/episode_endings.json (revision analyses), results/paperA/revision/submission_checks.json (run
         code/analysis_submission_checks.py first), results/development/development_summary.json (code/analysis_development.py),
         code/models.py (parameter counts)."""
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
SC = J("results", "paperA", "revision", "submission_checks.json")          # code/analysis_submission_checks.py
DV = J("results", "development", "development_summary.json")                  # code/analysis_development.py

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


def write(name, rows, header, align, caption=None, label=None, note=None, small=True, star=False, pos="t", size=None, sep=4):
    """rows: list of lists of strings. Writes a complete table environment (caption/label when given) or a bare tabular."""
    body = "\n".join(" & ".join(r) + " \\\\" for r in rows)
    tab = f"\\setlength{{\\tabcolsep}}{{{sep}pt}}\n\\begin{{tabular}}{{{align}}}\n\\toprule\n{' & '.join(header)} \\\\\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}"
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

# ---------------------------------------------------------------- Table 1: H1 main (function Acc@10)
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
      caption="\\textbf{H1: gain of each tool set over grep-only.} Function Acc@10 with grep, read and list only (G) and with the full tool set (ET); gains of the embedding (E), graph (T) and full sets over G (per-task paired differences, five seeds, 500 held-out tasks) with the 95\\% bootstrap CI of ET$-$G; accuracy with no repository access (N, two seeds); and the pre-specified memorization flag (N $> 0.5\\,$G with G $\\geq 0.05$). Params: total parameters of the checkpoint in billions, which exceed the nominal size in the model's name; the Gemma counts include vision and audio towers. $^{\\circ}$: not supported after Holm correction over the 27 tests.",
      label="tab:h1", star=True, size="footnotesize")

# ---------------------------------------------------------------- H1 all arms (appendix), canonical + the pre-registered variants
rows = []
for t in STUDY:
    for a in ("E", "T", "ET"):
        r = one(B["H1_canonical"], model=t, arm=a)
        rows.append([NAME[t] if a == "E" else "", a, f(r["delta"]), ci(r["ci95"]), f"{r['p_signflip']:.4f}", f"{r['p_holm']:.3f}", supp(r)])
write("tab_h1_all", rows, ["Model", "Arm", "$\\Delta$", "95\\% CI", "$p$ (sign-flip)", "Holm $p$", "Supported"], "llrlrrc",
      caption="\\textbf{H1, every pre-specified test} (function Acc@10, tool arm minus G, 500 main tasks, seeds 1--5). Holm correction over the 27 tests; supported means Holm-adjusted $p<0.05$ and CI lower bound $>0$.",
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
write("tab_robust", rows, ["Model", "Primary", "Strict", "Exact id", "Excl.\\ hop-0", "Valid-only", "File Acc@5"], "lrrrrrr",
      caption="\\textbf{The ET$-$G gain under the pre-specified sensitivity variants and the file-level metric.} Primary (with the format repair), strict (no repair), exact-id (no nesting match), hop-0 tasks excluded, episodes with a valid entry only ($n$ = tasks retained), and file Acc@5 (a pre-specified secondary metric that id formatting cannot inflate). $^{\\circ}$: not Holm-supported within its family of 27 tests.",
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
FP = SC["fp8_tost"]; yn = lambda x: "yes" if x else "no"
rows = [[a, f(B["fp8_control_14b"][a]["delta"]), ci(B["fp8_control_14b"][a]["ci95"]), ci(FP["per_arm"][a]["ci90"]), yn(FP["per_arm"][a]["equivalent_within_margin"])] for a in ("G", "E", "T", "ET")]
g = FP["gain_ET_minus_G"]; rows.append(["ET$-$G gain", f(g["delta"]), ci(g["ci95"]), ci(g["ci90"]), yn(g["equivalent_within_margin"])])
write("tab_fp8", rows, ["Arm", "FP8 $-$ BF16", "95\\% CI", "90\\% CI", "Inside $\\pm0.03$"], "lrllc",
      caption="\\textbf{Precision control} (block B3): Qwen3-14B-FP8 minus Qwen3-14B (BF16), function Acc@10, seeds 1--2, per arm, and the same difference for the ET$-$G gain (" + f(g["gain_FP8"]) + " in FP8, " + f(g["gain_BF16"]) + " in BF16). The 95\\% CIs are the pre-specified check; the 90\\% CIs against the $\\pm0.03$ margin (specified for the hardware check) are post hoc. Equivalence is shown for E and ET and is not shown for G, T or the gain.", label="tab:fp8", star=True)
H3 = B["H3"]
HS, HW = SC["H3_split"], SC["wording"]
def h3row(label, r): return [label, f(r["delta"]), ci(r["ci95"]), f(r["lower95_one_sided"]), yn(r["lower95_one_sided"] > -0.05), yn(r["delta"] > -0.05)]
assert abs(HS["pooled_1250"]["delta"] - H3["delta"]) < 5e-4 and abs(HS["main_500"]["delta"] - H3["wording"]["main"]["delta"]) < 5e-4   # the recomputation agrees with the frozen analysis
W = H3["wording"]   # rows other than the extension split are printed from the frozen analysis, so its bootstrap draws are the ones reported
h3c = lambda label, r: [label, f(r["delta"]), ci(r["ci95"]), f(r["lower95_one_sided"])]
rows = [h3c("1,250 tasks (primary)", H3), h3c("\\quad 500 main", W["main"]), h3c("\\quad 750 extension", HS["extension_750"]),
        h3c("\\midrule Paraphrase 1, 500 main", W["p1"]), h3c("Paraphrase 2, 500 main", W["p2"])]
write("tab_h3", rows, ["Tasks and prompt", "$\\Delta$", "95\\% CI", "Bound"], "lrlr",
      caption="\\textbf{H3.} Qwen3-4B with the full tool set minus Qwen3-32B with grep only, function Acc@10, five seeds. Bound: one-sided 95\\% lower bound; non-inferiority requires it to exceed $-0.05$ on the first row. The pre-specified wording condition is that $\\Delta$ stay above $-0.05$ under both paraphrases, which it does. The main/extension split is post hoc.", label="tab:h3", size="footnotesize", sep=3)

# ---------------------------------------------------------------- descriptive by size and arm (appendix)
rows = []
for t in STUDY:
    for a in ("G", "E", "T", "ET"):
        r = acc[(t, a)]
        rows.append([NAME[t] if a == "G" else "", a, f(r["canonical"], sign=False), f(r["file5"], sign=False), f(r["recall10"], sign=False),
                     f(r["gold_revealed"], 2, sign=False), f"{r['tokens'] / 1000:.1f}", f"{r['steps']:.1f}", f"{r['seconds']:.0f}"])
write("tab_desc", rows, ["Model", "Arm", "Canon.\\ Acc@10", "File Acc@5", "Recall@10", "Gold shown", "Tokens (k)", "Steps", "Seconds"], "llrrrrrrr",
      caption="\\textbf{Descriptive results per model and arm} (B1, 500 main tasks, seeds 1--5): function Acc@10, file Acc@5, function recall@10, the share of episodes in which some tool output showed every gold function, and the mean prompt+completion tokens, steps and wall-clock seconds per episode (one RTX PRO 6000, 16--32 concurrent episodes).",
      label="tab:desc", small=False, star=True, size="scriptsize")

# ---------------------------------------------------------------- endings (appendix) from the relabeled table
rows = []
for t in STUDY:
    rs = [r for r in EN if r["block"] == "B1" and r["model"] == t]
    n = sum(r["n"] for r in rs); sub = sum(r["submitted"] for r in rs); cap = sum(r["step_cap"] for r in rs); ov = sum(r["overflow"] for r in rs); o4 = sum(r["other_400"] for r in rs)
    rows.append([NAME[t], f"{n:,}", pct(sub / n), pct(cap / n), pct(ov / n), str(o4)])
write("tab_endings", rows, ["Model", "Episodes", "Submitted (\\%)", "Step cap (\\%)", "Context overflow (\\%)", "Other HTTP 400"], "lrrrrr",
      caption="\\textbf{How B1 episodes end} (relabeled from the raw logs; one ending per episode). An episode that overflows the 32,768-token context on its last allowed step counts as an overflow. Every non-submitting episode scores 0 on every metric.",
      label="tab:endings", star=True)

# ---------------------------------------------------------------- file-level H1 (27) and H4 (appendix)
rows = []
for t in STUDY:
    for a in ("E", "T", "ET"):
        r = one(RV["A_file_level"]["H1"], model=t, arm=a)
        rows.append([NAME[t] if a == "E" else "", a, f(r["delta"]), ci(r["ci95"]), f"{r['p_holm']:.3f}", "\\checkmark" if (r["p_holm"] < 0.05 and r["ci95"][0] > 0) else "--"])
write("tab_file5_all", rows, ["Model", "Arm", "$\\Delta$ file Acc@5", "95\\% CI", "Holm $p$", "Supported"], "llrlrc",
      caption="\\textbf{H1 on file Acc@5} (pre-specified secondary metric; outside the primary Holm family, Holm over its own 27 tests).", label="tab:file5all", small=False, star=True)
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
      caption="\\textbf{What the graph tools add on top of the embedding index} (post hoc): ET minus E on function Acc@10 and on file Acc@5, Holm over the nine models within each metric.",
      label="tab:ete", star=True, size="scriptsize")

# ---------------------------------------------------------------- cross-vendor (appendix)
rows = []
for r in RV["C_cross_vendor"]["strict"]:
    r5 = one(RV["C_cross_vendor"]["file5"], model=r["model"])
    rows.append([NAME[r["model"]], f(r["delta"]), ci(r["ci90"]), "yes" if r["equivalent"] else "no", f(r5["delta"]), ci(r5["ci90"]), "yes" if r5["equivalent"] else "no"])
write("tab_xvendor", rows, ["Model", "$\\Delta$ strict", "90\\% CI", "$\\pm0.03$", "$\\Delta$ file Acc@5", "90\\% CI", "$\\pm0.03$"], "lrlcrlc",
      caption="\\textbf{Cross-vendor reproduction of arm ET} (post hoc; not the pre-specified A100 check): block M on an AMD MI350X (ROCm build of vLLM 0.32.0) minus B1 on an NVIDIA RTX PRO 6000 (CUDA), seeds 1--3, per-task paired, 90\\% CI against the pre-specified equivalence margin of $\\pm0.03$.",
      label="tab:xvendor", star=True)

# ---------------------------------------------------------------- injection and masking runs, block M (main)
INJ = SC["injection"]; MODELS_M = ["qwen3-1.7b", "qwen3-4b", "qwen3-32b-fp8", "gemma-e2b", "gemma-e4b"]
rows = []
for t in MODELS_M:
    r = M2["per_model"][t]; d = r["D_decomposition"]; i = INJ["per_model"][t]
    rows.append([NAME[t].replace(" (FP8)", ""), f(d["exposure_G"], 2, sign=False), f(d["exposure_ET"], 2, sign=False),
                 f(r["M1_exposure_effect"]["delta"]) + " " + ci(r["M1_exposure_effect"]["ci95"]), f(i["file5"]["delta"]) + " " + ci(i["file5"]["ci95"]),
                 pct(i["lineno_share_GI"], 0), f(r["M2_masking_ET_minus_ETM"]["delta"]) + " " + ci(r["M2_masking_ET_minus_ETM"]["ci95"])])
write("tab_mech", rows, ["Model", "Exp.\\ G", "Exp.\\ ET", "Injection (function)", "Injection (file)", "Line no.", "Masking"], "lrrllrl",
      caption="\\textbf{Injection and masking (planned after the main results were read; 500 main tasks, three seeds).} Exp.: exposure, the share of episodes in which tool output showed every gold function, with grep only (G) and with the full set (ET). Injection: function Acc@10 and file Acc@5 when a scripted first grep shows the gold functions' definition lines among distractors (GI), minus accuracy when the same grep shows only distractors (GIP), with 95\\% CIs. Line no.: percentage of GI episodes that submit a line number in place of a qualified name. Masking: function Acc@10 with the full tool set minus the same tools with every line that shows a gold function replaced by a random one (ETM). The file-level injection effect and the line-number share are post hoc.",
      label="tab:mech", star=True, size="footnotesize", sep=3)

rows = []
for t in ["qwen3-1.7b", "qwen3-4b", "qwen3-32b-fp8", "gemma-e2b", "gemma-e4b"]:
    r = M2["per_model"][t]["M1_by_own_exposure"]
    rows.append([NAME[t]] + sum([[f(r[s]["delta"]) + " " + ci(r[s]["ci95"]), str(r[s]["n_tasks_in_stratum"])] for s in ("never", "sometimes", "always")], []))
write("tab_mech_strata", rows, ["Model", "Never found [CI]", "$n$", "Sometimes [CI]", "$n$", "Always found [CI]", "$n$"], "llrlrlr",
      caption="\\textbf{The injection effect (GI$-$GIP, function Acc@10) by how often grep alone showed the gold functions} in the main runs (five seeds): never, sometimes or always.", label="tab:strata", star=True)

# ---------------------------------------------------------------- patching + ablation (appendix)
rows = []
for hf, r in PF.items():
    tag = HF[hf]
    rows.append([NAME[tag], str(r["n_tasks"]), pct(r["share_gap_gt_min"], 0), f"{r['spearman_atp_vs_real']:.2f}", pct(r["share_clean_prefers_gold"], 0), "pass" if r["pass"] else "fail"])
write("tab_patch", rows, ["Model", "Eligible tasks", "Gap $>1$ logit (\\%)", "Spearman (AtP vs real)", "Clean prefers gold (\\%)", "Gate"], "lrrrrc",
      caption="\\textbf{Activation patching, full run on the test set} (one task per eligible task, GI first turn, BF16 checkpoints). The gate, fixed before the full run, requires a $>1$-logit clean$-$corrupted gap on $\\geq60\\%$ of tasks and Spearman $\\rho\\geq0.5$ between attribution-patching estimates and real patches.",
      label="tab:patch", star=True)
rows = []
for hf, r in AB.items():
    tag = HF[hf]; hr = r["hit_rate"]; cr = r["call_rate"]
    rand_hit = sum(hr[f"rand{j}"] for j in range(3)) / 3
    rows.append([NAME[tag], pct(cr["none"], 0), pct(cr["top"], 0), pct(hr["none"], 0), pct(hr["top"], 0), pct(rand_hit, 0),
                 (f(r["extra_hit_drop_given_call"], 2) + " " + ci(r["ci95_hit_given_call"], 2)) if r["extra_hit_drop_given_call"] is not None else "not separable",
                 f(r["extra_metric_drop_top_vs_random"], 2) + " " + ci(r["ci95_metric"], 2)])
write("tab_ablate", rows, ["Model", "Calls, none", "Calls, top", "Hit, none", "Hit, top", "Hit, random", "Extra hit drop $\\mid$ call", "Extra logit drop"], "lrrrrrll",
      caption="\\textbf{Head ablation} (post hoc; one A100; 100 test tasks per model). The 10 heads with the largest real-patching restore outside the first quarter of layers are mean-ablated and compared with three draws of 10 random heads from the same layers. Call rate: share of greedy first actions that are well-formed tool calls. Gold hit: the first action names the gold file or definition. The last two columns give the drop beyond random heads (conditional on a well-formed call for the hit rate) with 95\\% CIs.",
      label="tab:ablate", star=True, size="scriptsize")

# ---------------------------------------------------------------- capsens + repair (appendix)
c30, c60 = CS["cap30_B1"], CS["cap60_F1"]
rows = [["No-submit, G", pct(c30["no_submit"]["G"]), pct(c60["no_submit"]["G"])], ["No-submit, ET", pct(c30["no_submit"]["ET"]), pct(c60["no_submit"]["ET"])],
        ["ET$-$G, strict Acc@10", f(c30["ET_minus_G_strict"]["delta"]) + " " + ci(c30["ET_minus_G_strict"]["ci95"]), f(c60["ET_minus_G_strict"]["delta"]) + " " + ci(c60["ET_minus_G_strict"]["ci95"])],
        ["ET$-$G, file Acc@5", f(c30["ET_minus_G_file5"]["delta"]) + " " + ci(c30["ET_minus_G_file5"]["ci95"]), f(c60["ET_minus_G_file5"]["delta"]) + " " + ci(c60["ET_minus_G_file5"]["ci95"])]]
write("tab_capsens", rows, ["Gemma 4 12B, seeds 1--2", "30 steps (B1, RTX PRO 6000)", "60 steps (F1, A100)"], "lll",
      caption="\\textbf{Step-cap sensitivity for Gemma 4 12B} (block F1, post hoc). Each column is computed within one platform. At 60 steps, 1,024 of 2,000 episodes submit, 279 hit the cap and 697 end at the context limit.",
      label="tab:capsens", star=True)
rr = RP["resolved_rate"]
rows = [["none (issue only)", "0", f"{int(round(rr['none'] * 100))}"], ["G files", "42", f"{int(round(rr['G'] * 100))}"], ["ET files", "63", f"{int(round(rr['ET'] * 100))}"], ["gold files", "64", f"{int(round(rr['oracle'] * 100))}"]]
write("tab_repair", rows, ["Files shown to the repairer", "Applicable patches / 100", "Resolved / 100"], "lrr",
      caption="\\textbf{Repair check} (post hoc; Qwen3-32B-FP8 writes one-shot SEARCH/REPLACE edits for 100 test tasks given the first three files that Qwen3-4B submitted in arm G or ET, seed 1; scored with the SWE-bench harness 4.1.0). With the gold files the repairer resolves 2 of 100, so the check is at floor and cannot show whether localization helps repair.",
      label="tab:repair", star=True)

# ---------------------------------------------------------------- S2 / S3 (frozen secondary analysis, job SECONDARY)
SEC = J("results", "paperA", "amendment1_B8-B9", "secondary", "secondary_analysis.json")
S2, S3 = SEC["S2_post_release"], SEC["S3_shell_harness"]
rows = [[NAME[t], f(S2[t]["ET_minus_G"]["delta"]), ci(S2[t]["ET_minus_G"]["ci95"]), f(S2[t]["arm_N_post_release"]["N"], sign=False),
         f(S2[t]["arm_N_post_release"]["G_same_decodings"], sign=False)] for t in ("qwen3-4b", "gemma-e4b", "qwen3-32b-fp8")]
write("tab_s2", rows, ["Model", "ET$-$G (post-release)", "95\\% CI", "N (post-release)", "G (post-release)"], "lrlrr",
      caption="\\textbf{S2, tasks created after every model's release} (block B8; 300 tasks from 123 repositories, PRs merged June--October 2026; seeds 1--5; N and G on the same decodings, seeds 1--2).",
      label="tab:s2", star=True)
rows = [[NAME[t], f(S3[t]["SET_minus_SG"]["delta"]), ci(S3[t]["SET_minus_SG"]["ci95"]), f(S3[t]["ET_minus_G_same_seeds"]["delta"])] for t in ("qwen3-4b", "qwen3-32b-fp8")]
write("tab_s3", rows, ["Model", "SET$-$SG (shell)", "95\\% CI", "ET$-$G (main harness)"], "lrlr",
      caption="\\textbf{S3, the same tools through a shell harness} (block B9; one \\texttt{bash} tool over a read-only snapshot; SET adds \\texttt{semsearch}, \\texttt{find\\_entity} and \\texttt{graph\\_neighbors} as commands; 500 main tasks, seeds 1--5).",
      label="tab:s3", star=True)

g1 = lambda t: one(B["H1_canonical"], model=t, arm="ET")["delta"]
rows = [["\\multicolumn{4}{l}{\\emph{Post-release tasks, same harness}}"]]
rows += [["\\quad " + NAME[t].replace(" (FP8)", ""), f(S2[t]["ET_minus_G"]["delta"]), ci(S2[t]["ET_minus_G"]["ci95"]), f(g1(t))] for t in ("qwen3-4b", "gemma-e4b", "qwen3-32b-fp8")]
rows += [["\\midrule \\multicolumn{4}{l}{\\emph{Main tasks, shell harness}}"]]
rows += [["\\quad " + NAME[t].replace(" (FP8)", ""), f(S3[t]["SET_minus_SG"]["delta"]), ci(S3[t]["SET_minus_SG"]["ci95"]), f(S3[t]["ET_minus_G_same_seeds"]["delta"])] for t in ("qwen3-4b", "qwen3-32b-fp8")]
body = "\n".join((r[0] + " \\\\") if len(r) == 1 else (" & ".join(r) + " \\\\") for r in rows)
open(os.path.join(OUT, "tab_gen.tex"), "w").write("\\begin{table}[t]\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{4pt}\n\\begin{tabular}{lrlr}\n\\toprule\nSetting and model & Gain & 95\\% CI & Main \\\\\n\\midrule\n" + body +
    "\n\\bottomrule\n\\end{tabular}\n\\caption{\\textbf{Generalization (pre-specified secondary analyses).} Gain on function Acc@10 from adding the structural tools to the harness's own search tools, five seeds. Top: 300 tasks created after every model's release. Bottom: the same tools offered as shell commands. Main: the corresponding gain in the main runs.}\n\\label{tab:gen}\n\\end{table}\n")

# ---------------------------------------------------------------- valid-entry share by arm, placebo included (appendix; post hoc)
VS = SC["valid_share"]
rows = [[NAME[t]] + [f(VS[t][a]["valid"], 2, sign=False) for a in ("G", "E", "T", "ET", "PL")] + [f(VS[t]["G"]["canonical"], sign=False), f(VS[t]["PL"]["canonical"], sign=False), f(VS[t]["ET"]["canonical"], sign=False)] for t in STUDY]
write("tab_valid", rows, ["Model", "G", "E", "T", "ET", "PL", "Acc.\\ G", "Acc.\\ PL", "Acc.\\ ET"], "lrrrrrrrr",
      caption="\\textbf{Share of episodes with at least one valid submitted entry, by tool set} (main runs, five seeds; post hoc), and function Acc@10 for grep-only, placebo and the full set. The placebo raises the valid-entry share of small Qwen3 models well above grep-only without raising accuracy.", label="tab:valid", star=True)

# ---------------------------------------------------------------- error-episode rule (appendix; post hoc)
ER = SC["error_rule"]; fro32 = one(B["H1_canonical"], model="qwen3-32b-fp8", arm="ET")
def errrow(label, n, h1n, r32, h2lb, h3lb, h4n):
    return [label, n, str(h1n), f(r32["delta"]) + " " + ci(r32["ci95"]), f"{r32['p_holm']:.3f}", f(h2lb), f(h3lb), str(h4n)]
rows = [errrow("Scored 0 (frozen analysis)", "0", sum(1 for r in B["H1_canonical"] if r["supported"]), fro32, B["H2"]["PRIMARY_directional"]["lower95_one_sided"], H3["lower95_one_sided"], sum(1 for r in B["H4_information_vs_placebo"] if r["supported"]))]
for key, label in (("identified", "Excluded, identified subset"), ("wide", "Excluded, wide superset")):
    r = ER["sets"][key]
    rows.append(errrow(label, f"{r['excluded_B1']:,}", r["H1_supported"], r["H1"]["qwen3-32b-fp8"]["ET"], r["H2_qwen3"]["lower95_one_sided"], r["H3_pooled_1250"]["lower95_one_sided"], r["H4_supported"]))
write("tab_errrule", rows, ["Error-ended episodes", "$n$", "H1 (of 27)", "Qwen3-32B ET$-$G", "Holm $p$", "H2 bound", "H3 bound", "H4 (of 9)"], "lrrlrrrr",
      caption="\\textbf{Sensitivity to the scoring of episodes that ended on a server error} (post hoc). The frozen analysis scores them 0, a choice the design document does not state; excluding them is the alternative. The released per-episode table cannot mark all " + f"{ER['n_error_endings_B1_from_raw_logs']:,}" + " such endings in the main runs, so two sets bracket them: episodes with no submission and no step-cap flag (a subset), and those plus every capped episode with at least 28,000 tokens (a superset). $n$: episodes removed from the main runs. Under exclusion the Qwen3-32B full-set test passes; H2, H3 and H4 keep their outcomes.",
      label="tab:errrule", star=True, size="footnotesize", sep=3)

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
mac("nEpisodesAll", f"{B['n_episodes'] + 13500 + 1800 + 10000 + 30000 + 2000:,}")   # + B8, B8N, B9, block M, F1 (post hoc)
mac("nEpisodesNoPostHoc", f"{B['n_episodes'] + 13500 + 1800 + 10000 + 30000:,}")
# ---------------------------------------------------------------- episodes per block (appendix)
rows = [[r["block"], r["content"].replace("x", "$\\times$"), str(r["tasks"]), str(r["seeds"]), f"{r['episodes']:,}"] for r in SC["blocks"]]
rows.append(["\\midrule B1--B7", "pre-specified study", "", "", f"{SC['n_episodes']:,}"])
extra = [("B8", "S2: post-release tasks; 3 models; G, PL, ET", 300, 5, 13500), ("B8N", "S2: arm N on the post-release tasks; 3 models", 300, 2, 1800),
         ("B9", "S3: shell harness; Qwen3-4B and 32B; SG, SET", 500, 5, 10000), ("M", "injection and masking (planned): 5 models; GI, GIP, ETM, ET", 500, 3, 30000),
         ("F1", "post hoc: Gemma 4 12B, 60-step cap; G, ET", 500, 2, 2000)]
rows += [[b, c, str(t), str(sd), f"{n:,}"] for b, c, t, sd, n in extra]
rows.append(["\\midrule all", "", "", "", f"{SC['n_episodes'] + sum(e[4] for e in extra):,}"])
write("tab_blocks", rows, ["Block", "Content", "Tasks", "Seeds", "Episodes"], "llrrr",
      caption="\\textbf{Episodes per block.} B1--B7 are the pre-specified study, B8--B9 the secondary analyses added to the design during the main runs, M the planned injection and masking runs, and F1 a post hoc run.", label="tab:blocks", star=True)

# ---------------------------------------------------------------- S1 decomposition (appendix; frozen secondary analysis)
S1 = SEC["S1_exposure_uptake"]["ET_minus_G"]["per_model"]
rows = [[NAME[t], f(S1[t]["total"])] + [f(S1[t][k]["est"]) + " " + ci(S1[t][k]["ci95"]) for k in ("exposure", "uptake", "unexposed")] for t in STUDY]
write("tab_s1", rows, ["Model", "ET$-$G", "Exposure term", "Uptake term", "Unexposed term"], "lrlll",
      caption="\\textbf{S1 (pre-specified secondary analysis): the ET$-$G gain split into an exposure term} (the tools show every gold function more often), \\textbf{an uptake term} (the model submits it more often once shown) \\textbf{and an unexposed term.} Canonical Acc@10, 500 main tasks, seeds 1--5; the split conditions on a post-treatment variable and is descriptive. From Qwen3-14B to Qwen3-32B the exposure term barely moves and the uptake term disappears.", label="tab:s1", star=True)

# ---------------------------------------------------------------- development set (appendix; exploratory)
DN = dict(NAME); DN["qwen3-14b-fp8"] = "Qwen3-14B-FP8"
rows = []
for t, r in DV["per_model"].items():
    rows.append([DN[t], str(len(r["decodings"])), f(r["G"], sign=False), f(r["ET"], sign=False), f(r["ET_minus_G"]), ci(r["ci95"]), f(r["exposure_G"], 2, sign=False), f(r["exposure_ET"], 2, sign=False),
                 f"{r['steps_G']:.1f}", f"{r['steps_ET']:.1f}"])
write("tab_dev", rows, ["Model", "Runs", "G", "ET", "ET$-$G", "95\\% CI", "Exp.\\ G", "Exp.\\ ET", "Steps G", "Steps ET"], "lrrrrlrrrr",
      caption="\\textbf{Development set (SWE-bench Verified; exploratory, not a confirmatory result).} The development runs from which H1--H4 were written: function Acc@10 on the 485 Verified tasks with a function-level gold target, one greedy run plus T$=$0.7 seeds (Runs), the pooled per-task ET$-$G gain with its 95\\% bootstrap CI, the share of episodes in which the tools showed every gold function (Exp.), and mean steps. Qwen3-14B-FP8 is the precision control. One A100; same harness and tool sets as the main study.", label="tab:dev", star=True, size="footnotesize")

he = HS["extension_750"]; hm = HS["main_500"]
mac("HthreeExt", f(he["delta"])); mac("HthreeExtCI", ci(he["ci95"])); mac("HthreeExtLB", f(he["lower95_one_sided"]))
mac("HthreeMain", f(W["main"]["delta"])); mac("HthreeMainCI", ci(W["main"]["ci95"]))
mac("noiseShareMin", pct(SC["noise_share"]["min"], 0)); mac("noiseShareMax", pct(SC["noise_share"]["max"], 0))
mac("fpGainDiff", f(g["delta"])); mac("fpGainDiffCI", ci(g["ci90"]))
mac("eGeET", str(SC["e_vs_et"]["canonical_E_ge_ET"]))
dq = DV["per_model"]; mac("devGainFourteen", f(dq["qwen3-14b"]["ET_minus_G"])); mac("devGainFourteenFP", f(dq["qwen3-14b-fp8"]["ET_minus_G"])); mac("devGainThirtyTwo", f(dq["qwen3-32b-fp8"]["ET_minus_G"]))
mac("devGFourteen", f(dq["qwen3-14b"]["G"], sign=False)); mac("devGThirtyTwo", f(dq["qwen3-32b-fp8"]["G"], sign=False))
for t in MODELS_M:
    k = KEY[t]; i = INJ["per_model"][t]
    mac(f"strictGivenFile{k}", pct(i["strict_given_file5_GI"], 0)); mac(f"linenoEntries{k}", pct(i["lineno_share_of_entries_GI"], 0))
    mac(f"giFile{k}", f(i["file5"]["delta"])); mac(f"giFileci{k}", ci(i["file5"]["ci95"])); mac(f"giStrict{k}", f(i["strict"]["delta"])); mac(f"lineno{k}", pct(i["lineno_share_GI"], 0))
    sh = M2["per_model"][t]["M2_share_of_tool_gain"]; mac(f"maskShare{k}", (f"{sh['est']:.2f}" if abs(sh["ci95"][1] - sh["ci95"][0]) < 3 else "--"))
c = INJ["contrasts"]["32B_minus_1.7B"]["file5"]; mac("giFileContrast", f(c["delta"])); mac("giFileContrastCI", ci(c["ci95"]))
c = INJ["contrasts"]["E4B_minus_E2B"]["file5"]; mac("giFileContrastGemma", f(c["delta"])); mac("giFileContrastGemmaCI", ci(c["ci95"]))
for t in ("qwen3-0.6b", "qwen3-1.7b", "qwen3-4b"):
    for a in ("G", "E", "T", "ET", "PL"): mac(f"valid{a}{KEY[t]}", f(VS[t][a]["valid"], 2, sign=False))
SS = SC["seed_spread"]; mac("seedSDmin", f(SS["sd_min"], sign=False)); mac("seedSDmax", f(SS["sd_max"], sign=False)); mac("seedAllPos", str(SS["models_all_seeds_positive"]))
for key, tag in (("identified", "Ident"), ("wide", "Wide")):
    r = ER["sets"][key]; mac(f"errN{tag}", f"{r['excluded_B1']:,}"); mac(f"errHone{tag}", str(r["H1_supported"])); mac(f"errHolm{tag}", f"{r['H1']['qwen3-32b-fp8']['ET']['p_holm']:.3f}")
mac("errNraw", f"{ER['n_error_endings_B1_from_raw_logs']:,}"); mac("HoneETSupported", str(sum(1 for r in B["H1_canonical"] if r["supported"] and r["arm"] == "ET")))
e32 = one(B["H1_canonical"], model="qwen3-32b-fp8", arm="E"); mac("gainEQthirtyTwo", f(e32["delta"])); mac("holmEQthirtyTwo", f"{e32['p_holm']:.3f}"); mac("holmETQthirtyTwo", f"{fro32['p_holm']:.3f}")
mac("sThreeFour", f(S3["qwen3-4b"]["SET_minus_SG"]["delta"])); mac("sThreeThirtyTwo", f(S3["qwen3-32b-fp8"]["SET_minus_SG"]["delta"]))
mac("sTwoFour", f(S2["qwen3-4b"]["ET_minus_G"]["delta"])); mac("sTwoEfour", f(S2["gemma-e4b"]["ET_minus_G"]["delta"])); mac("sTwoThirtyTwo", f(S2["qwen3-32b-fp8"]["ET_minus_G"]["delta"])); mac("sTwoThirtyTwoCI", ci(S2["qwen3-32b-fp8"]["ET_minus_G"]["ci95"]))
open(os.path.join(ROOT, "paper", "numbers.tex"), "w").write("% generated by paper/scripts/make_tables.py; do not edit\n" +
                                                            "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()) + "\n")
print(len(macros), "macros;", len(os.listdir(OUT)), "table files")

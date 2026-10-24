# SC9: final confirmatory analysis (source of SC9_final_analysis.ipynb; cells are separated by '# %%').
# Pre-specified in v2/README.md Section 0.2 / RESEARCH_PLAN.md. Primary metric: canonical function Acc@10 on the T=0.7 seeds.
# Locally: SC9_ROOT=<dir containing scale_curve/> SC9_GRAPHS=<dir of <instance>.pkl.gz> python sc9_final_analysis.py
import os, sys, json, glob, gzip, pickle, re, random, math, collections, subprocess, tarfile
ROOT = os.environ.get("SC9_ROOT")
if not ROOT:
    from google.colab import drive
    drive.mount("/content/drive"); ROOT = "/content/drive/MyDrive/graphcomp_paper2"
SC = f"{ROOT}/scale_curve"; OUT = f"{SC}/final"; os.makedirs(OUT, exist_ok=True)
GRAPHS = os.environ.get("SC9_GRAPHS") or "/content/graphs"
if not os.path.isdir(GRAPHS) and os.path.exists(f"{ROOT}/precomputed/graphs.tar"):
    tarfile.open(f"{ROOT}/precomputed/graphs.tar").extractall(os.path.dirname(GRAPHS))   # the tar holds graphs/<instance>.pkl.gz
try:
    import statsmodels.api as sm, statsmodels.formula.api as smf, pandas as pd
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "statsmodels", "pandas", "tabulate"], check=True)
    import statsmodels.api as sm, statsmodels.formula.api as smf, pandas as pd
import statsmodels
print("statsmodels", statsmodels.__version__, "| runs under", SC, "| graphs", GRAPHS, os.path.isdir(GRAPHS))

# %%
# canonical scoring (identical to the per-notebook analysis cell and to the audit's rescoring)
def innermost(spans, path, line):
    best = None
    for s, e, nid in spans.get(path, []):
        if s <= line <= e and (best is None or e - s < best[1] - best[0]): best = (s, e, nid)
    return best[2] if best else path
_G = {}
def graph(i):
    if i not in _G:
        p = os.path.join(GRAPHS, i + ".pkl.gz")
        _G[i] = pickle.loads(gzip.decompress(open(p, "rb").read())) if os.path.exists(p) else None
    return _G[i]
def norm_path(p):
    """'./a/b.py', '/a/b.py', ' a/b.py ' -> 'a/b.py' (the harness's own path normalisation)"""
    p = p.strip()
    while p.startswith("./"): p = p[2:]
    return p.lstrip("/")
def repair(s, nodes, spans):
    fp, _, q = s.partition(":")
    fp = norm_path(fp); s = f"{fp}:{q}" if q else fp
    if s in nodes or not q or fp not in nodes: return s
    q = q.strip()
    if re.fullmatch(r"\d+", q): return innermost(spans, fp, int(q))
    q2 = re.sub(r"\(.*\)$", "", re.sub(r"::", ".", q)).strip()
    if f"{fp}:{q2}" in nodes: return f"{fp}:{q2}"
    c = [n for n, v in nodes.items() if v[2] == fp and v[1] == q2.split(".")[-1]]
    return c[0] if len(c) == 1 else s
def fscore(sub, gold, exact=False):
    """function Acc@10; exact=True drops the nesting rule (a submitted class no longer matches the methods inside it)"""
    funcs = [s for s in (sub or []) if ":" in s][:10]; gf = {g for g in gold if ":" in g}
    m = (lambda s, g: s == g) if exact else (lambda s, g: s == g or g.startswith(s + ".") or s.startswith(g + "."))
    return float(all(any(m(s, g) for s in funcs) for g in gf)) if gf else None
NOGRAPH = set()
def canonical(r, exact=False):
    g = graph(r["instance_id"])
    if g is None: NOGRAPH.add(r["instance_id"]); return r["func_acc10"]
    nodes, _, _, spans = g
    return fscore([repair(s, nodes, spans) for s in (r.get("submitted") or [])], r["gold"], exact)

# model tag -> (family, size label, parameters in billions)
MODELS = {"qwen3-0.6b": ("qwen", "0.6B", 0.6), "qwen3-1.7b": ("qwen", "1.7B", 1.7), "qwen3-4b": ("qwen", "4B", 4.0),
          "qwen3-8b": ("qwen", "8B", 8.2), "qwen3-14b": ("qwen", "14B", 14.8), "qwen3-32b-fp8": ("qwen", "32B", 32.8),
          "qwen3-14b-fp8": ("control", "14B-FP8", 14.8),
          "gemma-e2b": ("gemma", "E2B", 5.1), "gemma-e4b": ("gemma", "E4B", 8.0), "gemma-12b": ("gemma", "12B", 12.0)}
rows = []
for path in sorted(glob.glob(f"{SC}/SC*/*/core/results.jsonl")):
    run = path.split("/")[-3]; tag, _, dec = run.rpartition("_")
    if dec.startswith("seed"): tag, _, d0 = tag.rpartition("_"); dec = f"{d0}_{dec}"   # '<tag>_t07_seedN'
    if tag not in MODELS: print("skip unknown run", run); continue
    for r in map(json.loads, open(path)):
        if r.get("error"): continue
        tok = r.get("tokens"); tok = sum(tok.values()) if isinstance(tok, dict) else tok
        rows.append(dict(model=tag, family=MODELS[tag][0], size=MODELS[tag][1], params=MODELS[tag][2], dec=dec, arm=r["arm"],
                         task=r["instance_id"], bucket=r["bucket"], strict=r["func_acc10"],
                         canonical=canonical(r) if r["func_acc10"] is not None else None,
                         exact=canonical(r, exact=True) if r["func_acc10"] is not None else None, file5=r.get("file_acc5"),
                         tokens=tok, seconds=r.get("seconds"), steps=r.get("n_steps"),
                         revealed=bool(r.get("gold_revealed")), submitted_gold=(r["func_acc10"] or 0) > 0))
D = pd.DataFrame(rows)
print(len(D), "episodes;", D.groupby(["model", "dec"]).size().unstack(fill_value=0).to_string())
print("tasks without a graph cache (canonical = strict):", len(NOGRAPH))

# %%
# helpers: per-task paired differences over the T=0.7 seeds; bootstrap CI and sign-flip p over tasks
SEEDS = lambda d: d.startswith("t07_seed")
def per_task(model, arm, metric="canonical", base_model=None, base_arm="G", data=None):
    """task -> mean over shared T=0.7 seeds of metric(model, arm) - metric(base_model or model, base_arm)"""
    D = globals()["D"] if data is None else data
    a = D[(D.model == model) & (D.arm == arm) & D.dec.map(SEEDS) & D[metric].notna()].set_index(["task", "dec"])[metric]
    b = D[(D.model == (base_model or model)) & (D.arm == base_arm) & D.dec.map(SEEDS) & D[metric].notna()].set_index(["task", "dec"])[metric]
    j = pd.concat([a.rename("a"), b.rename("b")], axis=1, join="inner")
    if j.empty: return pd.Series(dtype=float), 0
    return (j.a - j.b).groupby(level=0).mean(), j.index.get_level_values(1).nunique()
def boot(d, reps=10000, one_sided_lower=False):
    d = list(d); rnd = random.Random(0); m = sum(d) / len(d)
    bs = sorted(sum(rnd.choice(d) for _ in d) / len(d) for _ in range(reps))
    perm = sum(abs(sum(x if rnd.random() < .5 else -x for x in d)) >= abs(m * len(d)) - 1e-9 for _ in range(reps))
    out = {"n_tasks": len(d), "delta": round(m, 4), "ci95": [round(bs[int(.025 * reps)], 4), round(bs[int(.975 * reps)], 4)],
           "p_signflip": round((perm + 1) / (reps + 1), 5)}
    if one_sided_lower: out["lower95_one_sided"] = round(bs[int(.05 * reps)], 4)
    return out
def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i]); adj, run = [0.0] * len(ps), 0.0
    for k, i in enumerate(order): run = max(run, min(1.0, (len(ps) - k) * ps[i])); adj[i] = run
    return adj
QWEN = [m for m in MODELS if MODELS[m][0] == "qwen" and m in set(D.model)]
REPORT = {"primary_metric": "canonical function Acc@10, T=0.7 seeds, per-task mean", "models_present": sorted(set(D.model)),
          "tasks_without_graph_cache": len(NOGRAPH)}

# %%
# H1: each tool arm vs G for each of the 9 models (Holm over all model x arm tests). Primary: canonical.
# Secondary: strict, exact-id (no nesting rule), and canonical with hop-0 tasks excluded (sensitivity to issue-named targets).
H1_MODELS = [m for m in MODELS if MODELS[m][0] in ("qwen", "gemma") and m in set(D.model)]
NOHOP0 = D[D.bucket != "hop0"]
for metric, data in (("canonical", None), ("strict", None), ("exact", None), ("canonical_excl_hop0", NOHOP0)):
    tests = []
    for m in H1_MODELS:
        for arm in ("E", "T", "ET"):
            d, k = per_task(m, arm, metric.replace("_excl_hop0", ""), data=data)
            if len(d): tests.append({"size": MODELS[m][1], "arm": arm, "n_seeds": k, **boot(d)})
    for t, a in zip(tests, holm([t["p_signflip"] for t in tests])): t["p_holm"] = round(a, 5); t["supported"] = a < 0.05 and t["ci95"][0] > 0
    REPORT[f"H1_{metric}"] = tests
    print(f"\nH1 ({metric}):"); [print(f"  {t['size']:>5} {t['arm']:>2}-G {t['delta']:+.3f} {t['ci95']} p_holm {t['p_holm']} seeds {t['n_seeds']}") for t in tests]

# %%
# H2: primary = the directional contrast below; secondary: (a) GEE logistic, correct ~ C(arm) * C(size), clustered by task (exchangeable), Wald
# test of the interaction; (b) paired bootstrap contrasts of the per-task gain between sizes; (c) secondary: log-size trend
G2 = D[(D.family == "qwen") & D.arm.isin(["G", "ET"]) & D.dec.map(SEEDS) & D.canonical.notna()].copy()
G2["y"] = G2.canonical.astype(float); G2["logp"] = G2.params.map(math.log)
h2 = {}
if G2["size"].nunique() >= 2:
    try:
        fit = smf.gee("y ~ C(arm) * C(size)", "task", G2, family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable()).fit()
        wt = fit.wald_test_terms(scalar=True).table
        h2["gee_interaction"] = {str(k): {"chi2": round(float(v["statistic"]), 3), "p": float(v["pvalue"]), "df": int(v["df_constraint"])}
                                 for k, v in wt.iterrows() if ":" in str(k)}
        tr = smf.gee("y ~ C(arm) * logp", "task", G2, family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable()).fit()
        h2["log_size_trend_secondary"] = {k: {"coef": round(float(tr.params[k]), 4), "p": float(tr.pvalues[k])} for k in tr.params.index if ":" in k}
    except Exception as e:   # recorded, never silent
        h2["gee_error"] = repr(e); print("!!! H2 GEE failed:", repr(e))
gains = {MODELS[m][1]: per_task(m, "ET")[0] for m in QWEN}
h2["gain_ET_minus_G"] = {s: round(float(g.mean()), 4) for s, g in gains.items() if len(g)}
if "32B" in gains:
    for s in ("1.7B", "4B"):
        if s in gains and len(gains[s]):
            d = (gains[s] - gains["32B"]).dropna(); h2[f"contrast_gain_{s}_minus_32B"] = boot(d)
    if all(s in gains and len(gains[s]) for s in ("1.7B", "4B")):
        # PRIMARY H2 (pre-registered, directional): mean ET-G gain at 1.7B and 4B exceeds the gain at 32B; one-sided 95% lower bound > 0
        d = ((gains["1.7B"] + gains["4B"]) / 2 - gains["32B"]).dropna()
        h2["PRIMARY_directional_small_minus_32B"] = {**boot(d, one_sided_lower=True)}
        h2["PRIMARY_directional_small_minus_32B"]["supported"] = h2["PRIMARY_directional_small_minus_32B"]["lower95_one_sided"] > 0
REPORT["H2"] = h2; print("\nH2:", json.dumps(h2, indent=1))

# %%
# H3: non-inferiority of Qwen3-4B arm ET vs Qwen3-32B arm G (margin 5 points, one-sided 95% bootstrap lower bound)
MARGIN = -0.05
if {"qwen3-4b", "qwen3-32b-fp8"} <= set(D.model):
    d, k = per_task("qwen3-4b", "ET", base_model="qwen3-32b-fp8", base_arm="G")
    h3 = {**boot(d, one_sided_lower=True), "margin": MARGIN, "n_seeds": k}
    h3["non_inferior"] = h3["lower95_one_sided"] > MARGIN
    ds, _ = per_task("qwen3-4b", "ET", "strict", base_model="qwen3-32b-fp8", base_arm="G")
    h3["strict_secondary"] = boot(ds, one_sided_lower=True)
    REPORT["H3"] = h3; print("\nH3:", h3)

# %%
# descriptive (exploratory, no tests): accuracy tables, per-hop, tool use, cost, greedy, FP8 control, Gemma family
S = D[D.dec.map(SEEDS)]
tab = S.groupby(["family", "size", "arm"]).agg(canonical=("canonical", "mean"), strict=("strict", "mean"), file5=("file5", "mean"),
      tokens=("tokens", "mean"), seconds=("seconds", "mean"), steps=("steps", "mean"), gold_revealed=("revealed", "mean")).round(4)
hop = S[S.family == "qwen"].pivot_table(index=["size", "arm"], columns="bucket", values="canonical", aggfunc="mean").round(3)
use = S[S.revealed].groupby(["size", "arm"]).submitted_gold.mean().round(3).rename("p(gold submitted | gold revealed)")
greedy = D[D.dec == "greedy"].pivot_table(index=["family", "size"], columns="arm", values="canonical", aggfunc="mean").round(4)
REPORT["descriptive"] = {"by_size_arm": json.loads(tab.reset_index().to_json(orient="records")),
                         "per_hop_canonical": json.loads(hop.reset_index().to_json(orient="records")),
                         "use_given_revealed": json.loads(use.reset_index().to_json(orient="records")),
                         "greedy_canonical": json.loads(greedy.reset_index().to_json(orient="records"))}
if {"qwen3-14b", "qwen3-14b-fp8"} <= set(D.model):   # FP8 control: same arm, FP8 - BF16, shared seeds (1-2)
    REPORT["fp8_control_14b"] = {arm: boot(per_task("qwen3-14b-fp8", arm, base_model="qwen3-14b", base_arm=arm)[0]) for arm in ("G", "E", "T", "ET")}
print(tab.to_string()); print(hop.to_string()); print(greedy.to_string())

# %%
json.dump(REPORT, open(f"{OUT}/final_analysis.json", "w"), indent=1, default=str)
with open(f"{OUT}/final_tables.md", "w") as f:
    f.write("# Scale curve: final tables\n\nPrimary metric: canonical function Acc@10, mean over T=0.7 seeds.\n\n")
    f.write("## By size and arm (T=0.7 seeds)\n\n" + tab.to_markdown() + "\n\n## Per hop bucket (Qwen3, canonical)\n\n" + hop.to_markdown() +
            "\n\n## Greedy (reported separately)\n\n" + greedy.to_markdown() + "\n")
D.to_csv(f"{OUT}/episodes.csv.gz", index=False)
print("wrote", OUT)

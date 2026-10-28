"""Behavioural analysis (DESIGN 6) and the cross-hardware behavioural check (DESIGN 12.2).

Results layout (written by runner.py): ROOT/<block>/<model tag>/<run>/results.jsonl, run = <decoding>[_<prompt variant>][_think],
decoding = t07_seed<k> (no greedy runs). Blocks: B1 main, B2 arm N, B3 FP8 control, B4 prompt wording, B5 thinking on,
B6 H3 extension tasks, B7 placebo tools (H4), X2 A100.
Primary metric: canonical function Acc@10; unit: per (model, arm, task) mean over the T = 0.7 seeds.
  python analysis_behaviour.py main --results ROOT --graphs GRAPHS --out OUT_DIR [--reps 10000]
  python analysis_behaviour.py xhw --a ROOT_5090 --b ROOT_A100 --graphs GRAPHS --out OUT.json"""
import argparse, collections, glob, gzip, json, math, os, pickle, random, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import models as MD
from hop_depth import innermost

SEEDS = lambda d: d.startswith("t07_seed")


def jsonable(o):
    """numpy scalars -> real Python values (a numpy bool would otherwise be written as the string "True"/"False")"""
    return o.item() if hasattr(o, "item") else str(o)
MARGIN_H3, DELTA_XHW, MAX_STEPS, G_FLOOR = -0.05, 0.03, 30, 0.05


# ------------------------------------------------------------------ canonical scoring (DESIGN 6.2)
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


class Graphs:
    def __init__(self, d): self.d, self.c = d, {}

    def __call__(self, iid):
        if iid not in self.c:
            p = self.d and os.path.join(self.d, iid + ".pkl.gz")
            self.c[iid] = pickle.loads(gzip.decompress(open(p, "rb").read())) if p and os.path.exists(p) else None
        return self.c[iid]


def episode(r, G):
    """one results row -> metrics and format flags"""
    sub = [str(x) for x in (r.get("submitted") or [])]
    g = G(r["instance_id"]); gold = r.get("gold") or []
    if g is not None:
        nodes, _, _, spans = g; rep = [repair(s, nodes, spans) for s in sub]
        valid = [s in nodes for s in rep]
    else: rep, valid = sub, [True] * len(sub)
    err = " ".join(str(s.get("error", "")) for s in r.get("steps") or [])
    tok = r.get("tokens"); tok = sum(tok.values()) if isinstance(tok, dict) else tok
    tools = collections.Counter(s.get("tool") for s in r.get("steps") or [] if s.get("tool") and not s.get("scripted"))
    return {"canonical": fscore(rep, gold), "strict": r.get("func_acc10"), "exact": fscore(rep, gold, exact=True),
            "file5": r.get("file_acc5"), "recall10": r.get("func_recall10"),
            "valid": any(valid), "invalid_share": (1 - sum(valid) / len(valid)) if valid else None,
            "no_submit": r.get("submitted") is None, "step_cap": r.get("submitted") is None and (r.get("n_steps") or 0) >= MAX_STEPS,
            "overflow": bool(re.search(r"context length|max_model_len|maximum context", err)),
            "tokens": tok, "seconds": r.get("seconds"), "steps": r.get("n_steps"), "revealed": bool(r.get("gold_revealed")),
            "tool_calls": dict(tools), "graph_missing": g is None}


def load(root, graphs):
    import pandas as pd
    G, rows = Graphs(graphs), []
    for path in sorted(glob.glob(os.path.join(root, "*", "*", "*", "results.jsonl"))):
        block, tag, run = path.split(os.sep)[-4:-1]
        if tag not in MD.MODELS: print("skip unknown model", path); continue
        think = run.endswith("_think"); run0 = run[:-6] if think else run
        dec, _, variant = run0.partition("_p") if "_p" in run0 else (run0, "", "")
        variant = f"p{variant}" if variant else "main"
        for r in map(json.loads, open(path)):
            if r.get("error"): continue
            if r.get("func_acc10") is None and not (r.get("gold") and any(":" in g for g in r["gold"])): continue
            rows.append({"block": block, "model": tag, "family": MD.family(tag), "size": MD.label(tag), "params": MD.params(tag),
                         "dec": dec, "variant": variant, "think": think, "arm": r["arm"], "task": r["instance_id"],
                         "repo": r["instance_id"].split("__")[0], "bucket": r.get("bucket"), **episode(r, G)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ statistics
def per_task(D, model, arm, metric="canonical", base_model=None, base_arm="G", decs=SEEDS, valid_only=False):
    """task -> mean over shared decodings of metric(model, arm) - metric(base_model or model, base_arm)"""
    import pandas as pd
    sel = lambda m, a_: D[(D.model == m) & (D.arm == a_) & D.dec.map(decs) & D[metric].notna() & (D.valid if valid_only else True)]
    a_ = sel(model, arm).set_index(["task", "dec"])[metric]; b_ = sel(base_model or model, base_arm).set_index(["task", "dec"])[metric]
    j = pd.concat([a_.rename("a"), b_.rename("b")], axis=1, join="inner")
    if j.empty: return pd.Series(dtype=float), 0
    return (j.a - j.b).groupby(level=0).mean(), j.index.get_level_values(1).nunique()


def signflip_p(x, reps=10000, seed=0):
    """two-sided sign-flip permutation p of mean(x) = 0 (x: per-task values)"""
    import numpy as np
    x = np.asarray(list(x), float); flips = np.random.default_rng(seed).choice([-1.0, 1.0], (reps, len(x)))
    return float((1 + (np.abs((flips * x).mean(1)) >= abs(x.mean()) - 1e-12).sum()) / (1 + reps))


def boot(d, reps, one_sided_lower=False, ci90=False):
    """percentile bootstrap over tasks + two-sided sign-flip permutation p (`reps` draws each, seed 0)"""
    import numpy as np
    d = np.asarray(list(d), float); rng = np.random.default_rng(0); m = float(d.mean()); n = len(d)
    bs = np.sort(d[rng.integers(0, n, (reps, n))].mean(1))
    q = lambda x: float(bs[min(int(x * reps), reps - 1)])
    out = {"n_tasks": n, "delta": round(m, 4), "ci95": [round(q(.025), 4), round(q(.975), 4)], "p_signflip": signflip_p(d, reps)}
    if one_sided_lower: out["lower95_one_sided"] = round(q(.05), 4)
    if ci90: out["ci90"] = [round(q(.05), 4), round(q(.95), 4)]
    return out


def holm(ps):
    from statsmodels.stats.multitest import multipletests
    # plain floats: numpy scalars would make every "supported" flag a numpy bool, which json.dump(default=jsonable) writes as
    # the string "False" -- truthy for any reader of the JSON
    return [float(x) for x in multipletests(ps, method="holm")[1]] if len(ps) else []


# ------------------------------------------------------------------ analysis
def main_analysis(a):
    import numpy as np, pandas as pd
    import statsmodels.api as sm, statsmodels.formula.api as smf
    D = load(a.results, a.graphs); os.makedirs(a.out, exist_ok=True)
    R = {"primary_metric": "canonical function Acc@10, T=0.7 seeds, per-task mean", "n_episodes": int(len(D)),
         "episodes_by_block_model_run": {f"{k[0]}/{k[1]}/{k[2]}": int(v) for k, v in D.groupby(["block", "model", "dec"]).size().items()},
         "tasks_without_graph": int(D[D.graph_missing].task.nunique())}
    B1 = D[(D.block == "B1") & (D.variant == "main") & ~D.think]
    study = [m for m in MD.STUDY if m in set(B1.model)]

    # arm N (pre-training knowledge flag): N vs G over the same seeds (1-2)
    B2 = D[D.block == "B2"]; flags = {}
    for m in study:
        n_ = B2[(B2.model == m) & (B2.arm == "N")]
        if not len(n_): continue
        decs = set(n_.dec); g_ = B1[(B1.model == m) & (B1.arm == "G") & B1.dec.isin(decs)]
        flags[m] = {"N": float(n_.canonical.mean()), "G_same_decodings": float(g_.canonical.mean()), "decodings": sorted(decs)}
        G0 = flags[m]["G_same_decodings"]   # below G_FLOOR the ratio is noise (a few lucky answers): flag not applicable
        flags[m]["memorisation_flag"] = (flags[m]["N"] > 0.5 * G0) if G0 >= G_FLOOR else None
    R["arm_N"] = flags

    # H1: each tool arm vs G, every study model; Holm over models x arms within each metric
    for metric, kw in (("canonical", {}), ("strict", {}), ("exact", {}), ("canonical_excl_hop0", {}), ("canonical_valid_only", {"valid_only": True})):
        data = B1[B1.bucket != "hop0"] if metric == "canonical_excl_hop0" else B1
        tests = []
        for m in study:
            for arm in ("E", "T", "ET"):
                d, k = per_task(data, m, arm, metric.split("_excl")[0].split("_valid")[0], **kw)
                if len(d): tests.append({"model": m, "size": MD.label(m), "arm": arm, "n_seeds": k, **boot(d, a.reps)})
        for t, adj in zip(tests, holm([t["p_signflip"] for t in tests])):
            t["p_holm"] = adj; t["supported"] = adj < 0.05 and t["ci95"][0] > 0; t["memorisation_flag"] = flags.get(t["model"], {}).get("memorisation_flag")
        R[f"H1_{metric}"] = tests

    # H2 (primary, directional) and secondary analyses; Gemma as a replication
    def h2(family, small, large):
        out, G2 = {}, B1[(B1.family == family) & B1.arm.isin(["G", "ET"]) & B1.dec.map(SEEDS) & B1.canonical.notna()].copy()
        gains = {m: per_task(B1, m, "ET")[0] for m in MD.MODELS if MD.family(m) == family and m in set(B1.model)}
        out["gain_ET_minus_G"] = {MD.label(m): float(g.mean()) for m, g in gains.items() if len(g)}
        if all(m in gains and len(gains[m]) for m in small + [large]):
            d = (sum(gains[m] for m in small) / len(small) - gains[large]).dropna()
            out["PRIMARY_directional"] = {"contrast": f"mean({', '.join(MD.label(m) for m in small)}) - {MD.label(large)}", **boot(d, a.reps, one_sided_lower=True)}
            out["PRIMARY_directional"]["supported"] = out["PRIMARY_directional"]["lower95_one_sided"] > 0
            for m in small: out[f"contrast_{MD.label(m)}_minus_{MD.label(large)}"] = boot((gains[m] - gains[large]).dropna(), a.reps)
        if G2["model"].nunique() >= 2:
            G2["y"] = G2.canonical.astype(float); G2["logp"] = G2.params.map(math.log)
            try:
                fit = smf.gee("y ~ C(arm) * C(size)", "task", G2, family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable()).fit()
                wt = fit.wald_test_terms(scalar=True).table
                out["gee_omnibus"] = {str(k): {"chi2": float(v["statistic"]), "p": float(v["pvalue"]), "df": int(v["df_constraint"])} for k, v in wt.iterrows() if ":" in str(k)}
                tr = smf.gee("y ~ C(arm) * logp", "task", G2, family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable()).fit()
                out["gee_log_total_params"] = {k: {"coef": float(tr.params[k]), "p": float(tr.pvalues[k])} for k in tr.params.index if ":" in k}
            except Exception as e:
                out["gee_error"] = repr(e)
        return out
    R["H2"] = h2("qwen", ["qwen3-1.7b", "qwen3-4b"], "qwen3-32b-fp8")
    R["H2_gemma_replication"] = h2("gemma", ["gemma-e2b", "gemma-e4b"], "gemma-12b")

    # H3 non-inferiority (main + extension tasks); wording check (each prompt variant, same seeds, main tasks)
    B16 = pd.concat([B1, D[(D.block == "B6") & (D.variant == "main") & ~D.think]])   # H3: main + extension tasks
    if {"qwen3-4b", "qwen3-32b-fp8"} <= set(B1.model):
        d, k = per_task(B16, "qwen3-4b", "ET", base_model="qwen3-32b-fp8")
        h3 = {**boot(d, a.reps, one_sided_lower=True), "margin": MARGIN_H3, "n_seeds": k, "extension_tasks": int(D[D.block == "B6"].task.nunique())}
        h3["non_inferior"] = h3["lower95_one_sided"] > MARGIN_H3
        words = {}
        for v in ("main", "p1", "p2"):
            data = B1 if v == "main" else D[(D.block == "B4") & (D.variant == v) & ~D.think]
            dv, _ = per_task(data, "qwen3-4b", "ET", base_model="qwen3-32b-fp8")   # same seeds as H3, main tasks
            if len(dv): words[v] = {**boot(dv, a.reps, one_sided_lower=True), "direction_holds": float(dv.mean()) > MARGIN_H3}
        h3["wording"] = words; h3["holds_under_all_prompts"] = bool(words) and all(w["direction_holds"] for w in words.values())
        R["H3"] = h3

    # H4 (placebo, amendment 2026-10-28): ET vs PL = the effect of the tools' information, holding tool presence, schemas,
    # output format and action budget fixed; Holm over the 9 models. Also PL - G (presence only) and the information share.
    B17 = D[D.block.isin(["B1", "B7"]) & (D.variant == "main") & ~D.think]; h4 = []
    for m in study:
        d, k = per_task(B17, m, "ET", base_arm="PL")
        if not len(d): continue
        pres, _ = per_task(B17, m, "PL"); tot, _ = per_task(B17, m, "ET")
        row = {"model": m, "size": MD.label(m), "n_seeds": k, **boot(d, a.reps), "placebo_minus_G": boot(pres, a.reps) if len(pres) else None}
        both = pd.concat([d.rename("info"), tot.rename("total")], axis=1, join="inner")
        if len(both) and abs(both.total.mean()) > 1e-9:
            import numpy as np
            rng = np.random.default_rng(0); idx = np.arange(len(both)); I, T_ = both["info"].values, both["total"].values
            bs = sorted(I[s_].mean() / T_[s_].mean() for s_ in (rng.choice(idx, len(idx)) for _ in range(2000)) if abs(T_[s_].mean()) > 1e-9)
            row["information_share_of_gain"] = {"est": float(I.mean() / T_.mean()), "ci95": [float(bs[int(.025 * len(bs))]), float(bs[int(.975 * len(bs)) - 1])]}
        h4.append(row)
    for t, adj in zip(h4, holm([t["p_signflip"] for t in h4])): t["p_holm"] = adj; t["supported"] = adj < 0.05 and t["ci95"][0] > 0
    R["H4_information_vs_placebo"] = h4

    # thinking on (B5) vs off (B1), Qwen3-4B and 14B, shared seeds
    B5 = D[(D.block == "B5") & D.think]; th = {}
    for m in ("qwen3-4b", "qwen3-14b"):
        on, _ = per_task(B5, m, "ET"); off, _ = per_task(B1, m, "ET", decs=lambda x: x in set(B5[B5.model == m].dec) and SEEDS(x))
        if len(on) and len(off):
            b_on = boot(on, a.reps); both = pd.concat([on.rename("on"), off.rename("off")], axis=1, join="inner")
            th[m] = {"gain_thinking_on": b_on, "gain_thinking_off": float(off.mean()), "difference_on_minus_off": boot(both.on - both.off, a.reps)}
            th[m]["depends_on_thinking"] = (np.sign(b_on["delta"]) != np.sign(off.mean())) or not (b_on["ci95"][0] <= off.mean() <= b_on["ci95"][1])
    R["thinking"] = th

    # FP8 control: Qwen3-14B-FP8 (B3) - Qwen3-14B (B1), same arm, shared seeds
    B3 = D[D.block == "B3"]
    if len(B3) and "qwen3-14b" in set(B1.model):
        both = pd.concat([B1[B1.model == "qwen3-14b"], B3])
        R["fp8_control_14b"] = {arm: boot(per_task(both, "qwen3-14b-fp8", arm, base_model="qwen3-14b", base_arm=arm)[0], a.reps) for arm in ("G", "E", "T", "ET")}

    # format failures and descriptive tables (no tests)
    S = B1[B1.dec.map(SEEDS)]
    fmt = S.groupby(["model", "arm"]).agg(no_submit=("no_submit", "mean"), invalid_share=("invalid_share", "mean"), step_cap=("step_cap", "mean"),
                                          overflow=("overflow", "mean"), valid_episode=("valid", "mean")).round(4)
    tab = S.groupby(["family", "size", "arm"]).agg(canonical=("canonical", "mean"), strict=("strict", "mean"), exact=("exact", "mean"),
                                                   file5=("file5", "mean"), recall10=("recall10", "mean"), tokens=("tokens", "mean"),
                                                   seconds=("seconds", "mean"), steps=("steps", "mean"), gold_revealed=("revealed", "mean")).round(4)
    hop = S.pivot_table(index=["size", "arm"], columns="bucket", values="canonical", aggfunc="mean").round(3)
    repo = S.pivot_table(index=["size", "arm"], columns="repo", values="canonical", aggfunc="mean").round(3)
    use = S[S.revealed].groupby(["size", "arm"]).canonical.mean().round(3).rename("p(correct | gold shown)")
    calls = pd.DataFrame([{"size": r.size, "arm": r.arm, **r.tool_calls} for r in S.itertuples()]).groupby(["size", "arm"]).mean().round(2)
    J = lambda df: json.loads(df.reset_index().to_json(orient="records"))
    R["format_failures"] = J(fmt)
    R["descriptive"] = {"by_size_arm": J(tab), "per_hop": J(hop), "per_repo": J(repo), "correct_given_gold_shown": J(use),
                        "tool_calls_per_episode": J(calls)}
    json.dump(R, open(os.path.join(a.out, "behaviour_analysis.json"), "w"), indent=1, default=jsonable)
    with open(os.path.join(a.out, "behaviour_tables.md"), "w") as f:
        f.write("# Behavioural tables\n\nPrimary metric: canonical function Acc@10, mean over T=0.7 seeds.\n\n")
        for nm, df in (("By size and arm", tab), ("Format failures", fmt), ("Per hop bucket", hop), ("Per repository", repo),
                       ("Tool calls per episode", calls)):
            f.write(f"## {nm}\n\n{df.to_markdown()}\n\n")
    D.drop(columns=["tool_calls"]).to_csv(os.path.join(a.out, "episodes.csv.gz"), index=False)
    print(json.dumps({k: R[k] for k in ("H2", "H3") if k in R}, indent=1, default=jsonable)[:3000]); print("wrote", a.out)
    return R


def xhw(a):
    """DESIGN 12.2: Qwen3-4B, arms G and ET, seeds 1-2, A100 (block X2) vs RTX 5090 (block B1). Per task, the mean over the
    two seeds of Acc(A100) - Acc(5090) for ET accuracy and for the ET - G gain; TOST: the 90% bootstrap CI inside +-0.03."""
    import pandas as pd
    A_, B_ = load(a.a, a.graphs), load(a.b, a.graphs)
    A_ = A_[(A_.block == "B1") & (A_.model == "qwen3-4b") & A_.arm.isin(["G", "ET"]) & A_.dec.isin(["t07_seed1", "t07_seed2"]) & (A_.variant == "main") & ~A_.think]
    B_ = B_[(B_.block == "X2") & (B_.model == "qwen3-4b") & B_.arm.isin(["G", "ET"]) & B_.dec.isin(["t07_seed1", "t07_seed2"])]
    piv = lambda X: X.pivot_table(index=["task", "dec"], columns="arm", values="canonical")
    j = pd.concat([piv(A_).add_suffix("_5090"), piv(B_).add_suffix("_a100")], axis=1, join="inner").dropna()
    out = {"n_task_seed": int(len(j)), "delta": DELTA_XHW}
    for nm, d in (("ET_accuracy", j.ET_a100 - j.ET_5090), ("ET_minus_G_gain", (j.ET_a100 - j.G_a100) - (j.ET_5090 - j.G_5090))):
        b = boot(d.groupby(level=0).mean(), a.reps, ci90=True)
        out[nm] = {**b, "equivalent": -DELTA_XHW < b["ci90"][0] and b["ci90"][1] < DELTA_XHW}
    json.dump(out, open(a.out, "w"), indent=1); print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("main"); p.add_argument("--results", required=True); p.add_argument("--graphs"); p.add_argument("--out", required=True)
    p.add_argument("--reps", type=int, default=10000)
    p = sp.add_parser("xhw"); [p.add_argument(f"--{k}", required=True) for k in ("a", "b", "out")]; p.add_argument("--graphs")
    p.add_argument("--reps", type=int, default=10000)
    a = ap.parse_args()
    {"main": main_analysis, "xhw": xhw}[a.cmd](a)

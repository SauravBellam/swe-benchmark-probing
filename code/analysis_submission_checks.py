"""Submission checks (post hoc, 2026-12-10; DESIGN 17). Recomputes, from the per-episode table of blocks B1-B7, the numbers
that the manuscript states but that no earlier analysis file held:
  blocks        episodes per block (the 170,500 total, by block)
  H3_split      4B-ET minus 32B-G on the 500 main tasks, the 750 extension tasks and all 1,250, and the ET-G gains there
  wording_gain  ET-G per model under the two paraphrased prompts (block B4)
  fp8_tost      block B3 against B1 at Qwen3-14B: per-arm difference with its 90% CI against the pre-specified +-0.03 margin,
                and the same for the ET-G gain
  noise_share   share of the variance of a single-seed per-task ET-G difference that is run-to-run noise (B1)
  e_vs_et       number of models whose E arm is at least as accurate as ET (canonical Acc@10, file Acc@5)
  valid_share   share of episodes with at least one valid submitted entry, per model and arm, placebo included (B1, B7)
  seed_spread   the 500-task ET-G gain of each single seed, and its SD over the five seeds (B1)
  injection     Part 2, block M: GI-GIP on file Acc@5 and on strict function Acc@10 (the two scores stored per episode for
                block M), size contrasts, and the share of GI episodes that submit a line number instead of a name
  error_rule    sensitivity to the scoring of episodes that end on a server error: excluded from scoring, as an
                alternative to the frozen analysis, which scores them 0 (the design document does not state a rule). The per-episode table cannot mark all 1,199 such endings, so two
                sets bracket them: 'identified' (no submission and no step-cap flag; a subset) and 'wide' (identified plus
                every capped no-submit episode with at least 28,000 tokens; a superset)
  third pass   submit_rates (no-submit and valid-entry share per model and tool set, arms PL and N included), thinking_levels
                (accuracy and no-submit share with thinking off and on), paraphrase_contrast (4B gain minus 32B gain under
                each paraphrased prompt), h2_steps (each smaller Qwen3 gain minus the 32B gain; the 32B gain and the H2
                contrast without django), cluster (repository-cluster bootstrap, 12 clusters, of the gains, H2 and H3),
                per_repo (ET-G per repository), h3_blocks (main against extension tasks), mc_precision (the Qwen3-32B
                full-set sign-flip test with 1,000,000 flips), generalization (blocks B8 and B9 on strict function Acc@10 and
                file Acc@5, the two scores stored per episode there, with no-submit shares), arm_N_buckets (no-access
                accuracy by how the issue mentions a gold function, main and post-release tasks)
None of this is a pre-specified test. Percentile bootstrap over tasks, 10,000 resamples, fixed seed.
  python code/analysis_submission_checks.py        (from the repository root; writes results/paperA/revision/submission_checks.json)"""
import glob, gzip, json, os
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "results", "paperA", "part1_B1-B7", "behaviour", "episodes.csv.gz")
SRC_M = os.path.join(ROOT, "results", "paperA", "part2_mi350", "episodes_M.csv.gz")
OUT = os.path.join(ROOT, "results", "paperA", "revision", "submission_checks.json")
RAW = os.path.join(ROOT, "results", "paperA", "amendment1_B8-B9")
STUDY = ["qwen3-0.6b", "qwen3-1.7b", "qwen3-4b", "qwen3-8b", "qwen3-14b", "qwen3-32b-fp8", "gemma-e2b", "gemma-e4b", "gemma-12b"]
MARGIN = 0.03
RNG = np.random.default_rng(20261210)


def tmean(df, metric="canonical"):
    return df.groupby("task")[metric].mean()


def est(d, n=10000):
    d = np.asarray(d, float); m = d[RNG.integers(0, len(d), (n, len(d)))].mean(1)
    lo, hi = np.percentile(m, [2.5, 97.5]); l90, h90 = np.percentile(m, [5, 95])
    return {"n_tasks": int(len(d)), "delta": round(float(d.mean()), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)],
            "ci90": [round(float(l90), 4), round(float(h90), 4)], "lower95_one_sided": round(float(l90), 4)}


def raw(block):
    """per-episode records of block B8, B8N or B9 (strict function Acc@10 and file Acc@5 are the scores stored there)"""
    rows = []
    for fn in sorted(glob.glob(os.path.join(RAW, block, "*", "*", "results.jsonl.gz"))):
        model, dec = fn.split(os.sep)[-3], fn.split(os.sep)[-2]
        for line in gzip.open(fn, "rt"):
            r = json.loads(line)
            rows.append({"model": model, "dec": dec, "task": r["instance_id"], "arm": r["arm"], "bucket": r["bucket"], "file5": r["file_acc5"],
                         "strict": r["func_acc10"], "no_call": r["submitted"] is None, "empty": r["submitted"] is not None and len(r["submitted"]) == 0})
    return pd.DataFrame(rows)


def cluster_est(d, repo, n=10000):
    """percentile bootstrap that resamples repositories (not tasks) with replacement; d: per-task values indexed by task"""
    g = pd.DataFrame({"x": d, "r": repo.reindex(d.index)}).groupby("r").x.agg(["sum", "count"]).values
    i = RNG.integers(0, len(g), (n, len(g))); m = g[i][:, :, 0].sum(1) / g[i][:, :, 1].sum(1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    return {"n_tasks": int(len(d)), "n_clusters": int(len(g)), "delta": round(float(d.mean()), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)], "lower95_one_sided": round(float(np.percentile(m, 5)), 4)}


def main():
    ep = pd.read_csv(SRC)
    out = {"note": "post hoc submission checks (DESIGN 17, 2026-12-10); not pre-specified tests", "source": "results/paperA/part1_B1-B7/behaviour/episodes.csv.gz"}
    what = {"B1": "main: 9 models x G/E/T/ET", "B2": "arm N (issue only), 9 models", "B3": "Qwen3-14B-FP8 precision control", "B4": "wording check: prompts p1, p2; Qwen3-4B and 32B; G and ET",
            "B5": "thinking on: Qwen3-4B and 14B; G and ET", "B6": "H3 extension tasks: Qwen3-4B and 32B; G and ET", "B7": "placebo arm PL, 9 models"}
    g = ep.groupby("block")
    out["blocks"] = [{"block": b, "content": what[b], "models": int(d.model.nunique()), "arms": ",".join(sorted(d.arm.unique())), "tasks": int(d.task.nunique()),
                      "seeds": int(d.dec.nunique()), "episodes": int(len(d))} for b, d in g]
    out["n_episodes"] = int(len(ep))
    sel = lambda blocks, model, arm, variant="main": ep[ep.block.isin(blocks) & (ep.model == model) & (ep.arm == arm) & (ep.variant == variant) & (~ep.think)]
    h3 = {}
    for name, blocks in (("main_500", ["B1"]), ("extension_750", ["B6"]), ("pooled_1250", ["B1", "B6"])):
        a, b = tmean(sel(blocks, "qwen3-4b", "ET")), tmean(sel(blocks, "qwen3-32b-fp8", "G"))
        r = est((a - b).dropna().values); r["acc_4B_ET"] = round(float(a.mean()), 4); r["acc_32B_G"] = round(float(b.mean()), 4)
        r["lower_bound_above_margin"] = bool(r["lower95_one_sided"] > -0.05); r["point_estimate_above_margin"] = bool(r["delta"] > -0.05)
        r["gain_ET_minus_G"] = {m: est((tmean(sel(blocks, m, "ET")) - tmean(sel(blocks, m, "G"))).dropna().values) for m in ("qwen3-4b", "qwen3-32b-fp8")}
        h3[name] = r
    out["H3_split"] = h3
    wg = {}
    for v in ("p1", "p2"):
        a, b = tmean(sel(["B4"], "qwen3-4b", "ET", v)), tmean(sel(["B4"], "qwen3-32b-fp8", "G", v))
        r = est((a - b).dropna().values); r["point_estimate_above_margin"] = bool(r["delta"] > -0.05); r["lower_bound_above_margin"] = bool(r["lower95_one_sided"] > -0.05)
        r["gain_ET_minus_G"] = {m: est((tmean(sel(["B4"], m, "ET", v)) - tmean(sel(["B4"], m, "G", v))).dropna().values) for m in ("qwen3-4b", "qwen3-32b-fp8")}
        wg[v] = r
    out["wording"] = wg
    b3 = ep[ep.block == "B3"]; decs = sorted(b3.dec.unique())
    b1 = ep[(ep.block == "B1") & (ep.model == "qwen3-14b") & ep.dec.isin(decs)]
    fp = {"decodings": decs, "margin": MARGIN, "per_arm": {}}
    for arm in ("G", "E", "T", "ET"):
        r = est((tmean(b3[b3.arm == arm]) - tmean(b1[b1.arm == arm])).dropna().values)
        r["equivalent_within_margin"] = bool(r["ci90"][0] > -MARGIN and r["ci90"][1] < MARGIN); fp["per_arm"][arm] = r
    gf = tmean(b3[b3.arm == "ET"]) - tmean(b3[b3.arm == "G"]); gb = tmean(b1[b1.arm == "ET"]) - tmean(b1[b1.arm == "G"])
    r = est((gf - gb).dropna().values); r["gain_FP8"] = round(float(gf.mean()), 4); r["gain_BF16"] = round(float(gb.mean()), 4)
    r["equivalent_within_margin"] = bool(r["ci90"][0] > -MARGIN and r["ci90"][1] < MARGIN); fp["gain_ET_minus_G"] = r
    out["fp8_tost"] = fp
    B1 = ep[ep.block == "B1"]; ns = {}
    for m in STUDY:
        x = B1[B1.model == m].pivot_table(index=["task", "dec"], columns="arm", values="canonical")
        d = (x["ET"] - x["G"]).unstack("dec")
        ns[m] = round(float(d.var(axis=1, ddof=1).mean() / d.stack().var(ddof=1)), 3)
    out["noise_share"] = {"definition": "mean within-task variance over seeds of the single-seed difference ET-G, divided by its total variance over tasks and seeds (B1, canonical Acc@10)",
                          "per_model": ns, "min": min(ns.values()), "max": max(ns.values())}
    t = B1.groupby(["model", "arm"])[["canonical", "file5", "revealed"]].mean().unstack("arm")
    out["e_vs_et"] = {"canonical_E_ge_ET": int((t["canonical"]["E"] >= t["canonical"]["ET"]).sum()), "file5_E_ge_ET": int((t["file5"]["E"].round(3) >= t["file5"]["ET"].round(3)).sum()), "n_models": len(STUDY)}
    out["exposure_B1"] = {m: {a: round(float(t["revealed"][a][m]), 4) for a in ("G", "E", "T", "ET")} for m in STUDY}
    # ---- added 2026-12-10 (second pass); appended so that the random stream of the checks above is unchanged ----
    main_ep = ep[ep.block.isin(["B1", "B7"]) & (ep.variant == "main") & (~ep.think)]
    v = main_ep.groupby(["model", "arm"])[["valid", "canonical"]].mean()
    out["valid_share"] = {m: {a: {"valid": round(float(v.loc[(m, a), "valid"]), 3), "canonical": round(float(v.loc[(m, a), "canonical"]), 3)} for a in ("G", "E", "T", "ET", "PL")} for m in STUDY}
    ss = {}
    for m in STUDY:
        x = B1[B1.model == m].pivot_table(index=["task", "dec"], columns="arm", values="canonical")
        g = (x["ET"] - x["G"]).groupby("dec").mean()
        ss[m] = {"per_seed": [round(float(t), 3) for t in g.values], "sd": round(float(g.std(ddof=1)), 3), "min": round(float(g.min()), 3), "max": round(float(g.max()), 3), "all_positive": bool((g > 0).all())}
    out["seed_spread"] = {"definition": "mean over the 500 main tasks of the single-seed difference ET-G (canonical Acc@10), per seed", "per_model": ss,
                          "sd_min": min(r["sd"] for r in ss.values()), "sd_max": max(r["sd"] for r in ss.values()), "models_all_seeds_positive": int(sum(r["all_positive"] for r in ss.values()))}
    M = pd.read_csv(SRC_M); M = M[M.arm.isin(["GI", "GIP"])].copy()
    M["lineno"] = M.submitted.fillna("[]").map(lambda t: any(str(e).rsplit(":", 1)[-1].isdigit() for e in json.loads(t)[:10] if ":" in str(e)))
    inj = {"note": "block M stores strict function Acc@10 and file Acc@5 per episode; the canonical values are in mechanism_part2.json", "per_model": {}, "contrasts": {}}
    diff = {}
    for m in ("qwen3-1.7b", "qwen3-4b", "qwen3-32b-fp8", "gemma-e2b", "gemma-e4b"):
        r = {}
        for metric, col in (("file5", "file_acc5"), ("strict", "func_acc10")):
            t = M[M.model == m].groupby(["instance_id", "arm"])[col].mean().unstack("arm")
            diff[(m, metric)] = (t["GI"] - t["GIP"]).dropna(); r[metric] = est(diff[(m, metric)].values)
        gi = M[(M.model == m) & (M.arm == "GI")]
        r["lineno_share_GI"] = round(float(gi.lineno.mean()), 3)                     # episodes that submit at least one line number
        ent = [str(e) for t in gi.submitted.fillna("[]") for e in json.loads(t)[:10]]
        r["lineno_share_of_entries_GI"] = round(float(np.mean([(":" in e) and e.rsplit(":", 1)[-1].strip().isdigit() for e in ent])), 3)
        r["file5_GI"] = round(float(gi.file_acc5.mean()), 3); r["strict_given_file5_GI"] = round(float(gi[gi.file_acc5 == 1].func_acc10.mean()), 3)
        inj["per_model"][m] = r
    for name, (a, b) in {"32B_minus_1.7B": ("qwen3-32b-fp8", "qwen3-1.7b"), "32B_minus_4B": ("qwen3-32b-fp8", "qwen3-4b"), "E4B_minus_E2B": ("gemma-e4b", "gemma-e2b")}.items():
        inj["contrasts"][name] = {metric: est((diff[(a, metric)] - diff[(b, metric)]).dropna().values) for metric in ("file5", "strict")}
    out["injection"] = inj
    nosub = ep.no_submit & (ep.variant == "main") & (~ep.think)
    sets = {"identified": nosub & (~ep.step_cap), "wide": nosub & ((~ep.step_cap) | (ep.tokens >= 28000))}
    er = {"alternative_rule": "episodes ending in a server or harness error, context overflow included, are excluded from scoring",
          "frozen_analysis": "such episodes are no-submits scored 0", "n_error_endings_B1_from_raw_logs": 1199, "sets": {}}
    def gain(e, blocks, ma, aa, mb, ab):
        x = e[e.block.isin(blocks)]
        a = x[(x.model == ma) & (x.arm == aa)].set_index(["task", "dec"]).canonical; b = x[(x.model == mb) & (x.arm == ab)].set_index(["task", "dec"]).canonical
        return (a - b).dropna().groupby("task").mean()     # only the (task, seed) cells present in both conditions
    for name, mask in sets.items():
        e = ep[(ep.variant == "main") & (~ep.think) & (~mask)]
        r = {"excluded_B1": int((mask & (ep.block == "B1")).sum()), "excluded_B1_by_model": {m: int((mask & (ep.block == "B1") & (ep.model == m)).sum()) for m in STUDY},
             "excluded_B7": int((mask & (ep.block == "B7")).sum()), "excluded_B6": int((mask & (ep.block == "B6")).sum())}
        def family(tests):        # the pre-specified H1/H4 procedure: sign-flip p (10,000 flips), Holm, supported if Holm p < 0.05 and CI > 0
            res = []
            for key, d in tests:
                x = est(d); d = np.asarray(d, float)
                flips = RNG.choice([-1.0, 1.0], (10000, len(d))); null = np.abs((flips * d).mean(1))
                x["p_signflip"] = float((1 + (null >= abs(d.mean()) - 1e-12).sum()) / 10001); res.append((key, x))
            order = np.argsort([x["p_signflip"] for _, x in res]); run = 0.0
            for rank, i in enumerate(order):
                run = max(run, min(1.0, (len(res) - rank) * res[i][1]["p_signflip"])); res[i][1]["p_holm"] = round(run, 4)
            for _, x in res: x["supported"] = bool(x["p_holm"] < 0.05 and x["ci95"][0] > 0)
            return res
        h1 = family([((m, a), gain(e, ["B1"], m, a, m, "G").values) for m in STUDY for a in ("E", "T", "ET")])
        r["H1"] = {m: {a: x for (mm, a), x in h1 if mm == m} for m in STUDY}; r["H1_supported"] = int(sum(x["supported"] for _, x in h1))
        r["H1_ET_minus_G"] = {m: r["H1"][m]["ET"] for m in STUDY}
        h4 = family([(m, gain(e, ["B1", "B7"], m, "ET", m, "PL").values) for m in STUDY])
        r["H4_ET_minus_PL"] = dict(h4); r["H4_supported"] = int(sum(x["supported"] for _, x in h4))
        gq = {m: gain(e, ["B1"], m, "ET", m, "G") for m in STUDY}
        r["H2_qwen3"] = est(((gq["qwen3-1.7b"] + gq["qwen3-4b"]) / 2 - gq["qwen3-32b-fp8"]).dropna().values)
        r["H2_gemma"] = est(((gq["gemma-e2b"] + gq["gemma-e4b"]) / 2 - gq["gemma-12b"]).dropna().values)
        r["H3_pooled_1250"] = est(gain(e, ["B1", "B6"], "qwen3-4b", "ET", "qwen3-32b-fp8", "G").values)
        er["sets"][name] = r
    out["error_rule"] = er
    # ---- added 2026-12-10 (third pass); appended so that the random stream of the checks above is unchanged ----
    r3 = lambda x: round(float(x), 4)
    me = ep[(ep.variant == "main") & (~ep.think) & ep.block.isin(["B1", "B2", "B7"]) & ep.model.isin(STUDY)]
    sr = me.groupby(["model", "arm"]).agg(no_submit=("no_submit", "mean"), valid=("valid", "mean"), canonical=("canonical", "mean"), strict=("strict", "mean"), n=("task", "size"))
    out["submit_rates"] = {m: {a: {k: (int(sr.loc[(m, a), k]) if k == "n" else r3(sr.loc[(m, a), k])) for k in sr.columns} for a in ("G", "E", "T", "ET", "PL", "N")} for m in STUDY}
    tl = {}
    for m in ("qwen3-4b", "qwen3-14b"):
        tl[m] = {}
        for mode, d in (("off", ep[(ep.block == "B1") & (ep.model == m)]), ("on", ep[(ep.block == "B5") & (ep.model == m)])):
            tl[m][mode] = {a: {k: r3(d[d.arm == a][k].mean()) for k in ("canonical", "no_submit", "valid")} for a in ("G", "ET")}
    out["thinking_levels"] = tl
    gq = {m: (tmean(sel(["B1"], m, "ET")) - tmean(sel(["B1"], m, "G"))).dropna() for m in STUDY}
    out["paraphrase_contrast"] = {v: est(((tmean(sel(["B4"], "qwen3-4b", "ET", v)) - tmean(sel(["B4"], "qwen3-4b", "G", v))) - (tmean(sel(["B4"], "qwen3-32b-fp8", "ET", v)) - tmean(sel(["B4"], "qwen3-32b-fp8", "G", v)))).dropna().values) for v in ("p1", "p2")}
    repo = ep[ep.block.isin(["B1", "B6"])].drop_duplicates("task").set_index("task").repo
    h2c = ((gq["qwen3-1.7b"] + gq["qwen3-4b"]) / 2 - gq["qwen3-32b-fp8"]).dropna()
    nd = repo.reindex(h2c.index) != "django"
    out["h2_steps"] = {"smaller_minus_32B": {m: est((gq[m] - gq["qwen3-32b-fp8"]).dropna().values) for m in STUDY[:5]},
                       "django_tasks": int((~nd).sum()), "gain_32B_without_django": est(gq["qwen3-32b-fp8"][nd.values].values), "H2_without_django": est(h2c[nd.values].values)}
    h3d = (tmean(sel(["B1", "B6"], "qwen3-4b", "ET")) - tmean(sel(["B1", "B6"], "qwen3-32b-fp8", "G"))).dropna()
    out["cluster"] = {"note": "repositories resampled with replacement (12 clusters, so the intervals are rough)", "gain_ET_minus_G": {m: cluster_est(gq[m], repo) for m in STUDY},
                      "H2_qwen3": cluster_est(h2c, repo), "H3_pooled_1250": cluster_est(h3d, repo)}
    reps = repo.reindex(gq[STUDY[0]].index).value_counts()
    out["per_repo"] = {"n_tasks": {r: int(n) for r, n in reps.items()}, "gain_ET_minus_G": {m: {r: r3(gq[m][(repo.reindex(gq[m].index) == r).values].mean()) for r in reps.index} for m in STUDY}}
    from scipy import stats
    hm = (tmean(sel(["B1"], "qwen3-4b", "ET")) - tmean(sel(["B1"], "qwen3-32b-fp8", "G"))).dropna().values; he = (tmean(sel(["B6"], "qwen3-4b", "ET")) - tmean(sel(["B6"], "qwen3-32b-fp8", "G"))).dropna().values
    bm = hm[RNG.integers(0, len(hm), (10000, len(hm)))].mean(1); be = he[RNG.integers(0, len(he), (10000, len(he)))].mean(1)
    out["h3_blocks"] = {"note": "main (B1) and extension (B6) tasks are disjoint draws from one random order and ran in different sessions, so a difference between task samples cannot be separated from a difference between sessions",
                        "extension_minus_main": r3(he.mean() - hm.mean()), "ci95": [r3(np.percentile(be - bm, 2.5)), r3(np.percentile(be - bm, 97.5))], "welch_p": r3(stats.ttest_ind(he, hm, equal_var=False).pvalue),
                        "levels": {b: {"4B_ET": r3(sel([b], "qwen3-4b", "ET").canonical.mean()), "4B_G": r3(sel([b], "qwen3-4b", "G").canonical.mean()), "32B_G": r3(sel([b], "qwen3-32b-fp8", "G").canonical.mean()), "32B_ET": r3(sel([b], "qwen3-32b-fp8", "ET").canonical.mean())} for b in ("B1", "B6")}}
    d32 = gq["qwen3-32b-fp8"].values.astype(np.float32); hits = 0; NF = 1_000_000
    for _ in range(NF // 20000):
        fl = (RNG.integers(0, 2, (20000, len(d32)), dtype=np.int8) * 2 - 1).astype(np.float32)
        hits += int((np.abs(fl @ d32) / len(d32) >= abs(float(d32.mean())) - 1e-7).sum())
    p_big = (1 + hits) / (NF + 1)
    fro = json.load(open(os.path.join(ROOT, "results", "paperA", "part1_B1-B7", "behaviour", "behaviour_analysis.json")))["H1_canonical"]
    mine = next(r for r in fro if r["model"] == "qwen3-32b-fp8" and r["arm"] == "ET"); mult = sum(1 for r in fro if r["p_signflip"] >= mine["p_signflip"])
    out["mc_precision"] = {"test": "H1, Qwen3-32B, ET minus G", "flips": NF, "p_signflip": round(p_big, 5), "holm_multiplier_from_frozen_order": mult, "p_holm": round(min(1.0, mult * p_big), 4),
                           "frozen_p_signflip_10000_flips": round(mine["p_signflip"], 5), "frozen_p_holm": round(mine["p_holm"], 4)}
    b8, b8n, b9 = raw("B8"), raw("B8N"), raw("B9")
    def gen(d, tool, basearm, models):
        res = {}
        for m in models:
            x = d[d.model == m]; r = {}
            for metric in ("strict", "file5"):
                t = x.groupby(["task", "arm"])[metric].mean().unstack("arm")
                r[metric] = est((t[tool] - t[basearm]).dropna().values); r[metric]["level_base"] = r3(x[x.arm == basearm][metric].mean()); r[metric]["level_tools"] = r3(x[x.arm == tool][metric].mean())
            r["no_submit"] = {a: r3(x[x.arm == a].no_call.mean()) for a in sorted(x.arm.unique())}
            r["no_submit_or_empty"] = {a: r3((x[x.arm == a].no_call | x[x.arm == a].empty).mean()) for a in sorted(x.arm.unique())}
            res[m] = r
        return res
    b1s = ep[ep.block == "B1"].groupby(["model", "arm"])[["strict", "file5"]].mean()
    out["generalization"] = {"note": "blocks B8 and B9 store strict function Acc@10 and file Acc@5 per episode; the primary-metric gains are in secondary_analysis.json",
                             "post_release": gen(b8, "ET", "G", ("qwen3-4b", "gemma-e4b", "qwen3-32b-fp8")), "shell": gen(b9, "SET", "SG", ("qwen3-4b", "qwen3-32b-fp8")),
                             "main_harness_levels": {m: {a: {k: r3(b1s.loc[(m, a), k]) for k in ("strict", "file5")} for a in ("G", "ET")} for m in ("qwen3-4b", "gemma-e4b", "qwen3-32b-fp8")}}
    grp = lambda b: "named" if b == "hop0" else ("one_hop" if b == "hop1" else "farther_or_absent")
    nb = {}
    for m in ("qwen3-4b", "gemma-e4b", "qwen3-32b-fp8"):
        a = ep[(ep.block == "B2") & (ep.model == m)]; b = b8n[b8n.model == m]; nb[m] = {}
        for name, d, nosub in (("main", a.assign(g=a.bucket.map(grp)), a.no_submit), ("post_release", b.assign(g=b.bucket.map(grp)), b.no_call)):
            nb[m][name] = {"no_submit": r3(nosub.mean()), "strict_all": r3(d.strict.mean()), "by_mention": {k: {"n_tasks": int(v.task.nunique()), "n_episodes": int(len(v)), "strict": r3(v.strict.mean()), "correct_episodes": int(v.strict.sum())} for k, v in d.groupby("g")}}
    out["arm_N_buckets"] = {"note": "arm N (issue only), seeds 1-2, strict function Acc@10 (the score stored for both task sets); named: the issue names a gold definition (hop0); one_hop: it names a graph neighbour of one (hop1); farther_or_absent: hop2, hop3+, no_mention, unreachable", "per_model": nb}
    json.dump(out, open(OUT, "w"), indent=1); print("wrote", os.path.relpath(OUT, ROOT))


if __name__ == "__main__":
    main()

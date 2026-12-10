"""Submission checks (post hoc, 2026-12-10; DESIGN 17). Recomputes, from the per-episode table of blocks B1-B7, the numbers
that the manuscript states but that no earlier analysis file held:
  blocks        episodes per block (the 170,500 total, by block)
  H3_split      4B-ET minus 32B-G on the 500 main tasks, the 750 extension tasks and all 1,250, and the ET-G gains there
  wording_gain  ET-G per model under the two paraphrased prompts (block B4)
  fp8_tost      block B3 against B1 at Qwen3-14B: per-arm difference with its 90% CI against the registered +-0.03 margin,
                and the same for the ET-G gain
  noise_share   share of the variance of a single-seed per-task ET-G difference that is run-to-run noise (B1)
  e_vs_et       number of models whose E arm is at least as accurate as ET (canonical Acc@10, file Acc@5)
None of this is a registered test. Percentile bootstrap over tasks, 10,000 resamples, fixed seed.
  python code/analysis_submission_checks.py        (from the repository root; writes results/paperA/revision/submission_checks.json)"""
import json, os
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "results", "paperA", "part1_B1-B7", "behaviour", "episodes.csv.gz")
OUT = os.path.join(ROOT, "results", "paperA", "revision", "submission_checks.json")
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


def main():
    ep = pd.read_csv(SRC)
    out = {"note": "post hoc submission checks (DESIGN 17, 2026-12-10); not registered tests", "source": "results/paperA/part1_B1-B7/behaviour/episodes.csv.gz"}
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
    json.dump(out, open(OUT, "w"), indent=1); print("wrote", os.path.relpath(OUT, ROOT))


if __name__ == "__main__":
    main()

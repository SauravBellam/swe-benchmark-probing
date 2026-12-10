"""Development-set summary (SWE-bench Verified; exploratory, never a confirmatory result; DESIGN 2.1, EXPLORATION.md).
The development scale-curve runs (2026-10-23/24, one A100, the same harness and four tool sets, greedy plus T = 0.7 seeds)
are the evidence from which H1-H4 were written. This script summarises them for the manuscript's development appendix:
  per model   canonical function Acc@10 of G and ET and the pooled ET-G gain with its CI (from the runs' own analysis files),
              and the share of episodes in which the tools showed every gold definition, per arm (from the episode table)
  fp8_14b     Qwen3-14B-FP8 against Qwen3-14B (BF16) on the decodings both have: canonical gains side by side, and the
              paired per-task difference in strict Acc@10 per arm with a 90% CI
Inputs: results/development/analysis_SC*.json, results/development/dev_episodes.csv.gz.
  python code/analysis_development.py      (from the repository root; writes results/development/development_summary.json)"""
import glob, json, os
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEV = os.path.join(ROOT, "results", "development")
ORDER = ["qwen3-0.6b", "qwen3-1.7b", "qwen3-4b", "qwen3-8b", "qwen3-14b", "qwen3-32b-fp8", "qwen3-14b-fp8"]
RNG = np.random.default_rng(20261210)


def main():
    ep = pd.read_csv(os.path.join(DEV, "dev_episodes.csv.gz"))
    expo = ep.groupby(["model", "arm"])["revealed"].mean().unstack("arm")
    steps = ep.groupby(["model", "arm"])["steps"].mean().unstack("arm")
    per = {}
    for path in sorted(glob.glob(os.path.join(DEV, "analysis_SC*.json"))):
        a = json.load(open(path)); m = a.get("model")
        c = a.get("canonical: ET vs G")
        if m not in ORDER or not c or "seeds_pooled" not in c: continue
        pr = c["per_run"]
        per[m] = {"n_tasks": list(pr.values())[0]["n"], "decodings": a["decodings"],
                  "G": round(float(np.mean([v["G"] for v in pr.values()])), 4), "ET": round(float(np.mean([v["ET"] for v in pr.values()])), 4),
                  "ET_minus_G": c["seeds_pooled"]["delta"], "ci95": c["seeds_pooled"]["ci95"],
                  "E_minus_G": a["canonical: E vs G"]["seeds_pooled"]["delta"], "T_minus_G": a["canonical: T vs G"]["seeds_pooled"]["delta"],
                  "exposure_G": round(float(expo["G"][m]), 4), "exposure_ET": round(float(expo["ET"][m]), 4),
                  "steps_G": round(float(steps["G"][m]), 2), "steps_ET": round(float(steps["ET"][m]), 2)}
    out = {"note": "development set (SWE-bench Verified); exploratory, not a confirmatory result", "per_model": {m: per[m] for m in ORDER if m in per}}
    fp, bf = ep[ep.model == "qwen3-14b-fp8"], ep[ep.model == "qwen3-14b"]
    decs = sorted(set(fp.dec) & set(bf.dec)); arms = {}
    for arm in ("G", "E", "T", "ET"):
        d = (fp[(fp.arm == arm) & fp.dec.isin(decs)].groupby("task").strict.mean() - bf[(bf.arm == arm) & bf.dec.isin(decs)].groupby("task").strict.mean()).dropna().values
        b = d[RNG.integers(0, len(d), (10000, len(d)))].mean(1)
        arms[arm] = {"n_tasks": int(len(d)), "delta": round(float(d.mean()), 4), "ci90": [round(float(x), 4) for x in np.percentile(b, [5, 95])]}
    out["fp8_14b"] = {"decodings": decs, "strict_FP8_minus_BF16": arms,
                      "canonical_gain_FP8": per["qwen3-14b-fp8"]["ET_minus_G"], "canonical_gain_FP8_ci95": per["qwen3-14b-fp8"]["ci95"],
                      "canonical_gain_BF16": per["qwen3-14b"]["ET_minus_G"], "canonical_gain_BF16_ci95": per["qwen3-14b"]["ci95"]}
    json.dump(out, open(os.path.join(DEV, "development_summary.json"), "w"), indent=1); print("wrote results/development/development_summary.json")


if __name__ == "__main__":
    main()

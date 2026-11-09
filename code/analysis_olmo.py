"""Amendment 3: replication of H1, H2 and H4 in the OLMo family (blocks OB1, OB2, OB7). Separate Holm families; not pooled
with Qwen3 or Gemma 4. O-H1: E/T/ET - G per model (Holm over 6). O-H2: gain(7B) - gain(32B), one-sided 95% lower bound > 0.
O-H4: ET - PL per model (Holm over 2). Repeated on file Acc@5 (secondary); memorisation flag; hop-0-excluded and valid-only O-H1.
  python analysis_olmo.py --results ROOT --graphs GRAPHS --out OUT.json [--reps 10000]
  python analysis_olmo.py --selftest"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analysis_behaviour import load, per_task, boot, holm, jsonable, G_FLOOR

SMALL, LARGE = "olmo-7b", "olmo-32b-fp8"
MODELS = [SMALL, LARGE]


def family(tests):
    for t, adj in zip(tests, holm([t["p_signflip"] for t in tests])):
        t["p_holm"] = adj; t["supported"] = adj < 0.05 and t["ci95"][0] > 0
    return tests


def analyze(D, reps):
    B1 = D[D.block == "OB1"]; B17 = D[D.block.isin(["OB1", "OB7"])]; R = {"n_episodes": int(len(D))}
    H1 = lambda X, metric, **kw: family([{"model": m, "arm": a, **boot(per_task(X, m, a, metric, **kw)[0], reps)} for m in MODELS for a in ("E", "T", "ET")])
    def H2(metric):
        g = {m: per_task(B1, m, "ET", metric)[0] for m in MODELS}; r = boot((g[SMALL] - g[LARGE]).dropna(), reps, one_sided_lower=True)
        return {**r, "supported": r["lower95_one_sided"] > 0, "gain": {m: float(v.mean()) for m, v in g.items()}}
    H4 = lambda metric: family([{"model": m, **boot(per_task(B17, m, "ET", metric, base_arm="PL")[0], reps)} for m in MODELS])
    for metric, tag in (("canonical", "primary"), ("file5", "secondary_file5")):
        R[tag] = {"O_H1": H1(B1, metric), "O_H2": H2(metric), "O_H4": H4(metric)}
    R["O_H1_excl_hop0"] = H1(B1[B1.bucket != "hop0"], "canonical"); R["O_H1_valid_only"] = H1(B1, "canonical", valid_only=True)
    R["PL_minus_G"] = {m: boot(per_task(B17, m, "PL")[0], reps) for m in MODELS}; R["flag"] = {}
    for m in MODELS:
        n_ = D[(D.block == "OB2") & (D.model == m)]; g_ = B1[(B1.model == m) & (B1.arm == "G") & B1.dec.isin(set(n_.dec))]
        N, G = float(n_.canonical.mean()), float(g_.canonical.mean())
        R["flag"][m] = {"N": N, "G": G, "memorisation_flag": (N > 0.5 * G) if G >= G_FLOOR else None}
    return R


def selftest():
    import numpy as np, pandas as pd
    rng = np.random.default_rng(0); rows = []
    for m, gain in ((SMALL, .25), (LARGE, .02)):
        for t in range(300):
            p = rng.uniform(.2, .5)
            for s in range(1, 6):
                for arm, pa, blk in (("G", p, "OB1"), ("E", p + gain, "OB1"), ("T", p, "OB1"), ("ET", p + gain, "OB1"), ("PL", p, "OB7")):
                    y = float(rng.random() < pa)
                    rows.append({"block": blk, "model": m, "dec": f"t07_seed{s}", "arm": arm, "task": f"t{t}", "bucket": "hop1", "canonical": y, "file5": y, "valid": True})
                if s <= 2: rows.append({"block": "OB2", "model": m, "dec": f"t07_seed{s}", "arm": "N", "task": f"t{t}", "bucket": "hop1", "canonical": 0.0, "file5": 0.0, "valid": True})
    R = analyze(pd.DataFrame(rows), 2000); P = R["primary"]
    assert P["O_H2"]["supported"], P["O_H2"]
    h1 = {(t["model"], t["arm"]): t["supported"] for t in P["O_H1"]}
    assert h1[(SMALL, "ET")] and not h1[(SMALL, "T")] and not h1[(LARGE, "T")], h1
    h4 = {t["model"]: t["supported"] for t in P["O_H4"]}; assert h4[SMALL] and not h4[LARGE], h4
    print("olmo analysis selftest OK")


if __name__ == "__main__":
    if "--selftest" in sys.argv: selftest(); sys.exit()
    ap = argparse.ArgumentParser(); ap.add_argument("--results", required=True); ap.add_argument("--graphs", required=True); ap.add_argument("--out", required=True); ap.add_argument("--reps", type=int, default=10000)
    a = ap.parse_args(); D = load(a.results, a.graphs); D = D[D.block.isin(["OB1", "OB2", "OB7"])]
    R = analyze(D, a.reps); json.dump(R, open(a.out, "w"), indent=1, default=jsonable); print(json.dumps(R, indent=1, default=jsonable)[:6000])

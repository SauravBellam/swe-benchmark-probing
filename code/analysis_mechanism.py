"""Paper B, part 1: why do tools help small agents more? (DESIGN_PAPER_B 5.1). Behavioural mediation by intervention.
Inputs: the results root with Paper A's blocks (B1 G / ET, B2 arm N, B7 PL) and Paper B's block M (GI, GIP, ETM).
Per model (paired within task, mean over the seeds both arms share; percentile bootstrap and sign-flip p over tasks):
  M1   exposure effect      GI - GIP: the causal effect of being shown the gold definition
  M1s  ... by stratum       of the model's own exposure rate in arm G (Paper A B1, 5 seeds): never / sometimes / always found
  M1h  headroom check       conversion c per model, the slope of the task-level M1 on the task's unexposed share
                            (1 - own exposure rate in G and GIP); the size contrast of c is 0 under exposure headroom
  M2   masking              ET - ETM: the part of the tool gain that passes through showing the gold; share of ET - G
  M3   substitution         M1 and the tool gain on tasks the model answers without tools (arm N) vs not
  M4   termination          GI - GIP and ET - G in the share of episodes that submit; uptake among submitting episodes
  D    decomposition        ET - G = exposure part + uptake part (descriptive, two-factor split), and the gain predicted
                            from the change in exposure times the measured exposure effect (M1 in the never-found stratum)
Size contrasts (as Paper A H2): mean(Qwen3-1.7B, 4B) - Qwen3-32B; Gemma: mean(E2B, E4B) - 12B.
  python analysis_mechanism.py --results ROOT --graphs GRAPHS --out OUT.json [--reps 10000]"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import models as MD
from analysis_behaviour import load, boot, holm, jsonable

SMALL = {"qwen": (["qwen3-1.7b", "qwen3-4b"], "qwen3-32b-fp8"), "gemma": (["gemma-e2b", "gemma-e4b"], "gemma-12b")}


def per_task_mean(D, model, arm, col="canonical", tasks=None):
    """task -> mean over seeds of col for (model, arm)"""
    x = D[(D.model == model) & (D.arm == arm) & D[col].notna()]
    if tasks is not None: x = x[x.task.isin(tasks)]
    return x.groupby("task")[col].mean()


def paired(D, model, a, b, col="canonical", tasks=None):
    """task -> mean over shared seeds of col(a) - col(b)"""
    import pandas as pd
    sel = lambda arm: D[(D.model == model) & (D.arm == arm) & D[col].notna()].set_index(["task", "dec"])[col]
    j = pd.concat([sel(a).rename("a"), sel(b).rename("b")], axis=1, join="inner")
    if tasks is not None: j = j[j.index.get_level_values(0).isin(tasks)]
    return (j.a.astype(float) - j.b.astype(float)).groupby(level=0).mean()


def est(d, reps):
    return boot(d.values, reps) if len(d) >= 5 else {"n_tasks": int(len(d)), "error": "fewer than 5 tasks"}


def size_contrast(per_model, fam, reps):
    """per_model: model -> task series; mean(small models) - large model, paired by task"""
    import pandas as pd
    small, large = SMALL[fam]
    if large not in per_model or not all(m in per_model for m in small): return {"error": "models missing"}
    j = pd.concat([per_model[m].rename(m) for m in small + [large]], axis=1, join="inner").dropna()
    return est(j[small].mean(1) - j[large], reps) | {"contrast": f"mean({', '.join(small)}) - {large}"}


def conversion(d1, e):
    """slope through the origin of the task-level exposure effect on the task's unexposed share: M1_t ~ c (1 - e_t)"""
    import numpy as np
    x = 1 - e.reindex(d1.index).values; y = d1.values; ok = ~np.isnan(x) & ~np.isnan(y)
    return float((x[ok] * y[ok]).sum() / (x[ok] ** 2).sum()) if (x[ok] ** 2).sum() > 0 else float("nan")


def conversion_contrast(M1, E, fam, reps):
    """M1h: conversion c of the small models (mean) minus the large model's, tasks resampled jointly across the models.
    Exposure headroom predicts 0: a forced exposure converts equally, so the smaller tool gain of large models is their
    higher own exposure. A positive value means small models also convert better; negative, large models convert better."""
    import numpy as np, pandas as pd
    small, large = SMALL[fam]; ms = small + [large]
    if not all(m in M1 for m in ms): return {"error": "models missing"}
    tasks = sorted(set.intersection(*[set(M1[m].index) for m in ms]))
    if len(tasks) < 5: return {"error": "fewer than 5 common tasks"}
    f = lambda T: np.mean([conversion(M1[m].loc[T], E[m]) for m in small]) - conversion(M1[large].loc[T], E[large])
    rng = np.random.default_rng(0); T = np.array(tasks)
    bs = np.sort([f(list(T[rng.integers(0, len(T), len(T))])) for _ in range(reps)])
    return {"contrast": f"conversion mean({', '.join(small)}) - {large}", "n_tasks": len(tasks), "delta": f(tasks),
            "ci95": [float(bs[int(.025 * reps)]), float(bs[int(.975 * reps) - 1])],
            "conversion": {m: conversion(M1[m].loc[tasks], E[m]) for m in ms}}


def main(a):
    import numpy as np, pandas as pd
    D = load(a.results, a.graphs)
    D = D[(D.block.isin(["B1", "B2", "B7", "M"])) & (D.variant == "main") & (~D.think)]
    if ((D.block == "M") & (D.arm == "ET")).any():   # amendment 2: ET re-run in block M (same platform as ETM) replaces B1's ET
        D = D[~((D.block == "B1") & (D.arm == "ET"))]
    models = [m for m in MD.STUDY if m in set(D.model)]
    R = {"n_episodes": int(len(D)), "episodes": {f"{b}/{arm}": int(n) for (b, arm), n in D.groupby(["block", "arm"]).size().items()}, "models": models}
    # tasks where the injection could show a gold definition (a function / class gold exists): GI revealed it in every episode
    gi = D[D.arm == "GI"]; inj_ok = set(gi.groupby("task").revealed.all().loc[lambda s: s].index)
    R["tasks_injectable"] = len(inj_ok); R["tasks_with_GI"] = int(gi.task.nunique())
    expo_G = {m: per_task_mean(D, m, "G", "revealed") for m in models}           # the model's own exposure rate, arm G (5 seeds)
    knows = {m: D[(D.model == m) & (D.arm == "N")].groupby("task").canonical.max() for m in models}   # arm N correct in any seed
    D["submits"] = (~D.no_submit.astype(bool)).astype(float)
    out, M1_rows, M2_rows = {}, [], []
    per = {"M1": {}, "M1_never": {}, "gain": {}, "dexpo": {}, "M2": {}, "own_expo": {}}
    for m in models:
        r = out[m] = {}
        e = expo_G[m]; strata = {"never": set(e[e == 0].index), "sometimes": set(e[(e > 0) & (e < 1)].index), "always": set(e[e == 1].index)}
        d1 = paired(D, m, "GI", "GIP", tasks=inj_ok); per["M1"][m] = d1
        r["M1_exposure_effect"] = est(d1, a.reps); M1_rows.append((m, r["M1_exposure_effect"]))
        r["M1_by_own_exposure"] = {k: est(d1[d1.index.isin(v)], a.reps) | {"n_tasks_in_stratum": len(v)} for k, v in strata.items()}
        per["M1_never"][m] = d1[d1.index.isin(strata["never"])]
        own = D[(D.model == m) & D.arm.isin(["G", "GIP"])].groupby("task").revealed.mean()   # own exposure: G (5 seeds) + GIP (3)
        per["own_expo"][m] = own; r["M1_conversion"] = conversion(d1, own)
        g = paired(D, m, "ET", "G"); per["gain"][m] = g; r["tool_gain_ET_minus_G"] = est(g, a.reps)
        dx = paired(D, m, "ET", "G", "revealed"); per["dexpo"][m] = dx; r["exposure_change_ET_minus_G"] = est(dx, a.reps)
        d2 = paired(D, m, "ET", "ETM"); per["M2"][m] = d2; r["M2_masking_ET_minus_ETM"] = est(d2, a.reps); M2_rows.append((m, r["M2_masking_ET_minus_ETM"]))
        j = pd.concat([d2.rename("m"), g.rename("g")], axis=1, join="inner").dropna()
        if len(j) >= 5:
            rng = np.random.default_rng(0); idx = rng.integers(0, len(j), (a.reps, len(j)))
            bs = np.sort([j.m.values[k].mean() / j.g.values[k].mean() for k in idx if j.g.values[k].mean() != 0])
            r["M2_share_of_tool_gain"] = {"est": float(j.m.mean() / j.g.mean()) if j.g.mean() else None,
                                          "ci95": [float(bs[int(.025 * len(bs))]), float(bs[int(.975 * len(bs))])] if len(bs) else None,
                                          "note": "uninformative where ET - G is near 0"}
        kn = knows[m]; k1, k0 = set(kn[kn > 0].index), set(kn[kn == 0].index)
        r["M3_substitution"] = {"share_tasks_known_without_tools": float(len(k1) / max(len(kn), 1)),
                                "M1_known": est(d1[d1.index.isin(k1)], a.reps), "M1_unknown": est(d1[d1.index.isin(k0)], a.reps),
                                "gain_known": est(g[g.index.isin(k1)], a.reps), "gain_unknown": est(g[g.index.isin(k0)], a.reps)}
        sub = D[D.submits == 1]
        r["M4_termination"] = {"submit_rate": {arm: float(D[(D.model == m) & (D.arm == arm)].submits.mean()) for arm in ("G", "ET", "PL", "GI", "GIP", "ETM")
                                               if len(D[(D.model == m) & (D.arm == arm)])},
                               "GI_minus_GIP_submit": est(paired(D, m, "GI", "GIP", "submits", tasks=inj_ok), a.reps),
                               "uptake_among_submitting": {arm: float(sub[(sub.model == m) & (sub.arm == arm) & sub.revealed].canonical.mean())
                                                           for arm in ("G", "ET", "GI") if len(sub[(sub.model == m) & (sub.arm == arm) & sub.revealed])}}
        # descriptive decomposition and the exposure-only prediction
        x = lambda arm: D[(D.model == m) & (D.arm == arm) & D.canonical.notna()]
        G_, E_ = x("G"), x("ET")
        if len(G_) and len(E_):
            eg, et = G_.revealed.mean(), E_.revealed.mean()
            ug, ut = G_[G_.revealed].canonical.mean(), E_[E_.revealed].canonical.mean(); ng, nt = G_[~G_.revealed].canonical.mean(), E_[~E_.revealed].canonical.mean()
            conv = r["M1_by_own_exposure"]["never"].get("delta")
            r["D_decomposition"] = {"exposure_G": float(eg), "exposure_ET": float(et), "uptake_G": float(ug), "uptake_ET": float(ut),
                                    "exposure_part": float((et - eg) * ((ug + ut) / 2 - (ng + nt) / 2)),
                                    "uptake_part": float(((eg + et) / 2) * (ut - ug) + (1 - (eg + et) / 2) * (nt - ng)),
                                    "observed_gain": float(E_.canonical.mean() - G_.canonical.mean()),
                                    "predicted_gain_exposure_only": float((et - eg) * conv) if conv is not None else None,
                                    "note": "two-factor split of acc = e*u + (1-e)*n; descriptive (exposure is post-treatment). The prediction uses M1 in "
                                            "the never-found stratum as the effect of one exposure"}
    for rows, key in ((M1_rows, "M1_exposure_effect"), (M2_rows, "M2_masking_ET_minus_ETM")):
        ok = [(m, e) for m, e in rows if "p_signflip" in e]
        for (m, e), adj in zip(ok, holm([e["p_signflip"] for _, e in ok])): e["p_holm"] = adj; e["supported"] = adj < 0.05 and e["ci95"][0] > 0
    R["per_model"] = out
    R["size_contrasts"] = {fam: {"M1_exposure_effect": size_contrast(per["M1"], fam, a.reps),
                                 "M1h_conversion_headroom_check": conversion_contrast(per["M1"], per["own_expo"], fam, min(a.reps, 2000)),
                                 "M1_never_found_common_tasks": size_contrast(per["M1_never"], fam, a.reps),
                                 "tool_gain": size_contrast(per["gain"], fam, a.reps),
                                 "exposure_change": size_contrast(per["dexpo"], fam, a.reps),
                                 "M2_masking": size_contrast(per["M2"], fam, a.reps)} for fam in SMALL}
    json.dump(R, open(a.out, "w"), indent=1, default=jsonable)
    print(json.dumps({m: {k: (v.get("delta") if isinstance(v, dict) else v) for k, v in o.items() if k in ("M1_exposure_effect", "tool_gain_ET_minus_G", "M2_masking_ET_minus_ETM")}
                      for m, o in out.items()}, indent=1, default=jsonable))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--results", required=True); ap.add_argument("--graphs", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--reps", type=int, default=10000)
    main(ap.parse_args())

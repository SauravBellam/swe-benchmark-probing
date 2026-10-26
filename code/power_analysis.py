"""Power analysis for the confirmatory design (DESIGN 10), from the exploration runs on SWE-bench Verified (development
data: SC1-SC8, T = 0.7 seeds 1-4; strict function Acc@10, because the canonical metric needs the code graphs).

Behaviour (H1-H3, wording, thinking, FP8). For a per-task paired difference d(t, s) on task t and seed s, the variance of
the per-task mean over K seeds is  sigma2_task + sigma2_run / K  (sigma2_run: within-task variance across seeds;
sigma2_task: between-task variance of the true per-task difference). Both are estimated from seeds 1-4, the formula is
checked against the empirical variance for K = 1..4, and then projected to N tasks and K seeds:
SE = sqrt((sigma2_task + sigma2_run / K) / N). MDE at 80% power = (z_{1-alpha/2} + z_0.8) SE (two-sided) or
(z_{1-alpha} + z_0.8) SE (one-sided); the worst Holm level for H1 is alpha / 27.

Probe and causal test. From the seed-1 trajectories: eligible trajectories (>= 2 answered calls), pairs, rule-B
positives, matching comparisons and PR6 source units per model. AUROC-type standard errors use Hanley & McNeil (1982)
with a design effect 1 + (m - 1) rho for the m pairs of a trajectory (rho = within-trajectory correlation of probe
scores: unknown before the runs, so a range is reported), times 1.1 for the corrected resampled t-test
(sqrt(10 (1/100 + 1/9)) for 10 x 10-fold CV). PR6: MDE in standard deviations of the per-task paired difference for
the sign-flip test at the Holm level over 3 depths x 9 models, with power 0.93 per control so that all three required
controls are passed jointly with probability about 0.8.
  python power_analysis.py --sc SCALE_CURVE_DIR --out OUT_PREFIX"""
import argparse, collections, glob, gzip, json, math, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.stats import norm

N_TEST, K_MAIN, K_SMALL = 500, 5, 2
DIRS = {"qwen3-0.6b": "SC1_qwen3_0.6b", "qwen3-1.7b": "SC2_qwen3_1.7b", "qwen3-4b": "SC3_qwen3_4b", "qwen3-8b": "SC4_qwen3_8b",
        "qwen3-14b": "SC5_qwen3_14b", "qwen3-32b-fp8": "SC6_qwen3_32b_fp8", "qwen3-14b-fp8": "SC7_qwen3_14b_fp8",
        "gemma-e2b": "SC8_gemma4_family", "gemma-e4b": "SC8_gemma4_family", "gemma-12b": "SC8_gemma4_family"}
z = norm.ppf


def opener(p): return gzip.open(p, "rt") if p.endswith(".gz") else open(p)


def find(root, tag, run, name):
    for ext in ("", ".gz"):
        p = os.path.join(root, DIRS[tag], f"{tag}_{run}", "core", name + ext)
        if os.path.exists(p): return p
    return None


def load_acc(root):
    """acc[tag][seed][(task, arm)] = strict function Acc@10"""
    acc = collections.defaultdict(dict)
    for tag in DIRS:
        for s in range(1, 5):
            p = find(root, tag, f"t07_seed{s}", "results.jsonl")
            if not p: continue
            acc[tag][s] = {(r["instance_id"], r["arm"]): r["func_acc10"] for r in map(json.loads, opener(p))
                           if not r.get("error") and r.get("func_acc10") is not None}
    return acc


def diffs(acc, a, arm_a, b, arm_b, seeds=None):
    """(tasks x seeds) matrix of acc(a, arm_a) - acc(b, arm_b), tasks present in every seed"""
    seeds = seeds or sorted(set(acc[a]) & set(acc[b]))
    if not seeds: return None
    tasks = set.intersection(*[{t for t, ar in acc[a][s] if ar == arm_a} & {t for t, ar in acc[b][s] if ar == arm_b} for s in seeds])
    tasks = sorted(tasks)
    return np.array([[acc[a][s][(t, arm_a)] - acc[b][s][(t, arm_b)] for s in seeds] for t in tasks]) if tasks else None


def components(M):
    """M: tasks x seeds -> (mean, sigma2_task, sigma2_run, empirical vs predicted variance of the per-task mean for K = 1..k)"""
    k = M.shape[1]; run = float(M.var(axis=1, ddof=1).mean()) if k > 1 else float("nan")
    task = max(float(M.mean(1).var(ddof=1)) - run / k, 0.0) if k > 1 else float(M.var(ddof=1))
    check = {K: {"empirical": float(np.mean([M[:, list(c)].mean(1).var(ddof=1) for c in combos(k, K)])), "predicted": task + run / K}
             for K in range(1, k + 1)} if k > 1 else {}
    return float(M.mean()), task, run, check


def combos(k, K):
    import itertools
    return list(itertools.combinations(range(k), K))[:20]


def se(task, run, N, K): return math.sqrt((task + run / K) / N)


def two_sided(delta, s, alpha): return float(norm.cdf(abs(delta) / s - z(1 - alpha / 2)))


def behaviour(acc):
    out = {"metric": "strict function Acc@10 (Verified, development); canonical scoring needs graphs not available here",
           "N_tasks": N_TEST, "K_seeds_main": K_MAIN}
    h1, holm_worst = {}, 0.05 / 27
    for tag in ("qwen3-0.6b", "qwen3-1.7b", "qwen3-4b", "qwen3-8b", "qwen3-14b", "qwen3-32b-fp8", "gemma-e2b", "gemma-e4b"):
        for arm in ("E", "T", "ET"):
            M = diffs(acc, tag, arm, tag, "G")
            if M is None or M.shape[1] < 2: continue
            m, t_, r_, chk = components(M); K = K_MAIN if M.shape[1] >= 4 else K_SMALL
            s = se(t_, r_, N_TEST, K if tag.startswith("qwen") else K_MAIN)
            h1[f"{tag} {arm}-G"] = {"observed_delta": round(m, 4), "sigma2_task": round(t_, 4), "sigma2_run": round(r_, 4),
                                    "run_share": round(r_ / (t_ + r_), 3) if t_ + r_ else None, "seeds_in_data": M.shape[1],
                                    "SE_at_500x5": round(s, 4), "MDE_holm_worst": round((z(1 - holm_worst / 2) + z(.8)) * s, 4),
                                    "MDE_alpha05": round((z(.975) + z(.8)) * s, 4), "power_holm_worst_at_observed": round(two_sided(m, s, holm_worst), 3),
                                    "variance_check_K": {K_: {k2: round(v, 5) for k2, v in d.items()} for K_, d in chk.items()}}
    out["H1"] = h1
    g = {tag: diffs(acc, tag, "ET", tag, "G") for tag in ("qwen3-1.7b", "qwen3-4b", "qwen3-32b-fp8")}
    if all(v is not None for v in g.values()):
        seeds = sorted(set(acc["qwen3-1.7b"]) & set(acc["qwen3-4b"]) & set(acc["qwen3-32b-fp8"]))
        tasks = sorted(set.intersection(*[{t for t, a in acc[m][s] if a in ("G", "ET")} for m in g for s in seeds]))
        def gain(m, t, s): return acc[m][s].get((t, "ET"), np.nan) - acc[m][s].get((t, "G"), np.nan)
        C = np.array([[(gain("qwen3-1.7b", t, s) + gain("qwen3-4b", t, s)) / 2 - gain("qwen3-32b-fp8", t, s) for s in seeds] for t in tasks])
        C = C[~np.isnan(C).any(1)]
        m, t_, r_, _ = components(C); s = se(t_, r_, N_TEST, K_MAIN)
        out["H2_primary_contrast"] = {"observed": round(m, 4), "SE_at_500x5": round(s, 4), "MDE_one_sided": round((z(.95) + z(.8)) * s, 4),
                                      "power_at_observed": round(float(norm.cdf(m / s - z(.95))), 3), "n_tasks_data": len(C)}
    M = diffs(acc, "qwen3-4b", "ET", "qwen3-32b-fp8", "G")
    if M is not None:
        m, t_, r_, _ = components(M)
        res = {"observed_4B_ET_minus_32B_G": round(m, 4)}
        for K in (K_MAIN, K_SMALL):
            s = se(t_, r_, N_TEST, K)
            res[f"K={K}"] = {"SE": round(s, 4), **{f"power_noninferiority_if_true_delta={d}": round(float(norm.cdf((d + .05) / s - z(.95))), 3)
                                                    for d in (round(m, 3), 0.0, -0.02, -0.03)}}
        out["H3_and_wording_check"] = res
    for nm, (a, b, arm) in {"thinking_gain_difference_K2": ("qwen3-4b", "qwen3-4b", "ET"), "fp8_vs_bf16_K2": ("qwen3-14b-fp8", "qwen3-14b", "ET")}.items():
        M = diffs(acc, a, arm, b, "G" if a == b else arm)
        if M is None: continue
        m, t_, r_, _ = components(M); s = math.sqrt(2) * se(t_, r_, N_TEST, K_SMALL) if a == b else se(t_, r_, N_TEST, K_SMALL)
        out[nm] = {"SE": round(s, 4), "MDE_alpha05": round((z(.975) + z(.8)) * s, 4)}
    return out


def hanley_mcneil(A, n1, n0):
    q1, q2 = A / (2 - A), 2 * A * A / (1 + A)
    return math.sqrt((A * (1 - A) + (n1 - 1) * (q1 - A * A) + (n0 - 1) * (q2 - A * A)) / (n1 * n0))


def probe(root):
    import tooldag_probe as tp
    out = {}
    for tag in ("qwen3-0.6b", "qwen3-1.7b", "qwen3-4b", "qwen3-8b", "qwen3-14b", "qwen3-32b-fp8", "gemma-e2b", "gemma-e4b"):
        p = find(root, tag, "t07_seed1", "traces.jsonl")
        if not p: continue
        T = []
        for t in map(json.loads, opener(p)):
            issue, calls, _ = tp.calls_of(t["messages"])
            if len(calls) < 2: continue
            A, B, TR = tp.oracle(issue, calls); n = len(calls)
            srcs = {i for i, _ in B}
            match = sum(len([j for i2, j in B if i2 == i]) * len([j for j in range(i + 1, n) if (i, j) not in B and any((k, j) in B for k in range(j) if k != i)])
                        for i in srcs)
            T.append({"pairs": n * (n - 1) // 2, "pos": len(B), "tr": len(TR), "match": match, "units": len(srcs), "units_pos": sum(len([1 for i2, j in B if i2 == i]) for i in srcs)})
        if not T: continue
        r = {"eligible_trajectories_in_data": len(T), "note": "seed-1 trace file may be partial (Colab trace loss)"}
        for n in (300, 600, 1000):
            f = min(n, len(T)) / len(T) if n >= len(T) else n / len(T)
            tot = {k: sum(x[k] for x in T) * (n / len(T)) for k in T[0]}
            m_pairs = tot["pairs"] / n
            row = {"pairs": round(tot["pairs"]), "pos": round(tot["pos"]), "transitive_pos": round(tot["tr"]),
                   "matching_comparisons": round(tot["match"]), "PR6_source_units": round(tot["units"]), "PR6_pairs": round(tot["units_pos"])}
            for rho in (0.0, 0.1, 0.3):
                deff = math.sqrt(1 + (m_pairs - 1) * rho) * 1.1
                s = hanley_mcneil(0.6, max(tot["pos"], 1), max(tot["pairs"] - tot["pos"], 1)) * deff
                row[f"AUROC_SE_rho{rho}"] = round(s, 4)
                row[f"MDE_auroc_diff_holm9_rho{rho}"] = round((z(1 - .05 / 9 / 2) + z(.8)) * s, 4)   # D_pos / D_rel vs 0
            r[f"n={n}" + (" (more than available)" if n > len(T) else "")] = row
        out[tag] = r
    units = 150
    zh = z(1 - .05 / 27 / 2)
    out["PR6_MDE_standardised"] = {f"{u}_units": {"per_control_power_0.8": round((zh + z(.8)) / math.sqrt(u), 3),
                                                  "all_three_controls_joint_0.8": round((zh + z(.93)) / math.sqrt(u), 3)} for u in (150, 300, 600)}
    out["PR6_note"] = ("MDE in SDs of the per-task paired difference (treatment vs control), sign-flip test at Holm level 0.05/27; "
                       "the units are tasks with a usable source call, so the available units bound what can be chosen.")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--sc", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
    R = {"behaviour": behaviour(load_acc(a.sc)), "probe_and_causal": probe(a.sc)}
    json.dump(R, open(a.out + ".json", "w"), indent=1)
    print(json.dumps(R, indent=1)[:12000])

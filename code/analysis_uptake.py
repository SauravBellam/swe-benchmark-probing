"""Paper B additions (DESIGN_PAPER_B.md, Part 2b): why a shown answer is or is not used (U1), and the interface check of
the exposure-headroom account on Paper A's existing data (I1).
  recognition  U1: in episodes whose tools showed the gold, is a failure to submit it a recognition failure (the state
               at the response never registered it) or a selection failure (registered, not acted on)?
  interface    I1 (Paper A data, descriptive): the exposure / uptake split of SET - SG (shell harness, B9) next to
               ET - G (main harness), exposure in G vs SG, and ET - G on post-release tasks (B8): what the exposure-headroom
               account must also explain.
  selftest     planted recognition-failure and selection-failure worlds, and a synthetic headroom case (CPU, about a minute)
Reuses the tool-output probe of tooldag_probe (logistic, grouped CV by task, corrected resampled t-test) and the S1
decomposition of analysis_secondary, unchanged.
  python analysis_uptake.py recognition --npz P1_qwen3-4b.npz --graphs GRAPHS --out U1_qwen3-4b.json
  python analysis_uptake.py interface --results WORK/results --graphs WORK/graphs --out interface.json"""
import argparse, json, math, os, sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tooldag_probe as tp

FPR = 0.05        # "registered": the gold probe's out-of-fold score above the 95th percentile of non-gold responses of
                  # the same tool family, i.e. a 5% false-positive rate, fixed before the data


def _ns(H, rows):
    """namespace in the layout tooldag_probe.cv / estimate expect (one row per tool response)"""
    import numpy as np
    n = len(rows); c = list(zip(*rows)) if rows else [[] for _ in range(6)]
    return SimpleNamespace(H=np.array(H) if H else np.zeros((0, 1)), I=np.arange(n), J=np.arange(n), y=np.array(c[0], int),
                           P=np.array(c[1], float), g=np.array(c[2]), ti=np.array(c[3], int), i=np.array(c[4], int),
                           j=np.array(c[4], int), tool_i=np.array(c[5]), tool_j=np.array(c[5]), L=None)


def _load(npz):
    import numpy as np
    z = np.load(npz, allow_pickle=True)
    return z["XR"], json.loads(str(z["meta"]))["trajs"]


def _boot_diff(fn, groups, reps):
    """task-cluster percentile bootstrap CI and two-sided p of fn(selection)"""
    ci, p = tp.cluster_boot(lambda sel, cid: fn(sel), groups, reps, with_p=True)
    return ci, p


def _ok_fn(graphs):
    from analysis_behaviour import Graphs
    G = Graphs(graphs) if graphs else None
    return lambda t: t["ok"] if "ok" in t else tp.episode_correct(t, G)


# ------------------------------------------------------------------ U1 recognition vs selection
def recognition(npz, ok_fn, reps=2000):
    """Gold probe (state + surface, as H5a) fitted out of fold on every captured response; an exposed episode is
    'registered' if any of its gold-showing responses scores above the family threshold at FPR. Among exposed episodes:
    r_success = P(registered | correct), r_failure = P(registered | not correct). The same with the surface-only probe
    is the baseline. Estimands: r_failure (share of uptake failures that are selection failures), the gap
    r_success - r_failure (recognition explains failures if > 0), and the AUROC of the episode's best gold score for
    predicting success among exposed episodes."""
    import numpy as np
    XR, T = _load(npz); H, rows = [], []
    for ti, (x, t) in enumerate(zip(XR, T)):
        if t.get("gold_shown") is None: continue
        for q in range(t["n_calls"]):
            if not t["response_captured"][q]: continue
            H.append(x[q].astype("float32").mean(0))
            rows.append((int(t["gold_shown"][q]), tp.surface_features(t, q), t["instance_id"], ti, q, tp.TOOL_FAMILY.get(t["tools"][q], "G")))
    D = _ns(H, rows)
    if len(D.y) < 20 or len(set(D.y)) < 2 or len(set(D.g)) < 4: return {"error": "too few responses or one class", "n": int(len(D.y))}
    out = {"n_responses": int(len(D.y)), "n_gold_responses": int(D.y.sum())}
    for name, parts in (("state", "node+pos"), ("surface", "pos")):
        s = tp.cv(D, parts); reg = np.zeros(len(s), bool)
        for fam in set(D.tool_i):
            m = D.tool_i == fam; neg = s[m & (D.y == 0)]
            if len(neg) >= 10: reg[m] = s[m] > np.quantile(neg, 1 - FPR)
        ep = {}                                           # trajectory -> [any registered gold response, best gold score, task]
        for k in np.where(D.y == 1)[0]:
            e = ep.setdefault(int(D.ti[k]), [False, -np.inf, D.g[k]]); e[0] |= bool(reg[k]); e[1] = max(e[1], float(s[k]))
        tis = sorted(ep); ok = np.array([ok_fn(T[i]) for i in tis], dtype=object)
        keep = np.array([o is not None for o in ok]); tis = [i for i, k in zip(tis, keep) if k]; ok = ok[keep].astype(float)
        R = np.array([ep[i][0] for i in tis], float); S = np.array([ep[i][1] for i in tis]); grp = np.array([ep[i][2] for i in tis])
        rate = lambda sel, v: float(R[sel][ok[sel] == v].mean()) if (ok[sel] == v).any() else float("nan")
        r = {"n_exposed_episodes": len(tis), "n_correct": int(ok.sum()), "r_success": rate(slice(None), 1), "r_failure": rate(slice(None), 0)}
        r["gap"] = r["r_success"] - r["r_failure"]
        r["gap_ci"], r["gap_p"] = _boot_diff(lambda sel: rate(sel, 1) - rate(sel, 0), grp, reps)
        r["r_failure_ci"], _ = _boot_diff(lambda sel: rate(sel, 0), grp, reps)
        r["auroc_best_score_predicts_success"] = tp.auc(S, ok) if 0 < ok.sum() < len(ok) else None
        out[name] = r
    st, sf = out["state"], out["surface"]
    out["state_minus_surface_r_failure"] = st["r_failure"] - sf["r_failure"]
    out["reading"] = ("selection failures dominate (registered but not submitted)" if st["r_failure"] >= .5 and st["gap_ci"][0] <= 0 else
                      "recognition explains failures (not registered)" if st["gap_ci"][0] > 0 and st["r_failure"] < .5 else
                      "mixed: registration is lower in failures, but most failures were registered" if st["gap_ci"][0] > 0 else
                      "most failures were not registered, and success did not depend on registration")
    return out


# ------------------------------------------------------------------ I1 interface check on Paper A data
def interface(results, graphs, reps):
    import analysis_secondary as sec
    D = sec.load(results, graphs)
    main = D[(D.variant == "main") & ~D.think]
    out = {}
    for m in sorted(set(D[D.block == "B9"].model)):
        r = {"main_ET_minus_G": sec.s1_contrast(main[main.block.isin(["B1"])], m, "ET", "G", reps),
             "shell_SET_minus_SG": sec.s1_contrast(main[main.block == "B9"], m, "SET", "SG", reps)}
        for k, (blk, arm) in {"G": ("B1", "G"), "ET": ("B1", "ET"), "SG": ("B9", "SG"), "SET": ("B9", "SET")}.items():
            c = sec.arm_counts(main[main.block == blk], m, arm)
            if len(c): p, a_, b_ = sec.pab(c); r[f"exposure_{k}"], r[f"uptake_{k}"] = p, a_
        out[m] = r
    for m in sorted(set(D[D.block == "B8"].model)):
        out.setdefault(m, {})["post_release_ET_minus_G"] = sec.s1_contrast(D[D.block == "B8"], m, "ET", "G", reps)
    out["note"] = ("descriptive (Paper A test data, already analysed under amendment 1 S1/S3): exposure headroom predicts a small gain "
                   "where base exposure is high; a large shell gain at 32B with high base exposure would contradict a pure headroom account")
    return out


# ------------------------------------------------------------------ synthetic validation
def selftest():
    """Planted worlds through the real code path (npz files in the extraction layout): selection failure (the state
    registers gold in every exposed episode) and recognition failure (only in episodes that end correct); and the
    interface check on synthetic Paper A results."""
    import tempfile, numpy as np
    rng = np.random.default_rng(0); d = 32; tmp = tempfile.mkdtemp()
    def world(path, mode, arm="ET", n_traj=240):
        XR, T = [], []
        for k in range(n_traj):
            ok = bool(rng.random() < .5); n = 6; gold_q = int(rng.integers(0, n)); tools = list(rng.choice(["grep", "semantic_search", "graph_neighbors"], n))
            gold = [False] * n; gold[gold_q] = True
            v = rng.normal(0, 1, (n, 7, d)).astype("float32"); B = []
            for q in range(n):
                if mode == "selection" and gold[q]: v[q, :, 0] += 3
                if mode == "recognition" and gold[q] and ok: v[q, :, 0] += 3
                if q < n - 1 and rng.random() < .6: B.append([q, q + 1])
            XR.append(v.astype("float16"))
            T.append({"instance_id": f"r__t-{k % 60}", "arm": arm, "n_calls": n, "tools": tools, "issue": "fix the parser",
                      "outputs": ["pkg/a.py:12: def f(): pass"] * n, "response_captured": [True] * n, "gold_shown": gold,
                      "nodes_shown": [1] * n, "B": B, "ok": ok})
        np.savez_compressed(path, XR=np.array(XR, dtype=object), meta=json.dumps({"model": "synthetic", "trajs": T}))
        return path
    ok_fn = lambda t: t["ok"]
    sel = recognition(world(f"{tmp}/sel.npz", "selection"), ok_fn, 300)
    rec = recognition(world(f"{tmp}/rec.npz", "recognition"), ok_fn, 300)
    print("selection world:", json.dumps({k: sel["state"][k] for k in ("r_success", "r_failure", "gap_ci")}), sel["reading"])
    print("recognition world:", json.dumps({k: rec["state"][k] for k in ("r_success", "r_failure", "gap_ci")}), rec["reading"])
    assert sel["state"]["r_failure"] > .7 and sel["state"]["gap_ci"][0] <= 0 < sel["state"]["gap_ci"][1], sel["state"]
    assert rec["state"]["r_failure"] < .3 and rec["state"]["gap_ci"][0] > .4, rec["state"]
    assert sel["surface"]["r_failure"] < .3, "surface cues carry no gold signal in the synthetic worlds"
    # I1 end to end on synthetic Paper A results: a large model that already finds the gold with grep (exposure .8) but not
    # with the shell (.3); the tools raise exposure to .9 / .85 -> small main gain, large shell gain, both through exposure
    import random as _r, analysis_secondary as sec
    root = tempfile.mkdtemp(); rr = _r.Random(2)
    def write(block, arm, p_exp, p_up, tag="qwen3-32b-fp8"):
        dd = os.path.join(root, block, tag, sec.SEED1); os.makedirs(dd, exist_ok=True)
        with open(os.path.join(dd, "results.jsonl"), "a") as f:
            for k in range(200):
                ex = rr.random() < p_exp; ok = ex and rr.random() < p_up
                f.write(json.dumps({"instance_id": f"o__r-{k}", "arm": arm, "gold": ["a.py:f"], "gold_revealed": ["a.py:f"] if ex else [],
                                    "submitted": ["a.py:f"] if ok else ["a.py:z"], "steps": [{"tool": "grep"}], "func_acc10": float(ok), "n_steps": 1}) + "\n")
    write("B1", "G", .8, .5); write("B1", "ET", .9, .5); write("B9", "SG", .3, .5); write("B9", "SET", .85, .5); write("B8", "G", .5, .5); write("B8", "ET", .6, .5)
    I = interface(root, None, 300)["qwen3-32b-fp8"]
    print("interface:", json.dumps({k: round(I[k], 3) for k in ("exposure_G", "exposure_SG", "exposure_ET", "exposure_SET")}),
          "main exposure term", round(I["main_ET_minus_G"]["exposure"]["est"], 3), "shell exposure term", round(I["shell_SET_minus_SG"]["exposure"]["est"], 3))
    assert I["exposure_SG"] < I["exposure_G"] - .3 and I["shell_SET_minus_SG"]["exposure"]["est"] > I["main_ET_minus_G"]["exposure"]["est"] + .15, I
    assert abs(I["shell_SET_minus_SG"]["uptake"]["est"]) < .15 and "post_release_ET_minus_G" in I
    print("analysis_uptake selftest OK")


def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("recognition"); r.add_argument("--npz", required=True); r.add_argument("--graphs"); r.add_argument("--out", required=True)
    r.add_argument("--boot", type=int, default=2000)
    i = sp.add_parser("interface"); i.add_argument("--results", required=True); i.add_argument("--graphs", required=True); i.add_argument("--out", required=True)
    i.add_argument("--boot", type=int, default=2000)
    sp.add_parser("selftest")
    a = ap.parse_args()
    if a.cmd == "selftest": return selftest()
    res = recognition(a.npz, _ok_fn(a.graphs), a.boot) if a.cmd == "recognition" else interface(a.results, a.graphs, a.boot)
    json.dump(res, open(a.out, "w"), indent=1, default=float); print(json.dumps(res, default=float)[:3000])


if __name__ == "__main__":
    main()

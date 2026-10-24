"""Synthetic validation of the probe analysis (DESIGN 7.9). Trajectories with call texts (so rule-B labels, lexical
features and overlap-matched hard negatives are computed exactly as on real data) and planted call vectors:
  relational  a source carries its own key, a dependent carries its parents' keys
  node        per-call properties only ('my output is reused', 'I reuse something')
  null        noise
  overlap     the relational code, but for every pair sharing a string, including strings copied from the issue
              (rule B does not credit those): vectors track string overlap, not dependency
  lexical     null vectors; all information is in the texts
  python test/synth_tooldag.py OUT_DIR [--check]   (--check runs the analysis and asserts the expected pattern)"""
import argparse, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import tooldag_probe as tp

D_, N_TRAJ = 64, 160


def make(kind, path, seed=0):
    rng = np.random.default_rng(seed); u, v = rng.normal(size=D_), rng.normal(size=D_)
    X, XA, trajs = [], [], []
    for t in range(N_TRAJ):
        n = int(rng.integers(4, 9)); issue = [f"bug report {t}"]; outs = [[f"out{t}x{c}"] for c in range(n)]; args = [{} for _ in range(n)]
        planted, hardneg = set(), set()
        for j in range(1, n):
            for i in range(j):
                r = rng.random()
                if r < 0.2:                       # a dependency: a value printed by call i is an argument of call j
                    val = f"val{t}x{i}x{j}"; outs[i].append(val); args[j][f"a{len(args[j])}"] = val; planted.add((i, j))
                elif r < 0.35:                    # a hard negative: shared, but the value is also in the issue
                    val = f"iss{t}x{i}x{j}"; outs[i].append(val); args[j][f"a{len(args[j])}"] = val; issue.append(val); hardneg.add((i, j))
        issue_s = " ".join(issue); calls = [("grep" if c % 2 else "read_file", json.dumps(args[c]), " ".join(outs[c])) for c in range(n)]
        A, B, TR = tp.oracle(issue_s, calls)
        assert B == planted, (B, planted)
        rel = B | hardneg if kind == "overlap" else B
        key = rng.normal(size=(n, D_)); vec = np.zeros((n, 7, D_))
        for c in range(n):
            base = rng.normal(size=D_)
            if kind in ("relational", "overlap"):
                if any(i == c for i, j in rel): base += key[c]
                for i, j in rel:
                    if j == c: base += key[i]
            if kind == "node":
                if any(i == c for i, j in B): base += 0.8 * u
                if any(j == c for i, j in B): base += 0.8 * v
            vec[c] = base
        X.append(vec.astype("float16")); XA.append((vec + rng.normal(size=vec.shape)).astype("float16"))
        trajs.append({"instance_id": f"t{t % 80}", "arm": "T", "n_calls": n, "keep": list(range(n)), "tools": [c[0] for c in calls],
                      "A": sorted(A), "B": sorted(B), "TR": sorted(TR), "n_tok": 0, "token_agreement": 1.0, "replay": "exact",
                      "logprob_absdiff_mean": 0.0, "issue": issue_s, "args": [c[1] for c in calls], "outputs": [c[2] for c in calls]})
    np.savez_compressed(path, X=np.array(X, dtype=object), XA=np.array(XA, dtype=object),
                        meta=json.dumps({"model": kind, "layers": [0] * 7, "L": 7, "check": {}, "trajs": trajs}))


EXPECT = {   # (D_rel CI > 0, matching AUC CI > .5, D_lex CI > 0, overlap-matched AUROC CI > .5); None = not constrained
    "relational": (True, True, True, True),
    "node": (None, False, False, None),   # D_rel can pick up per-call conjunctions; the matching test must not
    "null": (False, False, False, False),
    "overlap": (True, True, None, False),
    "lexical": (False, False, False, False)}


def r3(x):
    if isinstance(x, float): return round(x, 3)
    if isinstance(x, list): return [r3(y) for y in x]
    if isinstance(x, dict): return {k: r3(y) for k, y in x.items()}
    return x


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--check", action="store_true")
    ap.add_argument("--perms", type=int, default=5); ap.add_argument("--boot", type=int, default=300)
    ap.add_argument("--reps", type=int, default=10)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    for k in EXPECT: make(k, os.path.join(a.out, f"syn_{k}.npz"))
    print("wrote", a.out)
    if a.check:
        bad = []
        for k, exp in EXPECT.items():
            r = tp.analyze_label(os.path.join(a.out, f"syn_{k}.npz"), "B", argparse.Namespace(perms=a.perms, boot=a.boot, reps=a.reps))
            got = (r["D_rel"]["ci"][0] > 0, r["matching_auc"]["ci"][0] > .5, r["D_lex"]["ci"][0] > 0, r["overlap_matched_auroc"]["ci"][0] > .5)
            row = {"D_rel": r["D_rel"], "matching": r["matching_auc"], "D_lex": r["D_lex"], "overlap_matched": r["overlap_matched_auroc"],
                   "lexical_baseline": r["auroc"]["pos+lex"], "primary": r["auroc"][tp.PRIMARY], "sk_v1": r["auroc"]["sk_v1_linear_concat"],
                   "within_traj_selectivity": r["within_traj_perm_primary"]["selectivity"], "hl_p": r["hewitt_liang_bil"]["p"],
                   "strat_tool": r["stratified_auroc_tool_pair"]["est"], "matching_same_tool": r["matching_auc_same_tool"]["est"]}
            print(k, json.dumps(r3(row)), flush=True)
            for name, e, g in zip(("D_rel", "matching", "D_lex", "overlap_matched"), exp, got):
                if e is not None and e != g: bad.append((k, name, e, g))
        assert not bad, f"synthetic check FAILED: {bad}"
        print("synthetic probe check OK")

"""Synthetic validation of graphrep's pair estimands (CPU). Trajectories of 10-16 entities with planted states and labels:
  relational  adjacency from latent positions (z_i . z_j > threshold); states carry z  -> D_rel > 0, structural partial correlation > 0
  node        adjacency from per-entity propensities only; states carry the propensity -> D_node > 0, D_rel ~ 0
  surface     adjacency equals the same-line covariate; states are noise              -> D_rel ~ 0, D_node ~ 0
  null        labels and states independent                                           -> D_rel ~ 0, D_node ~ 0
  python test/synth_graphrep.py [--reps 3] [--perms 3]"""
import argparse, json, math, os, sys
from types import SimpleNamespace
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import graphrep as gr

D_, N_TRAJ = 32, 120


def make(kind, seed=0):
    rng = np.random.default_rng(seed); W = rng.standard_normal((4, D_)); XE, trajs = [], []
    for t in range(N_TRAJ):
        n = int(rng.integers(10, 17)); z = rng.standard_normal((n, 4)); prop = rng.standard_normal(n)
        y = np.zeros((n, n), int); dist = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                if kind == "relational": y[i, j] = int(z[i] @ z[j] > 1.0)
                elif kind == "node": y[i, j] = int(rng.random() < 1 / (1 + math.exp(-(prop[i] + prop[j] - 1.5))))
                else: y[i, j] = int(rng.random() < .2)
                y[j, i] = y[i, j]; dist[i, j] = dist[j, i] = min(5, round(float(np.linalg.norm(z[i] - z[j]))))
        sl = y.copy() if kind == "surface" else (rng.random((n, n)) < .1).astype(int); sl = np.triu(sl, 1); sl = sl + sl.T
        if kind == "relational": H = z @ W
        elif kind == "node": H = np.outer(prop, W[0])
        else: H = np.zeros((n, D_))
        H = H + rng.standard_normal((n, D_)) * .5
        XE.append(np.repeat(H[:, None, :], 7, 1).astype("float16"))
        trajs.append({"instance_id": f"task{t // 2}", "arm": "ET", "ents": [f"m{t}.py:e{i}" for i in range(n)], "kinds": ["function"] * n,
                      "n_mentions": [1] * n, "last_pos": list(range(0, 10 * n, 10)), "co_msg": [[0] * n for _ in range(n)], "same_line": sl.tolist(),
                      "lab": {"adj_nc": y.tolist(), "adj_all": y.tolist(), "shown_adj": [[0] * n for _ in range(n)], "dist": dist.tolist()}})
    return {"XE": np.array(XE, dtype=object)}, {"model": "synthetic", "trajs": trajs}


sg_make = make
EXPECT = {"relational": (True, None), "node": (False, True), "surface": (False, False), "null": (False, False)}   # (D_rel > 0, D_node > 0)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--reps", type=int, default=3); ap.add_argument("--perms", type=int, default=3)
    a = ap.parse_args(); args = SimpleNamespace(reps=a.reps, perms=a.perms, boot=300, struct_epochs=200); bad = []
    for kind, (erel, enode) in EXPECT.items():
        z, M = make(kind); D = gr.pairs(z, M, "adj_nc"); r = gr.rel_estimands(D, args, full=kind == "relational")
        got_rel, got_node = r["D_rel"]["ci"][0] > 0, r["D_node"]["ci"][0] > 0
        line = {"D_rel": [round(r["D_rel"]["est"], 3)] + [round(c, 3) for c in r["D_rel"]["ci"]], "D_node": [round(r["D_node"]["est"], 3)] + [round(c, 3) for c in r["D_node"]["ci"]],
                "auroc": {k: round(v, 3) for k, v in r["auroc"].items()}}
        if kind == "relational":
            line["selectivity_iso"] = r["isomorphic_relabelling_control"]["selectivity"]
            s = gr.struct_estimands(D, args); line["struct_partial"] = [round(s["DSpr_partial"]["est"], 3)] + [round(c, 3) for c in s["DSpr_partial"]["ci"]]
            if not s["DSpr_partial"]["ci"][0] > 0: bad.append((kind, "struct_partial"))
        if kind == "null":
            for sd_ in (0, 1, 2):   # calibration: three independent null data sets must not give a positive partial correlation
                zn, Mn = sg_make("null", sd_); sn = gr.struct_estimands(gr.pairs(zn, Mn, "adj_nc"), args)
                line.setdefault("struct_partial_null", []).append([round(sn["DSpr_partial"]["est"], 3)] + [round(c, 3) for c in sn["DSpr_partial"]["ci"]])
                if sn["DSpr_partial"]["ci"][0] > 0: bad.append((kind, "struct_partial_on_null", sd_))
        print(kind, json.dumps(line), flush=True)
        if erel is not None and got_rel != erel: bad.append((kind, "D_rel", got_rel))
        if enode is not None and got_node != enode: bad.append((kind, "D_node", got_node))
    assert not bad, f"synthetic graphrep check FAILED: {bad}"
    print("synthetic graphrep check OK")

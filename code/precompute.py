"""Paper 2 roadmap: precompute the per-task code graphs once (CPU), so GPU sessions load them instead of rebuilding.

hd.build_graph takes 11-21 s for django/sympy snapshots and runs under the GIL inside loc_agent's worker threads, i.e.
~1.5 h of serial CPU per 500-task sweep. A pickled graph is ~1 MB gzipped and loads in ~0.2 s.

  python precompute.py graphs --data verified.parquet --repos REPOS --out GRAPH_DIR [--workers 8]
    -> GRAPH_DIR/<instance_id>.pkl.gz = gzip(pickle(hd.build_graph(files)))   (loc_agent.py --graph-cache GRAPH_DIR)
"""
import argparse, gzip, os, pickle, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hop_depth as hd


def one(job):
    iid, repo_dir, commit, out = job
    p = os.path.join(out, iid + ".pkl.gz")
    if os.path.exists(p): return iid, "exists"
    try:
        g = hd.build_graph(hd.load_files(repo_dir, commit))
    except Exception as e:
        return iid, f"ERROR {type(e).__name__}: {e}"[:200]
    with open(p + ".tmp", "wb") as f: f.write(gzip.compress(pickle.dumps(g, protocol=5), 3))
    os.replace(p + ".tmp", p)
    return iid, "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["graphs"]); ap.add_argument("--data"); ap.add_argument("--repos"); ap.add_argument("--out")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    import pandas as pd, multiprocessing as mp, warnings
    warnings.filterwarnings("ignore")
    os.makedirs(a.out, exist_ok=True)
    jobs = [(r["instance_id"], os.path.join(a.repos, r["repo"].replace("/", "__")), r["base_commit"], a.out)
            for r in pd.read_parquet(a.data).to_dict("records")]
    bad = []
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for k, (iid, st) in enumerate(pool.imap_unordered(one, jobs), 1):
            if st.startswith("ERROR"): bad.append((iid, st)); print(iid, st, flush=True)
            if k % 25 == 0: print(f"[{k}/{len(jobs)}] graphs", flush=True)
    j = jobs[0]   # spot check: the cached graph equals a fresh build
    g = pickle.loads(gzip.decompress(open(os.path.join(a.out, j[0] + ".pkl.gz"), "rb").read()))
    f = hd.build_graph(hd.load_files(j[1], j[2]))
    assert g[0] == f[0] and g[1] == f[1] and g[3] == f[3], "cached graph differs from a fresh build"
    print(f"graphs: {len(jobs) - len(bad)}/{len(jobs)} cached in {a.out}; spot check OK; errors: {bad}")
    if bad: sys.exit(1)


if __name__ == "__main__":
    main()

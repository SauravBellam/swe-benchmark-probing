"""Data sets (DESIGN 2): the development set (SWE-bench Verified) and the held-out test set (500 SWE-bench test tasks
outside Verified, stratified by repository).

fetch     download both parquet files at pinned revisions
draw      the test-set draw: per repository (alphabetical), a full random order of its instance ids (sorted first) from one
          random.Random(20261024); quotas by largest-remainder rounding of 500 x the repository's population share.
          Writes the ordered candidate lists; the first `quota` of each list form the draw.
finalize  eligibility: a drawn task without a function-level gold target (after graph construction) is replaced by the
          next candidate of the same repository; replacements are logged. Writes test.parquet and test_ids.txt.
  python testset.py fetch --out DATA
  python testset.py draw --data DATA --out DATA
  python testset.py finalize --data DATA --repos REPOS [--graphs GRAPHS] --out DATA
  python testset.py selftest"""
import argparse, gzip, json, os, pickle, random, shutil, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
REV = {"princeton-nlp/SWE-bench": "e48e2bd1e9fecd5bbd641e9414ac59da9f2e69f6",          # revision checked 2026-10-24; pinned at the freeze
       "princeton-nlp/SWE-bench_Verified": "c104f840cc67f8b6eec6f759ebc8b2693d585d4a"}
SEED, N_TEST, N_EXT = 20261024, 500, 750   # main test set; H3 extension (power analysis: H3 needs ~1,250 tasks)


def fetch(a):
    from huggingface_hub import hf_hub_download
    os.makedirs(a.out, exist_ok=True)
    for repo, name in (("princeton-nlp/SWE-bench", "swebench_test.parquet"), ("princeton-nlp/SWE-bench_Verified", "verified.parquet")):
        p = hf_hub_download(repo, "data/test-00000-of-00001.parquet", repo_type="dataset", revision=REV[repo])
        shutil.copy(p, os.path.join(a.out, name))
        print(repo, REV[repo], "->", os.path.join(a.out, name))


def quotas(pop, n):
    """largest-remainder rounding of n x share; ties broken by repository name"""
    tot = sum(pop.values()); raw = {r: n * c / tot for r, c in pop.items()}
    q = {r: int(v) for r, v in raw.items()}
    for r in sorted(raw, key=lambda r: (-(raw[r] - q[r]), r))[: n - sum(q.values())]: q[r] += 1
    return q


def candidates(ids_by_repo, seed=SEED):
    rng = random.Random(seed)
    return {r: rng.sample(sorted(ids), len(ids)) for r, ids in sorted(ids_by_repo.items())}


def draw(a):
    import pandas as pd
    full = pd.read_parquet(os.path.join(a.data, "swebench_test.parquet")); ver = set(pd.read_parquet(os.path.join(a.data, "verified.parquet")).instance_id)
    pop = full[~full.instance_id.isin(ver)]
    by = {r: list(g.instance_id) for r, g in pop.groupby("repo")}
    pop_n = {r: len(v) for r, v in by.items()}
    q = quotas(pop_n, N_TEST); q_all = quotas(pop_n, N_TEST + N_EXT)
    q_ext = {r: max(0, q_all[r] - q[r]) for r in q}   # the extension continues each repository's order after the main draw
    json.dump({"seed": SEED, "population": pop_n, "quotas": q, "quotas_extension": q_ext, "candidates": candidates(by),
               "revisions": REV}, open(os.path.join(a.out, "test_draw.json"), "w"), indent=1)
    print(f"population {len(pop)} tasks in {len(by)} repositories; quotas {q} (sum {sum(q.values())}); extension sum {sum(q_ext.values())}")


def eligible(inst, repos, graphs):
    import hop_depth as hd
    g = None
    if graphs and os.path.exists(os.path.join(graphs, inst["instance_id"] + ".pkl.gz")):
        g = pickle.loads(gzip.decompress(open(os.path.join(graphs, inst["instance_id"] + ".pkl.gz"), "rb").read()))
    if g is None: g = hd.build_graph(hd.load_files(os.path.join(repos, inst["repo"].replace("/", "__")), inst["base_commit"]))
    nodes, _, _, spans = g
    return any(":" in t for t in hd.patch_targets(inst["patch"], nodes, spans))


def finalize(a):
    import pandas as pd
    D = json.load(open(os.path.join(a.data, "test_draw.json")))
    full = pd.read_parquet(os.path.join(a.data, "swebench_test.parquet")).set_index("instance_id")
    keep, ext, log = [], [], []
    for repo, cand in D["candidates"].items():   # walk each repository's order: main quota first, then the extension quota
        need, need_ext, it = D["quotas"][repo], D["quotas_extension"][repo], iter(cand)
        for target, n_ in ((keep, need), (ext, need_ext)):
            k = 0
            while k < n_:
                iid = next(it, None)
                if iid is None: log.append({"repo": repo, "shortfall": n_ - k, "set": "main" if target is keep else "extension"}); break
                if eligible({**full.loc[iid].to_dict(), "instance_id": iid}, a.repos, a.graphs): target.append(iid); k += 1
                else: log.append({"repo": repo, "replaced": iid, "reason": "no function-level gold target"})
    for name, ids in (("test", keep), ("test_ext", ext)):
        full.loc[sorted(ids)].reset_index().to_parquet(os.path.join(a.out, f"{name}.parquet"))
        open(os.path.join(a.out, f"{name}_ids.txt"), "w").write("\n".join(sorted(ids)) + "\n")
    json.dump(log, open(os.path.join(a.out, "test_replacements.json"), "w"), indent=1)
    print(f"test set: {len(keep)} tasks; H3 extension: {len(ext)} tasks; {len(log)} replacements/shortfalls -> {a.out}")


def selftest():
    pop = {"django": 619, "sympy": 311, "scikit-learn": 197, "matplotlib": 150, "sphinx": 143, "pytest": 100, "xarray": 88,
           "astropy": 73, "pylint": 47, "requests": 36, "seaborn": 20, "flask": 10}
    q = quotas(pop, 500)
    assert sum(q.values()) == 500 and q["django"] == 172 and q["flask"] == 3, q
    qa = quotas(pop, 1250); assert sum(qa.values()) == 1250 and all(qa[r] >= q[r] and qa[r] <= pop[r] for r in pop), qa
    c1 = candidates({"r": [f"i{k}" for k in range(10)], "s": ["a", "b"]}); c2 = candidates({"s": ["b", "a"], "r": [f"i{k}" for k in range(9, -1, -1)]})
    assert c1 == c2 and sorted(c1["r"]) == sorted(f"i{k}" for k in range(10)), "draw must not depend on input order"
    print("testset selftest OK", q)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("fetch"); p.add_argument("--out", required=True)
    p = sp.add_parser("draw"); p.add_argument("--data", required=True); p.add_argument("--out", required=True)
    p = sp.add_parser("finalize"); p.add_argument("--data", required=True); p.add_argument("--repos", required=True)
    p.add_argument("--graphs"); p.add_argument("--out", required=True)
    sp.add_parser("selftest")
    a = ap.parse_args()
    {"fetch": fetch, "draw": draw, "finalize": finalize, "selftest": lambda _: selftest()}[a.cmd](a)

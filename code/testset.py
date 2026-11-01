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
  python testset.py selftest

Post-release tasks (DESIGN 6.6 S2, block B8): GitHub PRs merged 2026-06-01..2026-10-31 in SWE-bench-Live's Python repositories.
post-repos    SWE-bench-Live repositories at a pinned revision, minus the 12 SWE-bench ones -> DATA/postrelease_repos.txt
post-collect  PRs with exactly one closing issue opened in the window, not by a bot; gold patch = non-test .py files
              -> DATA/postrelease_pool.parquet, postrelease_collect_log.json   (needs GITHUB_TOKEN)
post-draw     eligibility (a function-level gold target; only the patched files are parsed, which gives the same targets
              as the full graph), per repository a random.Random(20261101) order of the eligible ids, at most 10 kept,
              then at most 300 overall -> DATA/postrelease.parquet, postrelease_ids.txt, postrelease_draw_log.json
  python testset.py post-repos --out DATA
  python testset.py post-collect --data DATA --out DATA
  python testset.py post-draw --data DATA --out DATA"""
import argparse, gzip, json, os, pickle, random, re, shutil, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
REV = {"princeton-nlp/SWE-bench": "e48e2bd1e9fecd5bbd641e9414ac59da9f2e69f6",          # revision checked 2026-10-24; pinned at the freeze
       "princeton-nlp/SWE-bench_Verified": "c104f840cc67f8b6eec6f759ebc8b2693d585d4a"}
SEED, N_TEST, N_EXT = 20261024, 500, 750   # main test set; H3 extension (power analysis: H3 needs ~1,250 tasks)
LIVE, LIVE_REV = "SWE-bench-Live/SWE-bench-Live", "b51a86422e10cfd403beb4773e5a2947953e36ec"   # checked 2026-11-01
SWEBENCH_REPOS = {"astropy/astropy", "django/django", "pallets/flask", "matplotlib/matplotlib", "pydata/xarray",
                  "pylint-dev/pylint", "psf/requests", "pytest-dev/pytest", "scikit-learn/scikit-learn", "mwaskom/seaborn",
                  "sphinx-doc/sphinx", "sympy/sympy"}
POST_FROM, POST_TO = "2026-06-01T00:00:00Z", "2026-10-31T23:59:59Z"   # newest model (Gemma 4 12B) on the Hub 2026-05-23
POST_SEED, POST_CAP, POST_N = 20261101, 10, 300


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


# ---------------------------------------------------------------- post-release tasks (S2, B8)
def is_test_path(path):
    parts = path.split("/"); base = parts[-1]
    return bool({"test", "tests"} & set(parts[:-1])) or base.startswith("test_") or base.endswith("_test.py") or base == "conftest.py"


def non_test_py(diff):
    """unified git diff -> the blocks of non-test .py files (the gold patch; SWE-bench splits patch / test_patch alike)"""
    blocks, cur = [], []
    for ln in diff.splitlines(keepends=True):
        if ln.startswith("diff --git ") and cur: blocks.append(cur); cur = []
        cur.append(ln)
    if cur: blocks.append(cur)
    keep = []
    for b in blocks:
        m = re.match(r"diff --git a/(.*) b/(.*)", b[0].rstrip("\n"))
        if m and m.group(1).endswith(".py") and not is_test_path(m.group(1)) and not is_test_path(m.group(2)): keep += b
    return "".join(keep)


def post_repos(a):
    from huggingface_hub import HfApi, hf_hub_download
    import pandas as pd
    files = [f for f in HfApi().list_repo_files(LIVE, repo_type="dataset", revision=LIVE_REV) if f.endswith(".parquet")]
    repos = set()
    for f in files: repos |= set(pd.read_parquet(hf_hub_download(LIVE, f, repo_type="dataset", revision=LIVE_REV), columns=["repo"]).repo)
    keep = sorted(repos - SWEBENCH_REPOS)
    os.makedirs(a.out, exist_ok=True)
    open(os.path.join(a.out, "postrelease_repos.txt"), "w").write("\n".join(keep) + "\n")
    print(f"{LIVE}@{LIVE_REV}: {len(repos)} repositories in {len(files)} files; {len(keep)} after removing SWE-bench's")


def gh(url, query=None, variables=None, accept="application/json"):
    import urllib.request, time
    for k in range(6):
        body = json.dumps({"query": query, "variables": variables}).encode() if query else None
        req = urllib.request.Request(url, data=body, headers={"Authorization": "bearer " + os.environ["GITHUB_TOKEN"], "Accept": accept})
        try:
            with urllib.request.urlopen(req, timeout=60) as r: out = r.read().decode("utf-8", "replace")
            if query:
                d = json.loads(out)
                if "errors" in d and not d.get("data"): raise RuntimeError(d["errors"])
                return d["data"]
            return out
        except Exception as e:
            if k == 5 or getattr(e, "code", None) in (404, 406, 410, 422): raise   # retrying cannot help (406: diff too large)
            print(f"retry {k + 1} {url}: {str(e)[:120]}", flush=True); time.sleep(20 * (k + 1))


SEARCH = """query($q:String!,$after:String){search(query:$q,type:ISSUE,first:50,after:$after){issueCount pageInfo{hasNextPage endCursor}
nodes{... on PullRequest{number mergedAt baseRefName baseRefOid repository{defaultBranchRef{name}}
closingIssuesReferences(first:3){totalCount nodes{number createdAt title body author{__typename login}}}}}}}"""


def windows(lo, hi, count):
    """[lo, hi] (dates) split in halves until count(window) <= 1,000, GitHub search's result cap"""
    import datetime as dt
    if count(lo, hi) <= 1000: return [(lo, hi)]
    a, b = dt.date.fromisoformat(lo), dt.date.fromisoformat(hi)
    if a == b: raise SystemExit(f"{lo}: more than 1,000 results on one day")
    m = a + (b - a) // 2
    return windows(lo, m.isoformat(), count) + windows((m + dt.timedelta(days=1)).isoformat(), hi, count)


def is_bot(author):
    return bool(author) and (author.get("__typename") == "Bot" or author.get("login", "").endswith("[bot]"))


def pr_filter(pr):
    """-> reason the PR is excluded, or None"""
    if not (POST_FROM <= (pr.get("mergedAt") or "") <= POST_TO): return "merged outside the window"
    if pr["baseRefName"] != ((pr["repository"].get("defaultBranchRef") or {}).get("name")): return "not into the default branch"
    if pr["closingIssuesReferences"]["totalCount"] != 1: return "not exactly one closing issue"
    iss = pr["closingIssuesReferences"]["nodes"][0]
    if iss["createdAt"] < POST_FROM: return "issue opened before the window"
    if is_bot(iss.get("author")): return "issue opened by a bot"
    return None


def post_collect(a):
    import pandas as pd, collections
    repos = open(os.path.join(a.data, "postrelease_repos.txt")).read().split()
    rows, log = [], collections.Counter()
    for r in repos:
        q = lambda lo, hi: f"repo:{r} is:pr is:merged merged:{lo}..{hi}"
        count = lambda lo, hi: gh("https://api.github.com/graphql", SEARCH, {"q": q(lo, hi), "after": None})["search"]["issueCount"]
        for lo, hi in windows(POST_FROM[:10], POST_TO[:10], count):
            after = None
            while True:
                d = gh("https://api.github.com/graphql", SEARCH, {"q": q(lo, hi), "after": after})["search"]
                for pr in d["nodes"]:
                    if not pr: continue
                    log["merged PRs"] += 1
                    why = pr_filter(pr)
                    if why: log[why] += 1; continue
                    iss = pr["closingIssuesReferences"]["nodes"][0]
                    try: patch = non_test_py(gh(f"https://api.github.com/repos/{r}/pulls/{pr['number']}", accept="application/vnd.github.diff"))
                    except Exception as e:
                        if getattr(e, "code", None) != 406: raise
                        log["diff too large for the GitHub API"] += 1; continue
                    if not patch: log["no non-test .py change"] += 1; continue
                    rows.append({"repo": r, "instance_id": f"{r.replace('/', '__')}-{pr['number']}", "pull_number": pr["number"],
                                 "issue_number": iss["number"], "base_commit": pr["baseRefOid"], "patch": patch,
                                 "problem_statement": iss["title"] + "\n" + (iss["body"] or ""), "created_at": iss["createdAt"],
                                 "merged_at": pr["mergedAt"]})
                if not d["pageInfo"]["hasNextPage"]: break
                after = d["pageInfo"]["endCursor"]
        print(f"{r}: {len(rows)} candidates so far", flush=True)
    log["candidates"] = len(rows)
    pd.DataFrame(rows).drop_duplicates("instance_id").to_parquet(os.path.join(a.out, "postrelease_pool.parquet"))
    json.dump({"window": [POST_FROM, POST_TO], "repositories": len(repos), "counts": dict(log)},
              open(os.path.join(a.out, "postrelease_collect_log.json"), "w"), indent=1)
    print(dict(log))


def patched_files(repo, commit, patch):
    """{path: source at commit} for the old-side .py files of the patch (raw.githubusercontent; no clone needed)"""
    import urllib.request
    out = {}
    for path in sorted(set(re.findall(r"^--- a/(\S+\.py)$", patch, re.M))):
        with urllib.request.urlopen(f"https://raw.githubusercontent.com/{repo}/{commit}/{path}", timeout=60) as r:
            out[path] = r.read().decode("utf-8", "replace")
    return out


def post_eligible(inst):
    import hop_depth as hd
    nodes, _, _, spans = hd.build_graph(patched_files(inst["repo"], inst["base_commit"], inst["patch"]))
    return any(":" in t for t in hd.patch_targets(inst["patch"], nodes, spans))


def post_select(eligible_by_repo, seed=POST_SEED, cap=POST_CAP, n=POST_N):
    rng = random.Random(seed)
    pool = [i for r, ids in sorted(eligible_by_repo.items()) for i in rng.sample(sorted(ids), len(ids))[:cap]]
    return sorted(rng.sample(pool, n) if len(pool) > n else pool)


def post_draw(a):
    import pandas as pd
    pool = pd.read_parquet(os.path.join(a.data, "postrelease_pool.parquet"))
    by, log = {}, []
    for inst in pool.to_dict("records"):
        try: ok = post_eligible(inst)
        except Exception as e: ok = False; log.append({"instance_id": inst["instance_id"], "error": str(e)[:200]})
        if ok: by.setdefault(inst["repo"], []).append(inst["instance_id"])
        else: log.append({"instance_id": inst["instance_id"], "excluded": "no function-level gold target"})
    ids = post_select(by)
    pool.set_index("instance_id").loc[ids].reset_index().to_parquet(os.path.join(a.out, "postrelease.parquet"))
    open(os.path.join(a.out, "postrelease_ids.txt"), "w").write("\n".join(ids) + "\n")
    json.dump({"seed": POST_SEED, "cap": POST_CAP, "n": POST_N, "pool": len(pool), "eligible": sum(map(len, by.values())),
               "eligible_by_repo": {r: len(v) for r, v in sorted(by.items())}, "drawn": len(ids), "excluded": log},
              open(os.path.join(a.out, "postrelease_draw_log.json"), "w"), indent=1)
    print(f"post-release: pool {len(pool)}, eligible {sum(map(len, by.values()))} in {len(by)} repositories, drawn {len(ids)}")


def selftest():
    pop = {"django": 619, "sympy": 311, "scikit-learn": 197, "matplotlib": 150, "sphinx": 143, "pytest": 100, "xarray": 88,
           "astropy": 73, "pylint": 47, "requests": 36, "seaborn": 20, "flask": 10}
    q = quotas(pop, 500)
    assert sum(q.values()) == 500 and q["django"] == 172 and q["flask"] == 3, q
    qa = quotas(pop, 1250); assert sum(qa.values()) == 1250 and all(qa[r] >= q[r] and qa[r] <= pop[r] for r in pop), qa
    c1 = candidates({"r": [f"i{k}" for k in range(10)], "s": ["a", "b"]}); c2 = candidates({"s": ["b", "a"], "r": [f"i{k}" for k in range(9, -1, -1)]})
    assert c1 == c2 and sorted(c1["r"]) == sorted(f"i{k}" for k in range(10)), "draw must not depend on input order"
    assert is_test_path("pkg/tests/x.py") and is_test_path("test_a.py") and is_test_path("a/b_test.py") and is_test_path("conftest.py")
    assert not is_test_path("pkg/testing.py") and not is_test_path("pkg/contest.py")
    d = ("diff --git a/pkg/a.py b/pkg/a.py\n--- a/pkg/a.py\n+++ b/pkg/a.py\n@@ -1 +1 @@\n-x\n+y\n"
         "diff --git a/tests/t.py b/tests/t.py\n--- a/tests/t.py\n+++ b/tests/t.py\n@@ -1 +1 @@\n-x\n+y\n"
         "diff --git a/README.md b/README.md\n--- a/README.md\n+++ b/README.md\n@@ -1 +1 @@\n-x\n+y\n")
    g = non_test_py(d); assert g.startswith("diff --git a/pkg/a.py") and "tests/t.py" not in g and "README" not in g, g
    pr = {"mergedAt": "2026-07-02T00:00:00Z", "baseRefName": "main", "repository": {"defaultBranchRef": {"name": "main"}},
          "closingIssuesReferences": {"totalCount": 1, "nodes": [{"createdAt": "2026-06-05T00:00:00Z", "author": {"__typename": "User", "login": "u"}}]}}
    assert pr_filter(pr) is None
    assert pr_filter({**pr, "mergedAt": "2026-05-31T23:59:59Z"}) == "merged outside the window"
    assert pr_filter({**pr, "baseRefName": "dev"}) == "not into the default branch"
    bot = {"totalCount": 1, "nodes": [{"createdAt": "2026-06-05T00:00:00Z", "author": {"__typename": "Bot", "login": "x[bot]"}}]}
    assert pr_filter({**pr, "closingIssuesReferences": bot}) == "issue opened by a bot"
    old = {"totalCount": 1, "nodes": [{"createdAt": "2026-05-30T00:00:00Z", "author": None}]}
    assert pr_filter({**pr, "closingIssuesReferences": old}) == "issue opened before the window"
    by = {f"r{k}": [f"r{k}-{j}" for j in range(k * 3)] for k in range(1, 40)}
    s1 = post_select(by); s2 = post_select({r: v[::-1] for r, v in reversed(list(by.items()))})
    assert s1 == s2 and len(s1) == POST_N and all(sum(i.startswith(r + "-") for i in s1) <= POST_CAP for r in by), "post draw"
    assert len(post_select({"a": ["a-1", "a-2"]})) == 2
    w = windows("2026-06-01", "2026-10-31", lambda lo, hi: 2500 if (lo, hi) == ("2026-06-01", "2026-10-31") else 900)
    assert w[0][0] == "2026-06-01" and w[-1][1] == "2026-10-31" and len(w) == 2, w
    print("testset selftest OK", q)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("fetch"); p.add_argument("--out", required=True)
    p = sp.add_parser("draw"); p.add_argument("--data", required=True); p.add_argument("--out", required=True)
    p = sp.add_parser("finalize"); p.add_argument("--data", required=True); p.add_argument("--repos", required=True)
    p.add_argument("--graphs"); p.add_argument("--out", required=True)
    sp.add_parser("selftest")
    p = sp.add_parser("post-repos"); p.add_argument("--out", required=True)
    for c in ("post-collect", "post-draw"): p = sp.add_parser(c); p.add_argument("--data", required=True); p.add_argument("--out", required=True)
    a = ap.parse_args()
    {"fetch": fetch, "draw": draw, "finalize": finalize, "selftest": lambda _: selftest(), "post-repos": post_repos,
     "post-collect": post_collect, "post-draw": post_draw}[a.cmd](a)

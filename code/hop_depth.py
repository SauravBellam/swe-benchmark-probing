"""Bucket SWE-bench Verified by code-graph hop depth between issue-mentioned code and the gold-patched code.

Graph (LocAgent-style, 2503.09089 §3.1): file / class / function nodes; contain, import, invoke and inherit edges,
treated as undirected. Difficulty (LocAgent App. C.1.2): shortest hop from each entity mentioned in the issue to the
nearest patched entity. LocAgent extracted mentions with GPT-4o; here extraction is deterministic (see mentions()).

  python hop_depth.py --selftest
  python hop_depth.py --repos ~/gc/paper2/repos --out ~/gc/paper2/hop_depth [--limit N] [--workers 12]
"""
import argparse, ast, collections, csv, json, os, re, subprocess, sys
from multiprocessing import Pool

EDGE_SETS = {"contain": {"contain"}, "c+import": {"contain", "import"}, "c+invoke": {"contain", "invoke"},
             "c+inherit": {"contain", "inherit"}, "all": {"contain", "import", "invoke", "inherit"}}
MAX_CANDIDATES = 5   # ponytail: name-based call/base resolution, ambiguous names (>5 defs) dropped; PyCG/jedi if precision matters
MAX_MENTION_DEFS = 20  # a mentioned name matching more defs than this is too generic to count


def module_of(path):
    p = path[:-3].replace("/", ".")
    return p[:-9] if p.endswith(".__init__") else p


def build_graph(files):
    """files: {path: source}. Returns nodes {id: (kind, short, path, start, end)}, edges [(a, b, type)]."""
    nodes, edges, by_name, spans = {}, [], collections.defaultdict(list), collections.defaultdict(list)
    pending_calls, pending_bases, imports, from_imports = [], [], [], collections.defaultdict(dict)
    mod2file = {module_of(p): p for p in files}
    for path, src in files.items():
        nodes[path] = ("file", os.path.basename(path)[:-3], path, 1, 10**9)
        try:
            tree = ast.parse(src)
        except (SyntaxError, ValueError):
            continue
        local = from_imports[path]  # names bound in this file by from-imports: name -> module

        def walk(body, parent, prefix, cls):
            for n in body:
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    q = f"{prefix}.{n.name}" if prefix else n.name
                    nid = f"{path}:{q}"
                    start = min([n.lineno] + [d.lineno for d in n.decorator_list])
                    kind = "class" if isinstance(n, ast.ClassDef) else "function"
                    nodes[nid] = (kind, n.name, path, start, n.end_lineno)
                    by_name[n.name].append(nid); spans[path].append((start, n.end_lineno, nid))
                    edges.append((parent, nid, "contain"))
                    if kind == "class":
                        for b in n.bases:
                            name = b.id if isinstance(b, ast.Name) else b.attr if isinstance(b, ast.Attribute) else None
                            if name: pending_bases.append((nid, name, path))
                        walk(n.body, nid, q, nid)
                    else:
                        for c in ast.walk(n):
                            if isinstance(c, ast.Call):
                                f = c.func
                                if isinstance(f, ast.Name): pending_calls.append((nid, f.id, path, None))
                                elif isinstance(f, ast.Attribute):
                                    self_call = isinstance(f.value, ast.Name) and f.value.id in ("self", "cls")
                                    pending_calls.append((nid, f.attr, path, cls if self_call else None))
                        walk(n.body, nid, q, cls)
                elif isinstance(n, (ast.If, ast.Try, ast.With, ast.For, ast.While)):
                    walk([x for f in ("body", "orelse", "finalbody") for x in getattr(n, f, [])] +
                         [x for h in getattr(n, "handlers", []) for x in h.body], parent, prefix, cls)
        walk(tree.body, path, "", None)
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                for a in n.names: imports.append((path, a.name))
            elif isinstance(n, ast.ImportFrom) and n.module and n.level == 0:
                imports.append((path, n.module))
                for a in n.names:
                    imports.append((path, f"{n.module}.{a.name}")); local[a.asname or a.name] = n.module
            elif isinstance(n, ast.ImportFrom) and n.level:
                pkg = module_of(path).split(".")[: None if path.endswith("__init__.py") else -1]
                m = ".".join(pkg[: len(pkg) - n.level + 1] + ([n.module] if n.module else []))
                imports.append((path, m))
                for a in n.names:
                    imports.append((path, f"{m}.{a.name}")); local[a.asname or a.name] = m

    for src_file, mod in imports:
        while mod and mod not in mod2file: mod = mod.rpartition(".")[0]
        if mod and mod2file[mod] != src_file: edges.append((src_file, mod2file[mod], "import"))

    def resolve(name, path, cls):
        cands = by_name.get(name, [])
        if cls:  # self.x() -> method of the same class first
            own = [c for c in cands if c.startswith(cls + ".")]
            if own: return own
        same = [c for c in cands if nodes[c][2] == path]
        if same: return same
        mod = from_imports[path].get(name)
        if mod:
            imp = [c for c in cands if module_of(nodes[c][2]).startswith(mod)]
            if imp: return imp
        return cands if len(cands) <= MAX_CANDIDATES else []

    for caller, name, path, cls in pending_calls:
        for t in resolve(name, path, cls): edges.append((caller, t, "invoke"))
    for c, name, path in pending_bases:
        for t in resolve(name, path, None):
            if nodes[t][0] == "class": edges.append((c, t, "inherit"))
    return nodes, edges, by_name, spans


def innermost(spans, path, line):
    best = None
    for s, e, nid in spans.get(path, []):
        if s <= line <= e and (best is None or e - s < best[1] - best[0]): best = (s, e, nid)
    return best[2] if best else path


def patch_targets(patch, nodes, spans):
    """Gold patch -> set of innermost enclosing def ids (file id if module-level). Uses old-side line numbers."""
    targets, path, old = set(), None, 0
    for ln in patch.splitlines():
        if ln.startswith("--- "):
            path = ln[6:] if ln.startswith("--- a/") else None
        elif ln.startswith("+++ "):
            continue
        elif ln.startswith("@@"):
            old = int(re.match(r"@@ -(\d+)", ln).group(1))
        elif path is None or path not in nodes:
            continue
        elif ln.startswith("-"):
            targets.add(innermost(spans, path, old)); old += 1
        elif ln.startswith("+"):
            targets.add(innermost(spans, path, max(old - 1, 1)))
        elif ln.startswith(" "):
            old += 1
    return targets


CODEY = [r"`([^`\n]{2,80})`", r"\b([A-Za-z_][\w\.]*)\s*\(", r'File "[^"]*?([\w/]+\.py)", line \d+, in (\w+)',
         r"\b([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+)\b", r"\b([a-z]+_[a-z_0-9]+)\b", r"\b([A-Z][a-z0-9]+[A-Z]\w*)\b"]


def mentions(text, nodes, by_name):
    """Deterministic code-mention extraction. Returns {mention string: set of node ids}."""
    toks = set()
    for pat in CODEY:
        for m in re.finditer(pat, text):
            for g in m.groups():
                toks.update(re.findall(r"[A-Za-z_][\w/]*\.py|[A-Za-z_]\w*", g or ""))
    files = {p for p, v in nodes.items() if v[0] == "file"}
    out = {}
    for t in toks:
        if t.endswith(".py"):
            hit = {p for p in files if p == t or p.endswith("/" + t)}
        elif len(t) >= 3:
            hit = set(by_name.get(t, []))
            if len(hit) > MAX_MENTION_DEFS: hit = set()
        else:
            hit = set()
        if hit: out[t] = hit
    return out


def bfs(adj, sources):
    dist, frontier = {s: 0 for s in sources}, list(sources)
    while frontier:
        nxt = []
        for u in frontier:
            for v in adj.get(u, ()):
                if v not in dist: dist[v] = dist[u] + 1; nxt.append(v)
        frontier = nxt
    return dist


def depth(nodes, edges, by_name, spans, issue, patch):
    T = patch_targets(patch, nodes, spans)
    M = mentions(issue, nodes, by_name)
    row = {"n_nodes": len(nodes), "n_edges": len(edges), "n_targets": len(T), "n_mentions": len(M),
           "target_files": len({nodes[t][2] for t in T}), "target_kinds": "|".join(sorted({nodes[t][0] for t in T})),
           "mentioned_targets": sum(1 for t in T if any(t in h for h in M.values()))}
    for name, types in EDGE_SETS.items():
        adj = collections.defaultdict(set)
        for a, b, ty in edges:
            if ty in types: adj[a].add(b); adj[b].add(a)
        dist = bfs(adj, T)
        per = [min((dist[n] for n in h if n in dist), default=None) for h in M.values()]
        reach = [d for d in per if d is not None]
        row[f"min_hop_{name}"] = min(reach) if reach else None
        if name == "all":
            row["mean_hop"] = sum(reach) / len(reach) if reach else None
            row["locagent_delta"] = sum(1 / (d + 1) for d in reach) / len(per) if per else None
            row["unreachable_mentions"] = len(per) - len(reach)
    h = row["min_hop_all"]
    row["bucket"] = ("no_mention" if not M or not T else "unreachable" if h is None else
                     f"hop{h}" if h < 3 else "hop3+")
    return row


def load_files(repo, commit):
    names = subprocess.run(["git", "-C", repo, "ls-tree", "-r", "--name-only", commit], check=True,
                           capture_output=True, text=True).stdout.split("\n")
    names = [n for n in names if n.endswith(".py")]
    inp = "".join(f"{commit}:{n}\n" for n in names).encode()
    out = subprocess.run(["git", "-C", repo, "cat-file", "--batch"], input=inp, check=True, capture_output=True).stdout
    files, i = {}, 0
    for n in names:
        j = out.index(b"\n", i); size = int(out[i:j].split()[2]); files[n] = out[j + 1:j + 1 + size].decode("utf-8", "replace")
        i = j + 1 + size + 1
    return files


def one(args):
    inst, repos = args
    repo = os.path.join(repos, inst["repo"].replace("/", "__"))
    try:
        nodes, edges, by_name, spans = build_graph(load_files(repo, inst["base_commit"]))
        row = depth(nodes, edges, by_name, spans, inst["problem_statement"], inst["patch"])
    except Exception as e:  # recorded per instance, counted in the summary
        row = {"bucket": "error", "error": f"{type(e).__name__}: {e}"[:200]}
    return {"instance_id": inst["instance_id"], "repo": inst["repo"], **row}


def selftest():
    files = {"pkg/__init__.py": "",
             "pkg/a.py": "from pkg.b import helper\nclass Base:\n    def run(self):\n        return helper()\n",
             "pkg/b.py": "def helper():\n    return deep()\n\ndef deep():\n    x = 1\n    return x\n",
             "pkg/c.py": "from pkg.a import Base\nclass Child(Base):\n    def go(self):\n        return self.run()\n"}
    nodes, edges, by_name, spans = build_graph(files)
    patch = "--- a/pkg/b.py\n+++ b/pkg/b.py\n@@ -4,3 +4,3 @@ def deep():\n def deep():\n-    x = 1\n+    x = 2\n     return x\n"
    assert patch_targets(patch, nodes, spans) == {"pkg/b.py:deep"}
    assert ("pkg/b.py:helper", "pkg/b.py:deep", "invoke") in edges
    assert ("pkg/c.py:Child", "pkg/a.py:Base", "inherit") in edges
    assert ("pkg/a.py", "pkg/b.py", "import") in edges
    r = depth(nodes, edges, by_name, spans, "Calling `Child.go()` returns the wrong value.", patch)
    # 'go' is too short to count; Child -contain-> go -invoke-> Base.run (unique name) -> helper -> deep
    assert r["min_hop_all"] == 4 and r["bucket"] == "hop3+", r
    assert r["min_hop_contain"] is None, r  # different files, no containment path
    r = depth(nodes, edges, by_name, spans, "`deep` is broken", patch)
    assert r["min_hop_all"] == 0 and r["bucket"] == "hop0" and r["mentioned_targets"] == 1, r
    print("selftest OK")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--repos"); ap.add_argument("--out"); ap.add_argument("--data")
    ap.add_argument("--limit", type=int); ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    if a.selftest: return selftest()
    import pandas as pd
    insts = pd.read_parquet(a.data).to_dict("records")[: a.limit]
    os.makedirs(a.out, exist_ok=True)
    with Pool(a.workers) as p:
        rows = []
        for i, r in enumerate(p.imap_unordered(one, [(x, a.repos) for x in insts], chunksize=2)):
            rows.append(r)
            if (i + 1) % 25 == 0: print(f"[{i + 1}/{len(insts)}] last={r['instance_id']} bucket={r['bucket']}", flush=True)
    rows.sort(key=lambda r: r["instance_id"])
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(os.path.join(a.out, "hop_depth.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)
    df = pd.DataFrame(rows)
    summary = {"n": len(df), "buckets": df.bucket.value_counts().to_dict(),
               "buckets_by_repo": {k: v.bucket.value_counts().to_dict() for k, v in df.groupby("repo")},
               "min_hop_by_edge_set": {k: df[f"min_hop_{k}"].describe().to_dict() for k in EDGE_SETS if f"min_hop_{k}" in df},
               "reachable_by_edge_set": {k: int(df[f"min_hop_{k}"].notna().sum()) for k in EDGE_SETS if f"min_hop_{k}" in df}}
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1, default=str)
    print(json.dumps(summary, indent=1, default=str))
    errs = (df.bucket == "error").sum()
    if errs > 0.05 * len(df): sys.exit(f"too many errors: {errs}/{len(df)}")


if __name__ == "__main__":
    main()

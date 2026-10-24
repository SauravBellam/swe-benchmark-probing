"""Probe v2 inputs (README 0.9): tokenized contexts + labelled pairs, model-agnostic within Qwen3 (shared tokenizer).

Per task, the first gold-patched file at the base commit (as probe_static.py), truncated at MAX_TOK, in two variants:
  orig  identical to probe_static.labels_for / build_context, plus F1: call2 pairs get `x_visible` = some intermediate x
        (a -> x -> b) whose def ends, inside the window, before the later of a and b (a causal model can have read it).
  cf    counterfactual (F2): inside every def, references to a same-file top-level function b that the def calls are
        replaced by a neutral alias (`_refK`, defined as `_refK = b` right after b), so b's name leaves the caller's text
        while the call edge is unchanged; for each anchor with such an edge, as many non-edges c (not within 2 hops) get
        `# see <c>` inserted into the anchor's body. In cf the name cue points the wrong way: label cf_call has the name
        absent, inserted negatives have it present. Ground truth always comes from the original repository graph.
Output: <out>/contexts.jsonl.gz (one line per context x variant), <out>/summary.json.
  python probe2_contexts.py --data verified.parquet --repos REPOS --graphs GRAPH_CACHE --out OUT [--tokenizer Qwen/Qwen3-8B]
  python probe2_contexts.py --selftest
"""
import argparse, ast, collections, gzip, json, os, pickle, random, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hop_depth as hd
from probe_static import labels_for, build_context, MAX_TOK, NEG_PER_POS


def x_visible(a, b, calls, ends):
    """F1: some intermediate x with a->x->b is inside the window and ends before the later endpoint."""
    later = max(ends[a], ends[b])
    return any(x in ends and ends[x] < later for x in calls[a] if b in calls.get(x, ()))


def qual_defs(tree, path):
    """{node id: ast def node} with the same ids as hd.build_graph."""
    out = {}
    def walk(body, prefix):
        for n in body:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                q = f"{prefix}.{n.name}" if prefix else n.name
                out[f"{path}:{q}"] = n
                walk(n.body, q)
    walk(tree.body, "")
    return out


def counterfactual(src, path, calls, near, ents, rng):
    """-> (new_src, cf_pos {(a, b)}, inserted_neg {(a, c)}) or None if nothing to rewrite / it no longer parses."""
    tree = ast.parse(src)
    defs = qual_defs(tree, path)
    tops = {n.name: f"{path}:{n.name}" for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    lines = src.split("\n")
    edits, used, cf_pos = {}, {}, set()
    for a, node in defs.items():
        if isinstance(node, ast.ClassDef) or a not in ents: continue
        bound = {x.arg for x in ast.walk(node.args) if isinstance(x, ast.arg)} | \
                {x.id for x in ast.walk(node) if isinstance(x, ast.Name) and isinstance(x.ctx, (ast.Store, ast.Del))}
        for x in ast.walk(node):
            if not (isinstance(x, ast.Name) and isinstance(x.ctx, ast.Load)) or x.id in bound: continue
            b = tops.get(x.id)
            if b and b != a and b in calls[a] and b in ents:
                used.setdefault(x.id, f"_ref{len(used)}")
                edits[(x.lineno, x.col_offset, x.end_col_offset)] = used[x.id]
                cf_pos.add((a, b))
    if not cf_pos: return None
    for (ln, c0, c1), new in sorted(edits.items(), reverse=True):   # same-line edits right-to-left; col offsets are utf-8 bytes
        bl = lines[ln - 1].encode(); lines[ln - 1] = (bl[:c0] + new.encode() + bl[c1:]).decode()
    inserts = collections.defaultdict(list)                          # line index -> lines to insert before it
    for name, alias in used.items():
        inserts[defs[tops[name]].end_lineno].append(f"{alias} = {name}")   # after b's last line (index = end_lineno)
    short = {e: e.split(":")[1].split(".")[-1] for e in ents}
    anchors = sorted({a for a, _ in cf_pos})
    ins_neg = set()
    for a in anchors:
        k = sum(1 for p in cf_pos if p[0] == a)
        cand = sorted(c for c in ents if c != a and c not in near[a] and not c.startswith(a + ".") and not a.startswith(c + "."))
        rng.shuffle(cand)
        last = defs[a].end_lineno
        ind = re.match(r"\s*", lines[last - 1]).group(0)
        for c in cand[:k]:
            inserts[last - 1].append(f"{ind}# see {short[c]}"); ins_neg.add((a, c))
    for i in sorted(inserts, reverse=True):
        lines[i:i] = inserts[i]
    new = "\n".join(lines)
    try:
        ast.parse(new)
    except SyntaxError:
        return None
    return new, cf_pos, ins_neg


def pair_rows(pairs, texts, nodes, ends, calls, edges, ent_set):
    indeg = collections.Counter(b for a_, b, ty in edges if ty == "invoke" and a_ in ent_set and b in ent_set)
    outdeg = collections.Counter(a_ for a_, b, ty in edges if ty == "invoke" and a_ in ent_set and b in ent_set)
    rows = []
    for (x, y), lab in pairs:
        r = {"a": x, "b": y, "label": lab, "name_in_a": bool(re.search(r"\b%s\b" % re.escape(nodes[y][1]), texts[x])),
             "tok_dist": abs(ends[x] - ends[y]), "same_class": x.rsplit(".", 1)[0] == y.rsplit(".", 1)[0] and "." in x.split(":")[1],
             "b_indeg": indeg[y], "a_outdeg": outdeg[x]}
        if lab == "call2": r["x_visible"] = x_visible(x, y, calls, ends)
        rows.append(r)
    return rows


def build(tok, files, nodes, edges, path, rng):
    """-> list of context records (orig, and cf when a rewrite exists)."""
    calls, inh = collections.defaultdict(set), collections.defaultdict(set)
    for a, b, ty in edges:
        if ty == "invoke": calls[a].add(b)
        elif ty == "inherit": inh[a].add(b)
    src, ids, ends, texts = build_context(tok, files, nodes, path)
    ents = sorted(ends)
    if len(ents) < 4: return []
    pos, neg = labels_for(nodes, edges, ents, texts)
    if not pos: return []
    rng.shuffle(neg); neg = neg[: NEG_PER_POS * len(pos)]
    out = [{"variant": "orig", "input_ids": ids, "ends": ends,
            "pairs": pair_rows(list(pos.items()) + [(p, "none") for p in neg], texts, nodes, ends, calls, edges, set(ents))}]
    # near[a]: within 2 call/inherit hops either way (as labels_for)
    two = {a: {y for x in calls[a] for y in calls.get(x, ())} for a in ents}
    near = collections.defaultdict(set)
    for a in ents:
        for b in calls[a] | inh[a] | two[a]: near[a].add(b); near[b].add(a)
    cf = counterfactual(files[path], path, calls, near, set(ents), rng)
    if cf:
        new_src, cf_pos, ins_neg = cf
        fn, _, _, _ = hd.build_graph({path: new_src})
        nodes2 = {**nodes, **{k: v for k, v in fn.items() if v[2] == path}}
        src2, ids2, ends2, texts2 = build_context(tok, {**files, path: new_src}, nodes2, path)
        pairs = [((a, b), "cf_call") for a, b in sorted(cf_pos) if a in ends2 and b in ends2]
        pairs += [((a, c), "none") for a, c in sorted(ins_neg) if a in ends2 and c in ends2]
        others = [p for p in neg if p[0] in ends2 and p[1] in ends2 and p not in ins_neg]
        pairs += [(p, "none") for p in others[: max(0, NEG_PER_POS * len(cf_pos) - len(ins_neg))]]
        rows = pair_rows(pairs, texts2, nodes2, ends2, calls, edges, set(ends2))
        for r in rows: r["inserted"] = (r["a"], r["b"]) in ins_neg
        if any(r["label"] == "cf_call" for r in rows):
            out.append({"variant": "cf", "input_ids": ids2, "ends": ends2, "pairs": rows, "cf_src_sha": __import__("hashlib").md5(new_src.encode()).hexdigest()})
    return out


def selftest():
    files = {"pkg/__init__.py": "",
             "pkg/m.py": "def helper():\n    return deep()\n\ndef deep():\n    return 2\n\ndef lonely():\n    return 3\n\n"
                         "def late_user():\n    return helper() + lonely()\n\ndef other():\n    return 4\n"}
    nodes, edges, _, _ = hd.build_graph(files)
    class Tok:
        def __call__(self, s, return_offsets_mapping, add_special_tokens):
            return {"input_ids": list(range(len(s))), "offset_mapping": [(i, i + 1) for i in range(len(s))]}
    recs = build(Tok(), files, nodes, edges, "pkg/m.py", random.Random(0))
    orig = recs[0]; cf = recs[1]
    c2 = [r for r in orig["pairs"] if r["label"] == "call2"]
    assert c2 and all(r["x_visible"] for r in c2), c2            # late_user -> helper -> deep: helper ends before late_user
    lab = {(r["a"], r["b"]): r for r in cf["pairs"]}
    p = lab[("pkg/m.py:late_user", "pkg/m.py:helper")]
    assert p["label"] == "cf_call" and not p["name_in_a"], p        # edge kept, name gone from the caller
    ins = [r for r in cf["pairs"] if r["inserted"]]
    assert ins and all(r["name_in_a"] and r["label"] == "none" for r in ins), ins
    # F1 negative case: intermediate defined after both endpoints is not visible
    f2 = {"q/__init__.py": "", "q/m.py": "def a():\n    return x()\n\ndef b():\n    return 1\n\ndef x():\n    return b()\n\ndef pad():\n    return 0\n"}
    n2, e2, _, _ = hd.build_graph(f2)
    r2 = [r for r in build(Tok(), f2, n2, e2, "q/m.py", random.Random(0))[0]["pairs"] if r["label"] == "call2"]
    assert r2 and not r2[0]["x_visible"], r2
    print("selftest OK")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--data"); ap.add_argument("--repos"); ap.add_argument("--graphs"); ap.add_argument("--out")
    ap.add_argument("--tokenizer", default="Qwen/Qwen3-8B"); ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    if a.selftest: return selftest()
    import pandas as pd
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    os.makedirs(a.out, exist_ok=True)
    insts = pd.read_parquet(a.data).sort_values("instance_id").to_dict("records")[: a.limit]
    rng, seen, n, stats = random.Random(0), set(), 0, collections.Counter()
    with gzip.open(os.path.join(a.out, "contexts.jsonl.gz"), "wt") as f:
        for i, inst in enumerate(insts):
            g = os.path.join(a.graphs, inst["instance_id"] + ".pkl.gz")
            try:
                nodes, edges, _, spans = pickle.loads(gzip.decompress(open(g, "rb").read()))
                gold_files = sorted({nodes[t][2] for t in hd.patch_targets(inst["patch"], nodes, spans)})
                if not gold_files: continue
                path = gold_files[0]; key = (inst["repo"], inst["base_commit"], path)
                if key in seen: continue
                seen.add(key)
                files = hd.load_files(os.path.join(a.repos, inst["repo"].replace("/", "__")), inst["base_commit"])
                recs = build(tok, files, nodes, edges, path, rng)
            except Exception as e:
                print("skip", inst["instance_id"], repr(e)[:120], flush=True); stats["skipped"] += 1; continue
            for r in recs:
                r.update(instance_id=inst["instance_id"], repo=inst["repo"], path=path, cid=n)
                f.write(json.dumps(r) + "\n")
                for p in r["pairs"]:
                    stats[f"{r['variant']}:{p['label']}" + (":visible" if p.get("x_visible") else ":hidden" if p["label"] == "call2" else "")] += 1
                stats[f"contexts:{r['variant']}"] += 1
            n += 1
            if (i + 1) % 50 == 0: print(f"[{i + 1}/{len(insts)}] {dict(stats)}", flush=True)
    json.dump({"max_tok": MAX_TOK, "tokenizer": a.tokenizer, "counts": dict(stats)}, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print("done", dict(stats))


if __name__ == "__main__":
    main()

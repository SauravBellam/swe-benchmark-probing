"""Paper 2 / A1: is the repository's call graph linearly decodable from a code LLM's activations?

Context = the gold-patched file of each SWE-bench Verified task at its base commit (first MAX_TOK tokens). Each def
(function / method / class) is represented by the hidden state at the LAST token of its span: in a causal model the
name token comes before the body, so only the end token has read what the def calls.

Pair tasks (a, b both in the context, neither containing the other), labels from hop_depth.build_graph on the full repo:
  call   a calls b directly                                   vs none
  call2  a reaches b in 2 call hops, b's name not in a's text  vs none with b's name not in a's text (lexical cue removed)
  inherit a's class inherits b                                vs none
  none   no call/inherit path of length <= 2 in either direction

Probe: logistic regression on [h_a, h_b, h_a*h_b] per layer. Split by repository (django vs the 11 others, both ways).
Controls: the same probe trained on permuted labels; layer 0 (token embeddings); non-neural baselines on the test fold
(b's name occurs in a's text; token distance; same class).

  python probe_static.py --selftest
  python probe_static.py --data verified.parquet --repos REPOS --out OUT --model Qwen/Qwen3-4B-Instruct-2507
"""
import argparse, collections, json, os, random, re, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hop_depth as hd

MAX_TOK, LAYER_STEP, NEG_PER_POS = 6000, 4, 3


def labels_for(nodes, edges, ents, text_of):
    """Pairs among `ents` (ids in the context) -> {(a, b): label}. Uses the whole-repo graph."""
    calls = collections.defaultdict(set); inh = collections.defaultdict(set)
    for a, b, ty in edges:
        if ty == "invoke": calls[a].add(b)
        elif ty == "inherit": inh[a].add(b)
    two = {a: {y for x in calls[a] for y in calls.get(x, ())} for a in ents}
    near = collections.defaultdict(set)  # anything within 2 call/inherit hops either way
    for a in ents:
        for b in calls[a] | inh[a] | two[a]: near[a].add(b); near[b].add(a)
    pos, neg = {}, []
    for a in ents:
        for b in ents:
            if a == b or b.startswith(a + ".") or a.startswith(b + "."): continue
            short_b = nodes[b][1]
            if b in calls[a]: pos[(a, b)] = "call"
            elif b in inh[a]: pos[(a, b)] = "inherit"
            elif b in two[a] and not re.search(r"\b%s\b" % re.escape(short_b), text_of[a]): pos[(a, b)] = "call2"
            elif b not in near[a]: neg.append((a, b))
    return pos, neg


def def_spans(nodes, path, ids):
    return {n: (nodes[n][3], nodes[n][4]) for n in ids if nodes[n][2] == path and nodes[n][0] != "file"}


def build_context(tok, files, nodes, path):
    """-> text, entity ids fully inside the first MAX_TOK tokens, {id: last-token index}, {id: def text}."""
    src = f"# file: {path}\n" + files[path]
    enc = tok(src, return_offsets_mapping=True, add_special_tokens=False)
    offs = enc["offset_mapping"][:MAX_TOK]
    limit = offs[-1][1] if offs else 0
    line_end, pos = [], 0
    for l in src.split("\n"):
        pos += len(l) + 1; line_end.append(pos - 1)  # char index of each line's newline (1-based line i -> line_end[i-1])
    spans = def_spans(nodes, path, nodes)
    ends, texts = {}, {}
    lines = src.split("\n")
    for n, (s, e) in spans.items():
        s, e = s + 1, e + 1  # header line shifts the file by one line
        ce = line_end[e - 1]
        if ce > limit: continue
        # last token whose span ends at or before the end of the def's last line (skip whitespace-only tokens)
        k = max((i for i, (a, b) in enumerate(offs) if b <= ce and b > a and src[a:b].strip()), default=None)
        if k is None: continue
        ends[n] = k; texts[n] = "\n".join(lines[s - 1:e])
    return src, enc["input_ids"][:MAX_TOK], ends, texts


def auc(scores, y):
    """Rank AUC (ties averaged)."""
    pairs = sorted(zip(scores, y))
    ranks, i = [0.0] * len(pairs), 0
    while i < len(pairs):
        j = i
        while j + 1 < len(pairs) and pairs[j + 1][0] == pairs[i][0]: j += 1
        for k in range(i, j + 1): ranks[k] = (i + j) / 2 + 1
        i = j + 1
    npos = sum(y); nneg = len(y) - npos
    if not npos or not nneg: return None
    return (sum(r for r, (_, t) in zip(ranks, pairs) if t) - npos * (npos + 1) / 2) / (npos * nneg)


def train_probe(Xtr, ytr, Xte, torch, steps=300, wd=1e-2):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-5
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    w = torch.zeros(Xtr.shape[1], device=Xtr.device, requires_grad=True)
    b = torch.zeros(1, device=Xtr.device, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=1e-2, weight_decay=wd)
    pw = (1 - ytr).sum() / ytr.sum().clamp(min=1)
    for _ in range(steps):
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(Xtr @ w + b, ytr, pos_weight=pw)
        loss.backward(); opt.step()
    with torch.no_grad():
        return (Xte @ w + b).float().cpu().tolist()


def feats(H, pairs, torch, side="pair"):
    """side: pair -> [h_a, h_b, h_a*h_b]; a / b -> one def's activation only (one-sided control)."""
    a = torch.stack([H[p[0]] for p in pairs]); b = torch.stack([H[p[1]] for p in pairs])
    return {"pair": lambda: torch.cat([a, b, a * b], 1), "a": lambda: a, "b": lambda: b}[side]().float()


def selftest():
    files = {"pkg/__init__.py": "",
             "pkg/m.py": "class Base:\n    def run(self):\n        return 1\n\nclass Child(Base):\n    def go(self):\n        return helper()\n\n"
                         "def helper():\n    return deep()\n\ndef deep():\n    return 2\n\ndef lonely():\n    return 3\n"}
    nodes, edges, _, _ = hd.build_graph(files)
    ents = [n for n in nodes if nodes[n][0] != "file"]
    text = {n: "\n".join(files["pkg/m.py"].split("\n")[nodes[n][3] - 1:nodes[n][4]]) for n in ents}
    pos, neg = labels_for(nodes, edges, ents, text)
    assert pos[("pkg/m.py:helper", "pkg/m.py:deep")] == "call", pos
    assert pos[("pkg/m.py:Child", "pkg/m.py:Base")] == "inherit", pos
    assert pos[("pkg/m.py:Child.go", "pkg/m.py:deep")] == "call2", pos
    assert ("pkg/m.py:lonely", "pkg/m.py:deep") in neg and ("pkg/m.py:Child", "pkg/m.py:Child.go") not in neg
    assert auc([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1]) == 0.75 and auc([1, 1], [0, 1]) == 0.5

    class Tok:  # character-level stand-in for a fast tokenizer
        def __call__(self, s, return_offsets_mapping, add_special_tokens):
            return {"input_ids": list(range(len(s))), "offset_mapping": [(i, i + 1) for i in range(len(s))]}
    src, ids, ends, texts = build_context(Tok(), files, nodes, "pkg/m.py")
    k = ends["pkg/m.py:deep"]; assert src[k] == "2", (k, src[k - 5:k + 2])  # last non-space char of `return 2`
    assert texts["pkg/m.py:deep"].startswith("def deep")
    try:
        import torch
        H = {"x": torch.ones(3), "y": torch.full((3,), 2.0)}
        assert feats(H, [("x", "y")], torch).shape == (1, 9) and feats(H, [("x", "y")], torch, "b").tolist() == [[2.0, 2.0, 2.0]]
    except ImportError:
        pass  # torch only on the GPU host
    print("selftest OK")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--data"); ap.add_argument("--repos"); ap.add_argument("--out")
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507"); ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    if a.selftest: return selftest()
    import pandas as pd, torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    os.makedirs(a.out, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
    L = model.config.num_hidden_layers
    layers = sorted(set(range(0, L + 1, LAYER_STEP)) | {L})
    print(f"model {a.model}: {L} layers; probing hidden_states {layers}; MAX_TOK {MAX_TOK}", flush=True)

    insts = pd.read_parquet(a.data).sort_values("instance_id").to_dict("records")[: a.limit]
    rng = random.Random(0)
    H, P, meta, seen, t0 = {}, [], [], set(), time.time()   # H[(ctx, ent)] = {layer: vec}; P = labelled pairs
    for i, inst in enumerate(insts):
        repo_dir = os.path.join(a.repos, inst["repo"].replace("/", "__"))
        try:
            files = hd.load_files(repo_dir, inst["base_commit"])
            nodes, edges, _, spans = hd.build_graph(files)
            gold_files = sorted({nodes[g][2] for g in hd.patch_targets(inst["patch"], nodes, spans)})
        except Exception as e:
            print("skip", inst["instance_id"], e); continue
        for path in gold_files[:1]:
            key = (inst["repo"], inst["base_commit"], path)
            if key in seen: continue
            seen.add(key)
            src, ids, ends, texts = build_context(tok, files, nodes, path)
            ents = sorted(ends)
            if len(ents) < 4: continue
            pos, neg = labels_for(nodes, edges, ents, texts)
            if not pos: continue
            rng.shuffle(neg); neg = neg[: NEG_PER_POS * len(pos)]
            with torch.no_grad():
                out = model(torch.tensor([ids], device="cuda"), output_hidden_states=True)
            ctx = len(meta)
            for n in ents:
                H[(ctx, n)] = {l: out.hidden_states[l][0, ends[n]].to(torch.float16).cpu() for l in layers}
            ent_set = set(ents)
            indeg = collections.Counter(b for a_, b, ty in edges if ty == "invoke" and a_ in ent_set and b in ent_set)
            outdeg = collections.Counter(a_ for a_, b, ty in edges if ty == "invoke" and a_ in ent_set and b in ent_set)
            for (x, y), lab in list(pos.items()) + [(p, "none") for p in neg]:
                P.append({"ctx": ctx, "a": x, "b": y, "label": lab, "repo": inst["repo"],
                          "name_in_a": bool(re.search(r"\b%s\b" % re.escape(nodes[y][1]), texts[x])),
                          "tok_dist": abs(ends[x] - ends[y]),
                          "same_class": x.rsplit(".", 1)[0] == y.rsplit(".", 1)[0] and "." in x.split(":")[1],
                          "b_indeg": indeg[y], "a_outdeg": outdeg[x]})
            meta.append({"instance_id": inst["instance_id"], "path": path, "n_tok": len(ids), "n_ents": len(ents),
                         "pos": collections.Counter(pos.values())})
            del out
        if (i + 1) % 25 == 0:
            print(f"[{i + 1}/{len(insts)}] contexts {len(meta)} pairs {len(P)} "
                  f"{dict(collections.Counter(p['label'] for p in P))} {time.time() - t0:.0f}s", flush=True)
    del model; torch.cuda.empty_cache()
    json.dump(meta, open(os.path.join(a.out, "contexts.json"), "w"), default=dict)
    print(f"extraction done: {len(meta)} contexts, {len(P)} pairs {dict(collections.Counter(p['label'] for p in P))}", flush=True)

    folds = [("django", lambda r: r == "django/django"), ("others", lambda r: r != "django/django")]
    results = []
    for task in ["call", "call2", "inherit"]:
        rows = [p for p in P if p["label"] in (task, "none")]
        if task == "call2": rows = [p for p in rows if not p["name_in_a"]]  # lexical cue removed on both sides
        for test_name, is_test in folds:
            tr = [p for p in rows if not is_test(p["repo"])]; te = [p for p in rows if is_test(p["repo"])]
            ytr = [float(p["label"] == task) for p in tr]; yte = [int(p["label"] == task) for p in te]
            if sum(ytr) < 20 or sum(yte) < 20:
                print(f"{task} test={test_name}: too few positives (train {sum(ytr):.0f}, test {sum(yte)})"); continue
            base = {"name_in_a": auc([float(p["name_in_a"]) for p in te], yte),
                    "neg_tok_dist": auc([-p["tok_dist"] for p in te], yte),
                    "same_class": auc([float(p["same_class"]) for p in te], yte),
                    "b_indeg": auc([float(p["b_indeg"]) for p in te], yte),
                    "a_outdeg": auc([float(p["a_outdeg"]) for p in te], yte)}
            ytr_t = torch.tensor(ytr, device="cuda"); perm = ytr[:]; random.Random(1).shuffle(perm)
            for l in layers:
                Ht = {k: v[l] for k, v in H.items()}
                Xtr = feats({(p["ctx"], p["a"]): Ht[(p["ctx"], p["a"])] for p in tr} | {(p["ctx"], p["b"]): Ht[(p["ctx"], p["b"])] for p in tr},
                            [((p["ctx"], p["a"]), (p["ctx"], p["b"])) for p in tr], torch).cuda()
                Xte = feats({(p["ctx"], p["a"]): Ht[(p["ctx"], p["a"])] for p in te} | {(p["ctx"], p["b"]): Ht[(p["ctx"], p["b"])] for p in te},
                            [((p["ctx"], p["a"]), (p["ctx"], p["b"])) for p in te], torch).cuda()
                real = auc(train_probe(Xtr, ytr_t, Xte, torch), yte)
                ctrl = auc(train_probe(Xtr, torch.tensor(perm, device="cuda"), Xte, torch), yte)
                one = {}
                for side in ("a", "b"):  # one-sided controls: can a single def's activation predict the pair label?
                    Ptr = [((p["ctx"], p["a"]), (p["ctx"], p["b"])) for p in tr]; Pte = [((p["ctx"], p["a"]), (p["ctx"], p["b"])) for p in te]
                    one[side] = auc(train_probe(feats(Ht, Ptr, torch, side).cuda(), ytr_t, feats(Ht, Pte, torch, side).cuda(), torch), yte)
                results.append({"task": task, "test_fold": test_name, "layer": l, "auc": real, "control_auc": ctrl,
                                "a_only_auc": one["a"], "b_only_auc": one["b"],
                                "n_train": len(tr), "pos_train": int(sum(ytr)), "n_test": len(te), "pos_test": sum(yte), **base})
                print(f"{task:8s} test={test_name:7s} layer {l:2d}: AUC {real:.3f}  control {ctrl:.3f}  a-only {one['a']:.3f}  b-only {one['b']:.3f}  "
                      f"| baselines name {base['name_in_a']} dist {base['neg_tok_dist']:.3f} class {base['same_class']} "
                      f"b_indeg {base['b_indeg']:.3f} a_outdeg {base['a_outdeg']:.3f}", flush=True)
                del Xtr, Xte
            json.dump(results, open(os.path.join(a.out, "probe_results.json"), "w"), indent=1)
    print("\n== best layer per task/fold")
    for (t, f), rs in sorted(collections.defaultdict(list, {(r["task"], r["test_fold"]): [x for x in results if (x["task"], x["test_fold"]) == (r["task"], r["test_fold"])] for r in results}).items()):
        best = max(rs, key=lambda r: r["auc"])
        l0 = [r for r in rs if r["layer"] == 0][0]
        print(f"{t:8s} test={f:7s} best layer {best['layer']:2d} AUC {best['auc']:.3f} (control {best['control_auc']:.3f}; layer-0 {l0['auc']:.3f}; "
              f"a-only {best['a_only_auc']:.3f}; b-only {best['b_only_auc']:.3f}; b_indeg {best['b_indeg']:.3f}); "
              f"pos test {best['pos_test']}/{best['n_test']}")


if __name__ == "__main__":
    main()

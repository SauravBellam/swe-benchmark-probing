"""Paper B: how coding agents represent the repository's code graph, and whether they use it (DESIGN_PAPER_B.md).

  extract    own-trajectory replay: the hidden state at the last token of each code-entity mention (7 depths), the
             entities' first mentions, and what the trajectory showed (graph edges displayed by the tools, co-occurrence)
  analyze    probes on entity pairs: true-graph adjacency beyond per-entity terms and surface covariates (seen and unseen
             edges), the in-context (shown) graph, placebo decorrelation (PL shows random edges), a structural distance
             probe, controls (within-trajectory permutation, isomorphic relabelling, untrained network via its own file),
             per-arm and per-depth breakdowns; writes the probe subspaces used by `navigate`
  qa-build   controlled graph questions from real tool outputs of the harness: open-book 1-hop, open-book 2-hop, closed-book
  qa-run     clean accuracy; interchange interventions between two entity mentions (full state, probe direction, random
             direction, DAS-trained subspaces) at each probe depth; attention-head scan and top-k head ablation
  navigate   in-trajectory tests on 'follow' events (the agent queries an entity a graph tool showed it): erase the
             structural-probe subspace at every entity mention vs a random subspace; rewire the shown edge to another entity
  stats      task-cluster statistics for qa-run and navigate outputs
  selftest   CPU checks of the parsers, labels, covariates, controls and intervention algebra

  python graphrep.py extract  --model M --traces T --results R --graphs G --out E.npz [--n 1000] [--random-init]
  python graphrep.py analyze  --inputs E.npz --graphs G --out A.json --subspaces S.npz [--reps 10]
  python graphrep.py qa-build --data D.parquet --repos R --graphs G --out QA.jsonl [--items 400]
  python graphrep.py qa-run   --model M --items QA.jsonl --out QR.json [--das] [--heads]
  python graphrep.py navigate --model M --traces T --results R --subspaces S.npz --out NAV.json [--units 300]
  python graphrep.py stats    --qa QR.json | --nav NAV.json --out OUT.json
"""
import argparse, collections, gzip, hashlib, json, math, os, pickle, random, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tooldag_probe as tp
from analysis_behaviour import signflip_p

ENT_RE = re.compile(r"(?<![\w./\-])((?:\./)?(?:[\w\-]+/)*[\w\-]+\.py)(?::([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*))?")
RAW_EDGE = re.compile(r"^\[hop \d+\] (\S+) --([a-z ]+)--> (\S+)")
PATH_EDGE = re.compile(r" --([a-z ]+)--> ")
GRAPH_TOOLS = ("graph_neighbors", "graph_closure")
NAV_TOOLS = ("graph_neighbors", "graph_closure", "find_entity", "read_file")
KINDS = ("file", "class", "function")
CAP_ENT, CAP_DIST = 40, 4            # entities per trajectory (random sample beyond); distances >= CAP_DIST + 1 are pooled
NONCONTAIN = {"invoke", "import", "inherit"}
COV_NAMES = ["same_file", "name_contains", "dir_shared", "name_jaccard", "log_token_gap", "log_co_messages", "same_line",
             "log_mentions_i", "log_mentions_j", "order_i", "order_j"] + [f"kind_i_{k}" for k in KINDS] + [f"kind_j_{k}" for k in KINDS]


# ------------------------------------------------------------------ parsing (CPU)
def entity_spans(text, nodes):
    """[(char start, char end, node id)] of every code-entity mention in text; a qualified name that is not a node falls
    back to its file when the file is one"""
    out = []
    for m in ENT_RE.finditer(text):
        path, q = m.group(1), m.group(2)
        while path.startswith("./"): path = path[2:]
        if q:
            parts = q.split(".")
            for k in range(len(parts), 0, -1):             # 'a.py:C.m.attr' -> the longest prefix that is a node
                nid = f"{path}:{'.'.join(parts[:k])}"
                if nid in nodes:
                    out.append((m.start(), m.start(1) + len(m.group(1)) + 1 + len(".".join(parts[:k])), nid)); break
            else:
                if path in nodes: out.append((m.start(1), m.end(1), path))
        elif path in nodes: out.append((m.start(1), m.end(1), path))
    return out


def content_of(m):
    c = m.get("content")
    if isinstance(c, list): c = "".join(x.get("text", "") for x in c if isinstance(x, dict))
    return c or ""


def shown_edges(msgs, upto=None):
    """graph edges the tools displayed before message `upto`: [(u, v, relation, tool message index)]; raw graph_neighbors
    lines '[hop h] u --rel--> v  sig' and graph_closure paths 'e --r1--> x --r2--> v  sig'. Under the placebo arm the
    displayed v is a random entity, so these are the edges SHOWN, not the true ones."""
    E = []
    for k, m in enumerate(msgs[:upto]):
        if m.get("role") != "tool": continue
        for line in content_of(m).split("\n"):
            r = RAW_EDGE.match(line)
            if r: E.append((r.group(1), r.group(3), r.group(2), k)); continue
            head = line.split("  ")[0]
            if PATH_EDGE.search(head):
                parts = PATH_EDGE.split(head.strip())          # [e, r1, x, r2, v]
                for i in range(0, len(parts) - 2, 2): E.append((parts[i], parts[i + 2], parts[i + 1], k))
    return E


def cooccurrence(msgs, ents, nodes, upto=None):
    """per entity: tool messages and (message, line) keys where it is mentioned -> (co-message counts, same-line flags)"""
    where, lines = collections.defaultdict(set), collections.defaultdict(set)
    idx = {e: n for n, e in enumerate(ents)}
    for k, m in enumerate(msgs[:upto]):
        if m.get("role") != "tool": continue
        for ln, line in enumerate(content_of(m).split("\n")):
            for _, _, e in entity_spans(line, nodes):
                if e in idx: where[e].add(k); lines[e].add((k, ln))
    n = len(ents); co = [[0] * n for _ in range(n)]; sl = [[0] * n for _ in range(n)]
    for a in range(n):
        for b in range(a + 1, n):
            co[a][b] = co[b][a] = len(where[ents[a]] & where[ents[b]])
            sl[a][b] = sl[b][a] = int(bool(lines[ents[a]] & lines[ents[b]]))
    return co, sl


def name_tokens(nid):
    s = re.sub(r"([a-z])([A-Z])", r"\1_\2", nid)
    return {w.lower() for w in re.split(r"[^A-Za-z0-9]+", s.replace(".py", "")) if len(w) > 1}


def contains_by_name(u, v):
    """one id names the other's container: 'a.py' / 'a.py:C' / 'a.py:C.m' (the containment edge is readable from the ids)"""
    def inside(x, y): return y.startswith(x + ":") or y.startswith(x + ".")
    return inside(u, v) or inside(v, u)


def covariates(t, i, j):
    """surface covariates of entity pair (i, j) of trajectory meta t (COV_NAMES order)"""
    u, v = t["ents"][i], t["ents"][j]; pu, pv = u.split(":")[0], v.split(":")[0]
    du, dv = pu.split("/")[:-1], pv.split("/")[:-1]; shared = 0
    for a, b in zip(du, dv):
        if a != b: break
        shared += 1
    nu, nv = name_tokens(u), name_tokens(v); n = len(t["ents"])
    ku, kv = t["kinds"][i], t["kinds"][j]
    return ([float(pu == pv), float(contains_by_name(u, v)), shared / max(len(du), len(dv), 1),
             len(nu & nv) / max(len(nu | nv), 1), math.log1p(abs(t["last_pos"][i] - t["last_pos"][j])),
             math.log1p(t["co_msg"][i][j]), float(t["same_line"][i][j]), math.log1p(t["n_mentions"][i]), math.log1p(t["n_mentions"][j]),
             i / n, j / n] + [float(ku == k) for k in KINDS] + [float(kv == k) for k in KINDS])


def load_graph(graphs, iid):
    p = os.path.join(graphs, iid + ".pkl.gz")
    return pickle.loads(gzip.decompress(open(p, "rb").read())) if graphs and os.path.exists(p) else None


def adjacency(edges, kinds=None):
    adj = collections.defaultdict(set)
    for a, b, ty in edges:
        if a != b and (kinds is None or ty in kinds): adj[a].add(b); adj[b].add(a)
    return adj


def bfs_dist(adj, src, targets, cap=CAP_DIST):
    """undirected hop distance from src to each target, cap + 1 beyond cap; stops once every target is found"""
    out, left, seen, frontier, d = {src: 0}, set(targets) - {src}, {src}, [src], 0
    while frontier and left and d < cap:
        d += 1; nxt = []
        for x in frontier:
            for y in adj.get(x, ()):
                if y not in seen:
                    seen.add(y); nxt.append(y)
                    if y in left: out[y] = d; left.discard(y)
        frontier = nxt
    return {t_: out.get(t_, cap + 1) for t_ in targets}


def true_labels(t, graph, cache=None):
    """per trajectory: true-graph distance matrix (all edge types), adjacency over all types and over call / import /
    inherit only (the containment edge is readable from the ids), and the true edge type of adjacent pairs"""
    nodes, edges = graph[0], graph[1]
    key = id(graph)
    if cache is not None and key in cache: A_all, A_nc, etype = cache[key]
    else:
        A_all, A_nc = adjacency(edges), adjacency(edges, NONCONTAIN); etype = {}
        for a, b, ty in edges: etype.setdefault(frozenset((a, b)), ty)
        if cache is not None: cache.clear(); cache[key] = (A_all, A_nc, etype)
    E = t["ents"]; n = len(E)
    D = [[0] * n for _ in range(n)]
    for i in range(n):
        di = bfs_dist(A_all, E[i], E[i + 1:])
        for j in range(i + 1, n): D[i][j] = D[j][i] = di[E[j]]
    adj_all = [[int(D[i][j] == 1) for j in range(n)] for i in range(n)]
    adj_nc = [[int(i != j and E[j] in A_nc.get(E[i], ())) for j in range(n)] for i in range(n)]
    ety = {f"{i},{j}": etype.get(frozenset((E[i], E[j]))) for i in range(n) for j in range(i + 1, n) if adj_all[i][j]}
    return {"dist": D, "adj_all": adj_all, "adj_nc": adj_nc, "etype": ety}


def shown_matrix(t):
    """adjacency and hop distance in the SHOWN graph (edges displayed in context), over the trajectory's entities"""
    idx = {e: n for n, e in enumerate(t["ents"])}; n = len(idx)
    adj = adjacency([(u, v, r) for u, v, r, _ in t["shown"]])
    S = [[0] * n for _ in range(n)]; Dm = [[0] * n for _ in range(n)]
    for i, e in enumerate(t["ents"]):
        di = bfs_dist(adj, e, t["ents"])
        for j in range(n):
            if j != i: Dm[i][j] = di[t["ents"][j]]; S[i][j] = int(Dm[i][j] == 1)
    return S, Dm


# ------------------------------------------------------------------ extraction (GPU)
def offsets_for(tok, text, ids):
    """char offsets of each token of ids, by re-tokenising the rendered text; None if the tokenisation differs"""
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    return enc["offset_mapping"] if list(enc["input_ids"]) == list(ids) else None


def mention_positions(text, offs, nodes, start_char=0):
    """node id -> [token index of the last token of each mention], for mentions at or after start_char"""
    ends = [e for _, e in offs]; out = collections.defaultdict(list)
    import bisect
    for s, e, nid in entity_spans(text, nodes):
        if s < start_char: continue
        k = bisect.bisect_left(ends, e)                 # first token whose end >= mention end
        if k < len(offs) and offs[k][0] < e: out[nid].append(k)
    return out


def mention_token_spans(text, offs, nodes, start_char=0):
    """[(first token, last token, node id)] of every mention (for erasing all mention tokens)"""
    starts, ends = [s for s, _ in offs], [e for _, e in offs]; out = []
    import bisect
    for s, e, nid in entity_spans(text, nodes):
        if s < start_char: continue
        a = max(bisect.bisect_right(starts, s) - 1, 0); b = bisect.bisect_left(ends, e)
        if b < len(offs): out.append((a, b, nid))
    return out


def render(tok, msgs, tools, fam, think, gen):
    sm = tp.server_msgs(msgs, fam)
    text = tok.apply_chat_template(sm, tools=tools, enable_thinking=think, tokenize=False, add_generation_prompt=gen)
    ids = tp.ids_of(tok.apply_chat_template(sm, tools=tools, enable_thinking=think, tokenize=True, add_generation_prompt=gen))
    return text, ids


def first_user_end(text, msgs):
    """char offset after the user (issue) message: mentions in the system prompt and the issue are not tool-shown"""
    issue = content_of(msgs[1]) if len(msgs) > 1 else ""
    k = text.find(issue[-200:]) if issue else -1
    return k + len(issue[-200:]) if k >= 0 else 0


def extract(a):
    import numpy as np, torch
    from transformers import AutoTokenizer
    from loc_agent import ARMS, tool_schema
    fam = tp.family_of(a.model); tok = AutoTokenizer.from_pretrained(a.model)
    end_id = tok.convert_tokens_to_ids(tp.FAMILY[fam]["call_end"])
    res = {(r["instance_id"], r["arm"]): r for r in map(json.loads, open(a.results))} if a.results else {}
    pick = tp.select_trajectories(a.traces, a.n, None)
    model = tp.load_lm(a.model, a.device, a.random_init, a.dtype); emb, blocks = tp.decoder(model); layers = tp.layer_ids(len(blocks))
    cap, POS = {}, {"p": None}
    def hook(l):
        def f(_, __, out):
            h = out[0] if isinstance(out, tuple) else out
            if POS["p"] is not None: cap[l] = h[0, POS["p"]].float().cpu()
        return f
    hs = [emb.register_forward_hook(hook(0))] + [blocks[l - 1].register_forward_hook(hook(l)) for l in layers if l > 0]
    XE, XF, meta, check = [], [], [], collections.Counter()
    for ti, t in enumerate(pick):
        msgs = t["messages"]; graph = load_graph(a.graphs, t["instance_id"])
        if graph is None: check["no_graph"] += 1; continue
        nodes = graph[0]; tools = [tool_schema(x) for x in ARMS[t["arm"]] + ["submit"]]
        last = max((k for k, m in enumerate(msgs) if m["role"] == "assistant"), default=None)
        if last is None or last < 3: check["too_short"] += 1; continue
        try: text, ids = render(tok, msgs[:last], tools, fam, a.think, False)
        except Exception: check["render_fail"] += 1; continue
        if len(ids) > a.max_tok: check["too_long"] += 1; continue
        offs = offsets_for(tok, text, ids)
        if offs is None: check["offsets_unaligned"] += 1; continue
        mp = mention_positions(text, offs, nodes, first_user_end(text, msgs))
        ents = sorted(mp, key=lambda e: mp[e][0])
        if len(ents) > CAP_ENT:
            keep = set(random.Random(f"{t['instance_id']}|{t['arm']}").sample(ents, CAP_ENT)); ents = [e for e in ents if e in keep]
        if len(ents) < 3: check["few_entities"] += 1; continue
        lastp, firstp = [mp[e][-1] for e in ents], [mp[e][0] for e in ents]
        POS["p"] = torch.tensor(lastp + firstp); cap.clear()
        with torch.no_grad(): model(torch.tensor([ids], device=model.device), use_cache=False, logits_to_keep=1)
        POS["p"] = None
        st = np.stack([cap[l].numpy() for l in layers], 1)          # (2n, 7, d)
        n = len(ents); XE.append(st[:n].astype("float16")); XF.append(st[n:].astype("float16"))
        co, sl = cooccurrence(msgs[:last], ents, nodes)
        meta.append({"instance_id": t["instance_id"], "arm": t["arm"], "ents": ents, "kinds": [nodes[e][0] for e in ents],
                     "n_mentions": [len(mp[e]) for e in ents], "last_pos": lastp, "first_pos": firstp, "n_tok": len(ids),
                     "shown": [list(x) for x in shown_edges(msgs[:last])], "co_msg": co, "same_line": sl,
                     "submitted": (res.get((t["instance_id"], t["arm"])) or {}).get("submitted"),
                     "gold": (res.get((t["instance_id"], t["arm"])) or {}).get("gold")})
        check["kept"] += 1
        if (ti + 1) % 25 == 0: print(f"[{ti + 1}/{len(pick)}] {dict(check)}", flush=True)
    for h in hs: h.remove()
    np.savez_compressed(a.out, XE=np.array(XE, dtype=object), XF=np.array(XF, dtype=object),
                        meta=json.dumps({"model": a.model, "family": fam, "random_init": a.random_init, "layers": layers,
                                         "check": dict(check), "trajs": meta}))
    print("wrote", a.out, len(meta), "trajectories", dict(check), flush=True)


# ------------------------------------------------------------------ analysis
def with_labels(npz, graphs):
    """trajectory metas with true and shown labels added (cached next to the extraction file)"""
    import numpy as np
    cpath = npz.replace(".npz", ".labels.json")
    z = np.load(npz, allow_pickle=True); M = json.loads(str(z["meta"]))
    if os.path.exists(cpath): L = json.load(open(cpath))
    else:
        L, cache, gcache = [], {}, {}
        for t in M["trajs"]:
            if t["instance_id"] not in gcache: gcache.clear(); gcache[t["instance_id"]] = load_graph(graphs, t["instance_id"])
            g = gcache[t["instance_id"]]
            lab = true_labels(t, g, cache) if g else None
            if lab: lab["shown_adj"], lab["shown_dist"] = shown_matrix(t)
            L.append(lab)
        json.dump(L, open(cpath, "w"))
    for t, lab in zip(M["trajs"], L): t["lab"] = lab
    return z, M


def pairs(z, M, label, keep=None, depth=None, first=False, extra=None):
    """entity pairs (i < j) of every trajectory -> namespace for tp.cv / tp.estimate: H entity states (mean over depths,
    or one depth index), y = label, P = surface covariates (+ extra label columns), g = task; keep(t, i, j) selects"""
    import numpy as np
    from types import SimpleNamespace
    X = z["XF" if first else "XE"]; H, rows, off = [], [], 0
    for ti_, (x, t) in enumerate(zip(X, M["trajs"])):
        if not t.get("lab"): continue
        x = x.astype("float32"); H.append(x.mean(1) if depth is None else x[:, depth]); n = len(t["ents"])
        for i in range(n):
            for j in range(i + 1, n):
                if keep and not keep(t, i, j): continue
                cov = covariates(t, i, j) + [float(t["lab"][c][i][j]) for c in (extra or [])]
                rows.append((off + i, off + j, int(t["lab"][label][i][j]), cov, t["instance_id"], ti_, i, j, t["kinds"][i], t["kinds"][j], t["arm"],
                             t["lab"]["dist"][i][j]))
        off += n
    c = list(zip(*rows)) if rows else [[] for _ in range(12)]
    A = lambda k, dt=None: np.array(c[k], dtype=dt)
    return SimpleNamespace(H=np.concatenate(H) if H else np.zeros((0, 1)), I=A(0, int), J=A(1, int), y=A(2, int), P=A(3, float),
                           g=A(4), ti=A(5, int), i=A(6, int), j=A(7, int), tool_i=A(8), tool_j=A(9), arm=A(10), dist=A(11, float),
                           L=None, M=M)


def relabel_iso(D, rng):
    """control task: within each trajectory the label graph is moved onto a random permutation of its entities
    (an isomorphic copy: same edge count and degree sequence, states no longer matched to their own entities)"""
    import numpy as np
    y = D.y.copy(); by = collections.defaultdict(list)
    for k in range(len(y)): by[D.ti[k]].append(k)
    for ks in by.values():
        ents = sorted({int(D.i[k]) for k in ks} | {int(D.j[k]) for k in ks}); perm = dict(zip(ents, rng.permutation(ents)))
        lab = {(int(D.i[k]), int(D.j[k])): int(D.y[k]) for k in ks}
        for k in ks:
            a, b = perm[int(D.i[k])], perm[int(D.j[k])]
            y[k] = lab.get((min(a, b), max(a, b)), 0)
    return y


def rel_estimands(D, a, full=True):
    """D_rel = AUROC(bil+node+pos) - AUROC(node+pos) (relation beyond per-entity terms and surface covariates) and
    D_node = AUROC(node+pos) - AUROC(pos) (per-entity information), repeated grouped CV with the corrected t-test"""
    import numpy as np
    if len(D.y) < 50 or len(set(D.y)) < 2 or len(set(D.g)) < 10:
        return {"error": "too few pairs, tasks or one class", "n_pairs": int(len(D.y)), "pos": int(D.y.sum()) if len(D.y) else 0}
    P3 = ("pos", "node+pos", "bil+node+pos")
    S = [{p_: tp.cv(D, p_, seed=r) for p_ in P3} for r in range(a.reps)]
    au = lambda S_, p_, sel: tp.auc(S_[p_][sel], D.y[sel])
    res = {"n_pairs": int(len(D.y)), "pos": int(D.y.sum()), "positive_rate": float(D.y.mean()), "n_tasks": int(len(set(D.g))),
           "auroc": {p_: tp.auc(S[0][p_], D.y) for p_ in P3},
           "D_rel": tp.estimate(lambda S_, sel, cid=None: au(S_, "bil+node+pos", sel) - au(S_, "node+pos", sel), D, a, S),
           "D_node": tp.estimate(lambda S_, sel, cid=None: au(S_, "node+pos", sel) - au(S_, "pos", sel), D, a, S)}
    res["by_arm"] = {arm: tp.auc(S[0]["bil+node+pos"][D.arm == arm], D.y[D.arm == arm]) - tp.auc(S[0]["node+pos"][D.arm == arm], D.y[D.arm == arm])
                     for arm in sorted(set(D.arm)) if len(set(D.y[D.arm == arm])) == 2}
    if not full: return res
    rng = np.random.default_rng(1); wt, iso = [], []
    obs = res["auroc"]["bil+node+pos"] - res["auroc"]["node+pos"]
    for _ in range(a.perms):
        for store, yp in ((wt, tp.within_traj_perm(D, rng)), (iso, relabel_iso(D, rng))):
            store.append(tp.auc(tp.cv(D, "bil+node+pos", y=yp), yp) - tp.auc(tp.cv(D, "node+pos", y=yp), yp))
    for nm, perm in (("within_trajectory_permutation", wt), ("isomorphic_relabelling_control", iso)):
        perm = np.array(perm); res[nm] = {"perms": a.perms, "mean": float(perm.mean()) if len(perm) else None,
                                          "selectivity": obs - float(perm.mean()) if len(perm) else None,
                                          "p": float((1 + (perm >= obs).sum()) / (1 + len(perm))) if len(perm) else None}
    return res


def fit_struct(H, I, J, d, rank=32, epochs=300, lr=1e-3, wd=1e-4):
    """Hewitt-Manning structural probe: B with ||B^T (h_i - h_j)||^2 ~ d_ij (L1), standardised states -> (B, mu, sd)"""
    import numpy as np, torch
    torch.manual_seed(0); dev = "cuda" if torch.cuda.is_available() else "cpu"
    rows = np.unique(np.concatenate([I, J])); mu, sd = H[rows].mean(0), H[rows].std(0) + 1e-6
    h = torch.tensor((H[rows] - mu) / sd, dtype=torch.float32, device=dev)          # only the entities the pairs use
    loc = {int(r_): k for k, r_ in enumerate(rows)}
    i_ = torch.tensor([loc[int(x)] for x in I], device=dev); j_ = torch.tensor([loc[int(x)] for x in J], device=dev)
    y = torch.tensor(d, dtype=torch.float32, device=dev)
    B = (torch.randn(H.shape[1], rank, device=dev) * (1.0 / math.sqrt(H.shape[1]))).requires_grad_()
    opt = torch.optim.Adam([B], lr=lr, weight_decay=wd)
    for _ in range(epochs):   # project each entity once, then difference (linear): no (pairs x d) matrix
        opt.zero_grad(); z = h @ B; p = ((z[i_] - z[j_]) ** 2).sum(1); loss = (p - y).abs().mean(); loss.backward(); opt.step()
    return B.detach().cpu().numpy(), mu, sd


def struct_pred(B, mu, sd, H, I, J):
    import numpy as np
    Z = ((H - mu) / sd) @ B; return ((Z[I] - Z[J]) ** 2).sum(1)


def dspr(pred, D, sel, target=None):
    """mean over trajectories (>= 5 pairs, non-constant target) of the Spearman correlation of pred with the true distance
    (or another per-pair target, e.g. the distance residual after the covariates)"""
    import numpy as np
    from scipy.stats import spearmanr
    tgt = D.dist if target is None else target; out = []
    for t_ in np.unique(D.ti[sel]):
        m = sel[D.ti[sel] == t_]
        if len(m) >= 5 and len(set(tgt[m])) > 1 and len(set(pred[m])) > 1: out.append(spearmanr(pred[m], tgt[m])[0])
    return float(np.nanmean(out)) if out else float("nan")


def struct_estimands(D, a):
    """structural distance probe beyond the surface covariates. Estimand (primary): DSpr_partial, the within-trajectory
    Spearman correlation of the probe's predicted distance with the residual of the true distance after a ridge regression
    on the covariates (the probe fitted on half of the training tasks, the ridge on the other half, both scored on the
    held-out fold). The probe is fitted without the test tasks, so under the null the estimand is centred on 0; a
    difference of two cross-validated correlations is not (a covariates-only fit to noise is biased negative out of
    sample). Also reported: DSpr of the covariates, of the probe, and of their ridge combination. Corrected t over folds."""
    import numpy as np
    from sklearn.linear_model import Ridge
    if len(D.y) < 50 or len(set(D.g)) < 10: return {"error": "too few pairs or tasks"}
    vals = collections.defaultdict(list)
    for r in range(a.reps):
        for tr, te in tp.folds(D, seed=r):
            u = np.unique(D.g[tr]); half = set(np.random.default_rng(r).choice(u, len(u) // 2, replace=False))
            t1 = tr[np.array([g_ in half for g_ in D.g[tr]])]; t2 = tr[np.array([g_ not in half for g_ in D.g[tr]])]
            B, mu, sd = fit_struct(D.H, D.I[t1], D.J[t1], D.dist[t1], epochs=a.struct_epochs)
            sp = lambda idx: struct_pred(B, mu, sd, D.H, D.I[idx], D.J[idx])
            rc = Ridge(1.0).fit(D.P[t2], D.dist[t2]); rb = Ridge(1.0).fit(np.c_[D.P[t2], sp(t2)], D.dist[t2])
            pc, pb, pp = np.zeros(len(D.y)), np.zeros(len(D.y)), np.zeros(len(D.y))
            pc[te], pb[te], pp[te] = rc.predict(D.P[te]), rb.predict(np.c_[D.P[te], sp(te)]), sp(te)
            vals["DSpr_covariates"].append(dspr(pc, D, te)); vals["DSpr_probe"].append(dspr(pp, D, te))
            vals["DSpr_covariates_plus_probe"].append(dspr(pb, D, te))
            resid = np.zeros(len(D.y)); resid[te] = D.dist[te] - pc[te]
            vals["DSpr_partial"].append(dspr(pp, D, te, target=resid))
    out = {"n_pairs": int(len(D.y)), "n_tasks": int(len(set(D.g)))}
    for k, v in vals.items():
        m, ci, p = tp.corrected_t(v); out[k] = {"est": m, "ci": ci, "p": p, "n_folds": len(v)}
    return out


def analyze(a):
    """per extraction file: the estimands of DESIGN_PAPER_B 3 (JSON) and the probe subspaces per depth (npz)"""
    import numpy as np
    rep = {}
    for path in a.inputs:
        z, M = with_labels(path, a.graphs); name = os.path.basename(path).replace(".npz", "")
        unseen = lambda t, i, j: not t["lab"]["shown_adj"][i][j] and not contains_by_name(t["ents"][i], t["ents"][j])
        seen_arm = lambda t, i, j: t["arm"] != "PL"
        r = {"model": M["model"], "random_init": M.get("random_init"), "check": M.get("check"), "n_trajs": len(M["trajs"]),
             "edge_counts": dict(collections.Counter(e[2] for t in M["trajs"] for e in t["shown"]))}
        # G1 (primary): true call / import / inherit edges that were never displayed and are not readable from the ids
        r["G1_true_unseen"] = rel_estimands(pairs(z, M, "adj_nc", unseen), a)
        # G2: the displayed graph, beyond co-occurrence on one line (non-placebo arms, where shown edges are true edges)
        r["G2_shown_graph"] = rel_estimands(pairs(z, M, "shown_adj", seen_arm), a, full=not a.core)
        # G3: placebo decorrelation. PL displays random edges: shown and true adjacency are separated by randomisation
        pl = lambda t, i, j: t["arm"] == "PL"
        r["G3_placebo_shown_given_true"] = rel_estimands(pairs(z, M, "shown_adj", pl, extra=["adj_all"]), a, full=False)
        r["G3_placebo_true_given_shown"] = rel_estimands(pairs(z, M, "adj_nc", lambda t, i, j: pl(t, i, j) and not contains_by_name(t["ents"][i], t["ents"][j]),
                                                               extra=["shown_adj"]), a, full=False)
        # G4: structural distance probe (true graph distance, all pairs, non-placebo arms)
        r["G4_structural_distance"] = struct_estimands(pairs(z, M, "adj_all", seen_arm), a)
        # G5: first mention vs last mention (does the relation appear only after the context shows it?)
        r["G5_first_mention_true_unseen"] = rel_estimands(pairs(z, M, "adj_nc", unseen, first=True), a, full=False)
        if not a.core:
            r["G1_per_depth"] = {str(f): rel_estimands(pairs(z, M, "adj_nc", unseen, depth=k), a, full=False) for k, f in enumerate(tp.DEPTHS)}
            r["G1_all_edge_types"] = rel_estimands(pairs(z, M, "adj_all", lambda t, i, j: not t["lab"]["shown_adj"][i][j]), a, full=False)
        rep[name] = r
        if a.subspaces and not M.get("random_init"):   # structural probe per depth on all non-placebo pairs, for `navigate`
            sub = {}
            for k in range(len(tp.DEPTHS)):
                D = pairs(z, M, "adj_all", seen_arm, depth=k)
                if len(D.y) >= 50:
                    B, mu, sd = fit_struct(D.H, D.I, D.J, D.dist, epochs=a.struct_epochs); Braw = B / sd[:, None]
                    Q, _ = np.linalg.qr(Braw); sub[f"Q{k}"] = Q.astype("float32"); sub[f"mu{k}"] = mu.astype("float32")
            np.savez_compressed(a.subspaces, layers=np.array(M["layers"]), model=M["model"], **sub)
        print(name, json.dumps({k: (v.get("D_rel") or {}).get("est") if isinstance(v, dict) else None for k, v in r.items() if k.startswith("G")}, default=str)[:800], flush=True)
    json.dump(rep, open(a.out, "w"), indent=1, default=float)


# ------------------------------------------------------------------ controlled graph questions
QUESTION = {"open1": "Answer with one word, yes or no. According to the tool outputs above, is `{y}` a direct code-graph neighbour of `{x}`?",
            "open2": "Answer with one word, yes or no. According to the tool outputs above, is `{y}` within two code-graph steps of `{x}`?",
            "closed": "Answer with one word, yes or no. In this repository, does `{x}` call `{y}`?"}


def hop1_lines(text):
    """[(u, rel, v)] of the '[hop 1]' lines of a graph_neighbors output"""
    return [(m.group(1), m.group(2), m.group(3)) for line in text.split("\n") for m in [RAW_EDGE.match(line)] if m and line.startswith("[hop 1]")]


def qa_items_for(repo, iid, repo_name, rng, n_per=4):
    """controlled items for one task (loc_agent.Repo): two graph_neighbors outputs (X1, X2) with disjoint call / import /
    inherit neighbours; Y from X1's output and Y' from X2's, each absent from the other output. Every item names the
    counterfactual entity whose mention an interchange swaps with the queried one, and the answer after the swap."""
    import loc_agent as la
    defs = [n for n in repo.ents if repo.nodes[n][0] in ("function", "class")]
    out = []
    for _ in range(40 * n_per):
        if len(out) >= n_per * 3: break
        x1, x2 = rng.sample(defs, 2)
        if repo.nodes[x1][2] == repo.nodes[x2][2]: continue
        o1, _ = repo.call("graph_neighbors", {"entity": x1}); o2, _ = repo.call("graph_neighbors", {"entity": x2})
        n1 = [v for u, r, v in hop1_lines(o1) if r not in ("contains", "contained by") and not contains_by_name(x1, v) and v not in o2]
        n2 = [v for u, r, v in hop1_lines(o2) if r not in ("contains", "contained by") and not contains_by_name(x2, v) and v not in o1]
        if len(n1) < 1 or len(n2) < 1: continue
        y, yc = rng.choice(n1), rng.choice(n2)
        ctx = [{"role": "system", "content": la.SYSTEM},
               {"role": "user", "content": f"Repository: {repo_name}. Answer questions about its code graph."},
               {"role": "assistant", "content": "", "tool_calls": [{"id": "q1", "type": "function", "function": {"name": "graph_neighbors", "arguments": json.dumps({"entity": x1})}}]},
               {"role": "tool", "tool_call_id": "q1", "content": o1},
               {"role": "assistant", "content": "", "tool_calls": [{"id": "q2", "type": "function", "function": {"name": "graph_neighbors", "arguments": json.dumps({"entity": x2})}}]},
               {"role": "tool", "tool_call_id": "q2", "content": o2}]
        for x, q, ans, cf in ((x1, y, "yes", yc), (x1, yc, "no", y), (x2, yc, "yes", y), (x2, y, "no", yc)):
            out.append({"type": "open1", "instance_id": iid, "x": x, "y": q, "cf": cf, "answer": ans, "cf_answer": "no" if ans == "yes" else "yes",
                        "messages": ctx + [{"role": "user", "content": QUESTION["open1"].format(y=q, x=x)}]})
        # open2: X1, one of its neighbours Z, X2; Y in Z's output only
        z_ = rng.choice(n1); oz, _ = repo.call("graph_neighbors", {"entity": z_})
        n1set = set(v for _, _, v in hop1_lines(o1))
        nz = [v for u, r, v in hop1_lines(oz) if v != x1 and v not in n1set and v not in o2 and not contains_by_name(x1, v) and r not in ("contains", "contained by")]
        if nz:
            y2 = rng.choice(nz)
            ctx2 = ctx[:4] + [{"role": "assistant", "content": "", "tool_calls": [{"id": "q3", "type": "function", "function": {"name": "graph_neighbors", "arguments": json.dumps({"entity": z_})}}]},
                              {"role": "tool", "tool_call_id": "q3", "content": oz}] + ctx[4:]
            for q, ans, cf in ((y2, "yes", yc), (yc, "no", y2)):
                out.append({"type": "open2", "instance_id": iid, "x": x1, "y": q, "cf": cf, "answer": ans, "cf_answer": "no" if ans == "yes" else "yes",
                            "messages": ctx2 + [{"role": "user", "content": QUESTION["open2"].format(y=q, x=x1)}]})
        # closed-book: a true call edge vs a function of another file, no tool output
        calls = [v for v, ty, d in repo.adj[x1] if ty == "invoke" and d == "out" and repo.nodes[v][0] == "function" and not contains_by_name(x1, v)]
        others = [n for n in defs if repo.nodes[n][0] == "function" and repo.nodes[n][2] != repo.nodes[x1][2] and n not in {v for v, _, _ in repo.adj[x1]}]
        if calls and others:
            base = ctx[:2]
            for q, ans in ((rng.choice(calls), "yes"), (rng.choice(others), "no")):
                out.append({"type": "closed", "instance_id": iid, "x": x1, "y": q, "cf": None, "answer": ans, "cf_answer": None,
                            "messages": base + [{"role": "user", "content": QUESTION["closed"].format(x=x1, y=q)}]})
    return out


def qa_build(a):
    import pandas as pd, loc_agent as la, hop_depth as hd
    df = pd.read_parquet(a.data).sample(frac=1.0, random_state=0); rng = random.Random(0); items = []
    for _, inst in df.iterrows():
        if len(items) >= a.items: break
        g = load_graph(a.graphs, inst["instance_id"])
        if g is None: continue
        files = hd.load_files(os.path.join(a.repos, inst["repo"].replace("/", "__")), inst["base_commit"])
        items += qa_items_for(la.Repo(files, graph=g), inst["instance_id"], inst["repo"], rng)
    with open(a.out, "w") as f: f.writelines(json.dumps(it) + "\n" for it in items[:a.items])
    print("wrote", a.out, collections.Counter(it["type"] for it in items[:a.items]), "tasks", len({it["instance_id"] for it in items[:a.items]}))


def answer_ids(tok):
    """first token ids of 'yes' / 'no' answers in the variants a chat model emits"""
    ids = lambda ws: sorted({tok.encode(w, add_special_tokens=False)[0] for w in ws})
    return ids(["yes", "Yes", " yes", " Yes", "YES"]), ids(["no", "No", " no", " No", "NO"])


def margin(logits, yes, no):
    import torch
    return float(torch.logsumexp(logits[yes], 0) - torch.logsumexp(logits[no], 0))


def swap_fn(P, a_rel, b_rel):
    """interchange between two positions of one sequence on the subspace with projector P (None = the whole state):
    h_a <- h_a + P (h_b - h_a), h_b <- h_b + P (h_a - h_b)"""
    def f(h):                                              # h: (T, d) residuals of the chunk, float
        ha, hb = h[a_rel].clone(), h[b_rel].clone()
        dlt = (hb - ha) if P is None else (hb - ha) @ P
        h[a_rel] = ha + dlt; h[b_rel] = hb - dlt
        return h
    return f


class SeqPatcher:
    """forward hooks that apply fn(whole residual (T, d)) at given layers during the next forward (gradient-safe)"""
    def __init__(self, model):
        self.emb, self.blocks = tp.decoder(model); self.fns = {}
        self.hs = [self.emb.register_forward_hook(self._hook(0))] + [b.register_forward_hook(self._hook(l + 1)) for l, b in enumerate(self.blocks)]

    def _hook(self, l):
        def f(_, __, out):
            if l not in self.fns: return None
            h = out[0] if isinstance(out, tuple) else out
            new = self.fns[l](h[0].float().clone()).to(h.dtype).unsqueeze(0)
            return (new,) + tuple(out[1:]) if isinstance(out, tuple) else new
        return f

    def remove(self):
        for h in self.hs: h.remove()


def head_modules(model):
    """per decoder layer, the attention output projection (its input is the concatenation of the heads' outputs)"""
    mods = [(n, m) for n, m in model.named_modules() if n.endswith("self_attn.o_proj")]
    key = lambda n: int(re.search(r"layers\.(\d+)\.", n).group(1))
    return [m for _, m in sorted(mods, key=lambda x: key(x[0]))]


def qa_run(a):
    import numpy as np, torch
    from transformers import AutoTokenizer
    from loc_agent import ARMS, tool_schema
    fam = tp.family_of(a.model); tok = AutoTokenizer.from_pretrained(a.model); yes, no = answer_ids(tok)
    items = [json.loads(l) for l in open(a.items)]
    tools = [tool_schema(x) for x in ARMS["T"] + ["submit"]]
    model = tp.load_lm(a.model, a.device, dtype=a.dtype); model.requires_grad_(False); dev = model.device   # DAS trains its subspace only
    cfg = getattr(model.config, "text_config", None) or model.config; hid = cfg.hidden_size
    emb, blocks = tp.decoder(model); L = len(blocks); layers = tp.layer_ids(L); probe_idx = list(range(1, 6))   # depths .22-.89
    tasks = sorted({it["instance_id"] for it in items}); random.Random(0).shuffle(tasks); train_t = set(tasks[: len(tasks) // 2])
    cnt = collections.Counter(); prepared = []
    for k, it in enumerate(items):                         # render and locate the two swapped mentions
        text, ids = render(tok, it["messages"], tools, fam, False, True)
        if len(ids) > a.max_tok: cnt["too_long"] += 1; continue
        offs = offsets_for(tok, text, ids)
        if offs is None: cnt["offsets_unaligned"] += 1; continue
        q_start = text.rfind(content_of(it["messages"][-1]))
        nodes = {it["y"]: 1} | ({it["cf"]: 1} if it["cf"] else {}) | {it["x"]: 1}
        mp = mention_positions(text[:q_start], offs, nodes) if it["cf"] else {}
        pa = (mp.get(it["y"]) or [None])[-1]; pb = (mp.get(it["cf"]) or [None])[-1] if it["cf"] else None
        if it["cf"] and (pa is None or pb is None): cnt["mention_not_found"] += 1; continue
        prepared.append({**it, "ids": ids, "pa": pa, "pb": pb, "train": it["instance_id"] in train_t})
    P = SeqPatcher(model)

    def run(ids, fns=None, grad=False, heads=None):
        P.fns = fns or {}; hk = []
        if heads:
            hm = head_modules(model); nh = cfg.num_attention_heads; hd_ = hm[0].in_features // nh
            for l_, hs_ in heads.items():
                def pre(_, args, hs_=hs_):
                    x = args[0].clone()
                    for h_ in hs_: x[..., h_ * hd_:(h_ + 1) * hd_] = 0
                    return (x,) + tuple(args[1:])
                hk.append(hm[l_].register_forward_pre_hook(pre))
        ctx = torch.enable_grad() if grad else torch.no_grad()
        with ctx: o = model(torch.tensor([ids], device=dev), use_cache=False, logits_to_keep=1)
        for h in hk: h.remove()
        P.fns = {}
        return o.logits[0, -1].float()

    run.model = model
    out = {"model": a.model, "counts": dict(cnt), "n_items": len(prepared), "layers": layers, "depths": {str(tp.DEPTHS[i]): layers[i] for i in probe_idx}}
    # clean accuracy by type (closed-book = prior knowledge of the graph; open-book = reading it from context)
    for it in prepared:
        it["clean"] = margin(run(it["ids"]), yes, no); sgn = 1 if it["answer"] == "yes" else -1; it["correct"] = it["clean"] * sgn > 0
    out["clean"] = {ty: {"n": sum(1 for it in prepared if it["type"] == ty), "accuracy": float(np.mean([it["correct"] for it in prepared if it["type"] == ty]))
                         if any(it["type"] == ty for it in prepared) else None} for ty in QUESTION}
    sw = [it for it in prepared if it["cf"]]
    # membership direction per depth: which tool output an entity mention came from (states of the swapped mentions)
    states = {}
    def grab(it, li):
        cap = {}
        def f(h): cap["a"], cap["b"] = h[it["pa"]].detach().cpu().numpy(), h[it["pb"]].detach().cpu().numpy(); return h
        run(it["ids"], {li: f}); return cap["a"], cap["b"]
    dirs = {}
    from sklearn.linear_model import LogisticRegression
    for i in probe_idx:
        li = layers[i]; Xs, ys = [], []
        for it in sw:   # label: the mention lies in the first tool output (open1 only: there the two mentions differ)
            if not it["train"] or it["type"] != "open1": continue
            first = content_of(it["messages"][3]); la_, lb_ = int(it["y"] in first), int(it["cf"] in first)
            if la_ == lb_: continue
            ha, hb = grab(it, li); Xs += [ha, hb]; ys += [la_, lb_]
        if len(set(ys)) < 2: dirs[i] = None; continue
        X = np.array(Xs); mu, sd = X.mean(0), X.std(0) + 1e-6
        w = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit((X - mu) / sd, ys).coef_[0] / sd
        dirs[i] = w / np.linalg.norm(w)
    # DAS: a rank-r orthonormal subspace trained so the swap produces the counterfactual answer (train tasks only)
    das = {}
    if a.das:
        das_idx = [i for i in probe_idx if not a.das_depths or str(tp.DEPTHS[i]) in {str(float(x)) for x in a.das_depths}]
        for i in das_idx:
            for r in a.das_ranks:
                try: das[(i, r)] = train_das(run, sw, layers[i], r, yes, no, dev, hid, a)
                except Exception as e: das[(i, r)] = None; cnt[f"das_failed:{type(e).__name__}"] += 1
    rows = []
    for it in sw:
        if it["train"] and not a.eval_train: continue
        sgn_cf = 1 if it["cf_answer"] == "yes" else -1; rec = {"instance_id": it["instance_id"], "type": it["type"], "clean": it["clean"], "sgn_cf": sgn_cf, "y": {}}
        for i in probe_idx:
            li, f = layers[i], str(tp.DEPTHS[i]); dvec = dirs.get(i)
            conds = {"self": swap_fn(None, it["pa"], it["pa"]), "full": swap_fn(None, it["pa"], it["pb"])}
            if dvec is not None:
                Pd = torch.tensor(np.outer(dvec, dvec), dtype=torch.float32, device=dev); conds["probe_dir"] = swap_fn(Pd, it["pa"], it["pb"])
            g = np.random.default_rng(int(hashlib.sha1(f"{it['instance_id']}|{f}".encode()).hexdigest()[:8], 16))
            for r in sorted({1} | set(a.das_ranks if a.das else [])):
                Rm = np.linalg.qr(g.standard_normal((hid, r)))[0]
                conds[f"random_r{r}"] = swap_fn(torch.tensor(Rm @ Rm.T, dtype=torch.float32, device=dev), it["pa"], it["pb"])
                if das.get((i, r)) is not None: conds[f"das_r{r}"] = swap_fn(das[(i, r)], it["pa"], it["pb"])
            for c, fn in conds.items(): rec["y"][f"{c}@{f}"] = margin(run(it["ids"], {li: fn}), yes, no)
        rows.append(rec)
    out["interchange"] = rows
    out["counts"] = dict(cnt); json.dump(out, open(a.out, "w"), indent=1, default=float)   # saved before the head stage
    # attention heads: zero-ablation scan on training items, then top-k vs random-k ablation on held-out items
    if a.heads and not head_modules(model): cnt["heads_no_o_proj_modules"] += 1
    elif a.heads and sum(p.numel() for p in model.parameters()) <= a.max_head_params:
      try:
        hm = head_modules(model); nh = cfg.num_attention_heads; scan = [it for it in prepared if it["train"] and it["type"] != "closed" and len(it["ids"]) <= a.grad_max_tok][: a.head_items]
        if a.head_method == "attribution":   # attribution patching: effect of zeroing head h ~ -(x_h . dm/dx_h), one backward per item
            imp = head_attribution(model, hm, nh, scan, yes, no, dev)
        else:                                 # exact: one forward per (item, layer, head)
            imp = np.zeros((len(hm), nh))
            for l_ in range(len(hm)):
                for h_ in range(nh):
                    imp[l_, h_] = np.mean([(it["clean"] - margin(run(it["ids"], heads={l_: [h_]}), yes, no)) * (1 if it["answer"] == "yes" else -1) for it in scan])
        order = np.dstack(np.unravel_index(np.argsort(-imp.ravel()), imp.shape))[0]
        exact = []   # the real zero-ablation effect of the shortlisted heads on the scan items
        for l_, h_ in order[:a.head_verify]:
            exact.append((int(l_), int(h_), float(imp[l_, h_]), float(np.mean([(it["clean"] - margin(run(it["ids"], heads={int(l_): [int(h_)]}), yes, no)) * (1 if it["answer"] == "yes" else -1) for it in scan]))))
        if a.head_method == "attribution" and exact:   # attribution only shortlists; the shortlist is ranked by exact ablation
            ranked = sorted(exact, key=lambda x: -x[3]); short = {(l_, h_) for l_, h_, _, _ in exact}
            order = np.array([(l_, h_) for l_, h_, _, _ in ranked] + [(int(l_), int(h_)) for l_, h_ in order if (int(l_), int(h_)) not in short])
            from scipy.stats import spearmanr
            attribution_vs_exact_spearman = float(spearmanr([x[2] for x in exact], [x[3] for x in exact])[0]) if len(exact) > 2 else None
        else: attribution_vs_exact_spearman = None
        held = [it for it in prepared if not it["train"] and it["type"] != "closed"]
        def ablate(sel):
            hs_ = collections.defaultdict(list)
            for l_, h_ in sel: hs_[int(l_)].append(int(h_))
            return [margin(run(it["ids"], heads=dict(hs_)), yes, no) * (1 if it["answer"] == "yes" else -1) for it in held]
        res_h = {"importance_top20": [(int(l_), int(h_), float(imp[int(l_), int(h_)])) for l_, h_ in order[:20]], "n_scan": len(scan), "n_heldout": len(held),
                 "method": a.head_method, "estimate_vs_exact_top": exact, "attribution_vs_exact_spearman": attribution_vs_exact_spearman,
                 "clean_signed_margin": [it["clean"] * (1 if it["answer"] == "yes" else -1) for it in held], "ablate": {}}
        g = np.random.default_rng(0)
        for k in a.head_k:
            res_h["ablate"][f"top{k}"] = ablate(order[:k])
            res_h["ablate"][f"random{k}"] = [ablate([divmod(int(x), nh) for x in g.choice(len(hm) * nh, k, replace=False)]) for _ in range(a.head_random_draws)]
        res_h["held_instance_ids"] = [it["instance_id"] for it in held]
        out["heads"] = res_h
      except torch.OutOfMemoryError as e:
        out["heads"] = {"error": f"out of memory: {str(e)[:200]}"}; torch.cuda.empty_cache()
    P.remove(); out["counts"] = dict(cnt)
    json.dump(out, open(a.out, "w"), indent=1, default=float); print("wrote", a.out, out["clean"], dict(cnt), flush=True)


class grad_mode:
    """gradient passes through a frozen model: gradient checkpointing (each layer recomputed in the backward pass, so the
    attention matrices of long prompts are not all stored at once), train mode only for the duration (Qwen3 has no
    dropout), back to eval and no checkpointing afterwards"""
    def __init__(self, model): self.m = model
    def __enter__(self):
        self.m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); self.m.train(); return self.m
    def __exit__(self, *_):
        import torch
        self.m.gradient_checkpointing_disable(); self.m.eval(); self.m.zero_grad(set_to_none=True); torch.cuda.empty_cache()


def head_attribution(model, hm, nh, items, yes, no, dev):
    """per (layer, head): mean over items of the first-order estimate of the drop in the signed answer margin when the
    head's output is zeroed, -(x_h . dm/dx_h) summed over positions (attribution patching; exact ablation is checked
    on the top heads by the caller)"""
    import numpy as np, torch
    hd_ = hm[0].in_features // nh; imp = np.zeros((len(hm), nh)); yes_t, no_t = torch.tensor(yes, device=dev), torch.tensor(no, device=dev)
    emb = tp.decoder(model)[0]
    for it in items:
        acts, hooks = {}, []
        # the embedding output is made a gradient leaf, so every path from a head to the answer (through later attention
        # layers too) is in the gradient; each head input keeps its gradient (detaching it would cut the later paths)
        def leaf(m_, i_, o_): (o_[0] if isinstance(o_, tuple) else o_).requires_grad_(True)
        hooks.append(emb.register_forward_hook(leaf))
        for l_, mod in enumerate(hm):
            def pre(_, args, l_=l_):   # first call only: checkpointing re-runs the forward during backward
                if l_ not in acts: args[0].retain_grad(); acts[l_] = args[0]
            hooks.append(mod.register_forward_pre_hook(pre))
        with torch.enable_grad(), grad_mode(model):
            lg = model(torch.tensor([it["ids"]], device=dev), use_cache=False, logits_to_keep=1).logits[0, -1].float()
            m = torch.logsumexp(lg[yes_t], 0) - torch.logsumexp(lg[no_t], 0)
            (m * (1 if it["answer"] == "yes" else -1)).backward()
        for h in hooks: h.remove()
        for l_, x in acts.items():
            c = (x.detach() * x.grad).float().reshape(x.shape[0], x.shape[1], nh, hd_).sum((0, 1, 3)).cpu().numpy()
            imp[l_] += c / len(items)          # x.g: first-order drop when x_h -> 0 is -(-x.g) = x.g
        model.zero_grad(set_to_none=True)
    return imp


def train_das(run, items, layer, rank, yes, no, dev, d, a):
    """distributed alignment search (Geiger et al.): orthonormal W (rank x d); the swap on span(W) is trained to produce
    the counterfactual answer on training items -> projector W^T W"""
    import torch
    lin = torch.nn.utils.parametrizations.orthogonal(torch.nn.Linear(d, rank, bias=False)).to(dev)
    opt = torch.optim.Adam(lin.parameters(), lr=a.das_lr); tr = [it for it in items if it["train"] and len(it["ids"]) <= a.grad_max_tok]
    yes_t, no_t = torch.tensor(yes, device=dev), torch.tensor(no, device=dev)
    for ep in range(a.das_epochs):
        random.Random(ep).shuffle(tr)
        for it in tr:
            W = lin.weight; Pm = W.T @ W
            with grad_mode(run.model): lg = run(it["ids"], {layer: swap_fn(Pm, it["pa"], it["pb"])}, grad=True)
            m = torch.logsumexp(lg[yes_t], 0) - torch.logsumexp(lg[no_t], 0)
            loss = torch.nn.functional.softplus(-m * (1 if it["cf_answer"] == "yes" else -1))
            opt.zero_grad(); loss.backward(); opt.step()
    W = lin.weight.detach(); return W.T @ W


# ------------------------------------------------------------------ in-trajectory causal tests
def follow_events(msgs, nodes):
    """(assistant message k, call index, entity v, tool message k' that showed v as a graph neighbour): the agent queries an
    entity a graph tool displayed (as the v of an edge) that no earlier non-graph message had mentioned"""
    out, seen_v = [], {}
    for k, m in enumerate(msgs):
        if m.get("role") == "tool":
            for u, v, r, _ in shown_edges([m]):
                seen_v.setdefault(v, k)
        if m.get("role") == "assistant":
            for ci, c in enumerate(m.get("tool_calls") or []):
                if c["function"]["name"] not in NAV_TOOLS: continue
                args = c["function"]["arguments"]
                try: args = json.loads(args) if isinstance(args, str) else args
                except json.JSONDecodeError: continue
                val = str((args or {}).get("entity") or (args or {}).get("path") or (args or {}).get("name") or "")
                if val in seen_v and val in nodes:
                    before = " ".join(content_of(x) for x in msgs[:seen_v[val]])
                    if val not in before: out.append((k, ci, val, seen_v[val]))
    return out


def navigate(a):
    import numpy as np, torch
    from transformers import AutoTokenizer
    from loc_agent import ARMS, tool_schema
    from tooldag_causal import value_span
    fam = tp.family_of(a.model); tok = AutoTokenizer.from_pretrained(a.model)
    end_id = tok.convert_tokens_to_ids(tp.FAMILY[fam]["call_end"])
    res = {(r["instance_id"], r["arm"]): r for r in map(json.loads, open(a.results))} if a.results else {}
    S = np.load(a.subspaces, allow_pickle=True); cnt = collections.Counter(); cand = []
    for t in map(json.loads, open(a.traces)):
        if t["arm"] not in ("T", "ET", "T+"): continue
        g = load_graph(a.graphs, t["instance_id"])
        if g is None: continue
        ev = follow_events(t["messages"], g[0])
        if ev: cand.append((t, ev[0]))
    units = random.Random(0).sample(cand, min(a.units, len(cand)))
    model = tp.load_lm(a.model, a.device, dtype=a.dtype); dev = model.device; L = len(tp.decoder(model)[1]); layers = tp.layer_ids(L)
    if list(S["layers"]) != layers: raise SystemExit("subspace file was fitted on another model")
    Pt = SeqPatcher(model); sets = {".44": (2,), ".64": (3,), ".78": (4,), "all": (1, 2, 3, 4, 5)}
    rows = []
    for n_u, (t, (k, ci, v, kshow)) in enumerate(units):
        msgs = t["messages"]; tools = [tool_schema(x) for x in ARMS[t["arm"]] + ["submit"]]; g = load_graph(a.graphs, t["instance_id"]); nodes = g[0]
        prep = tp.prepare(tok, t, res.get((t["instance_id"], t["arm"])), fam, a.think, False, end_id, collections.Counter())
        if prep is None: cnt["render_fail"] += 1; continue
        V = {kk: (Hk, turn, ng) for kk, Hk, turn, _, ng in prep[0]}
        if k not in V: cnt["turn_missing"] += 1; continue
        Hk, turn, ng = V[k]
        sp = value_span(tok, turn, ng, len(turn), v)
        if sp is None or len(Hk) + len(turn) > a.max_tok: cnt["no_span_or_long"] += 1; continue
        text, ids = render(tok, msgs[:k], tools, fam, a.think, False)
        if ids != Hk: cnt["history_render_differs"] += 1; continue
        offs = offsets_for(tok, text, ids)
        if offs is None: cnt["offsets_unaligned"] += 1; continue
        mspans = mention_token_spans(text, offs, nodes, first_user_end(text, msgs))
        pos = sorted({p_ for s0, s1, _ in mspans for p_ in range(s0, s1 + 1)})
        prefix = Hk + turn[:sp[0]]
        said = {e for x in msgs[:k] for _, _, e in entity_spans(content_of(x), nodes)}
        pool = [n for n in nodes if nodes[n][0] == nodes[v][0] and n != v and n not in said]
        if not pool: cnt["no_rewire_entity"] += 1; continue
        w = random.Random(f"{t['instance_id']}|{v}").choice(sorted(pool))
        vt, wt = tok.encode(v, add_special_tokens=False), tok.encode(w, add_special_tokens=False)

        def lp(ctx_ids, target, fns=None):
            Pt.fns = fns or {}
            with torch.no_grad(): o = model(torch.tensor([ctx_ids + target], device=dev), use_cache=False, logits_to_keep=len(target) + 1)
            Pt.fns = {}
            lg = torch.log_softmax(o.logits[0].float(), -1)
            return float(sum(lg[r_, target[r_]] for r_ in range(len(target))))

        rec = {"instance_id": t["instance_id"], "arm": t["arm"], "v": v, "w": w, "n_mention_tokens": len(pos), "y": {}}
        rec["y"]["clean_v"], rec["y"]["clean_w"] = lp(prefix, vt), lp(prefix, wt)
        ptens = torch.tensor(pos)
        for F, idx in sets.items():
            for kind in ("struct", "random"):
                fns = {}
                for i in idx:
                    Q = torch.tensor(S[f"Q{i}"], device=dev); mu = torch.tensor(S[f"mu{i}"], device=dev)
                    if kind == "random":
                        gr = np.random.default_rng(int(hashlib.sha1(f"{t['instance_id']}|{i}".encode()).hexdigest()[:8], 16))
                        Q = torch.tensor(np.linalg.qr(gr.standard_normal(tuple(S[f"Q{i}"].shape)))[0], dtype=torch.float32, device=dev)
                    def fn(h, Q=Q, mu=mu):
                        x = h[ptens]; h[ptens] = x - ((x - mu) @ Q) @ Q.T; return h   # mean-replace on the subspace
                    fns[layers[i]] = fn
                rec["y"][f"erase_{kind}@{F}_v"] = lp(prefix, vt, fns)
            rec["y"]["zero_check"] = lp(prefix, vt, {layers[3]: lambda h: h})
        mr = [dict(x) for x in msgs[:k]]; mr[kshow] = {**mr[kshow], "content": re.sub(rf"(?<![\w./:\-]){re.escape(v)}(?![\w/\-])", w, content_of(mr[kshow]))}
        _, ids_r = render(tok, mr, tools, fam, a.think, False)
        if len(ids_r) + len(turn) <= a.max_tok:
            pre_r = ids_r + turn[:sp[0]]; rec["y"]["rewired_v"], rec["y"]["rewired_w"] = lp(pre_r, vt), lp(pre_r, wt)
        rows.append(rec)
        print(f"[{n_u + 1}/{len(units)}] {t['instance_id']} v={v} clean {rec['y']['clean_v']:.2f} erase@all {rec['y']['erase_struct@all_v']:.2f} "
              f"random@all {rec['y']['erase_random@all_v']:.2f} rewired {rec['y'].get('rewired_v', float('nan')):.2f}/{rec['y'].get('rewired_w', float('nan')):.2f}", flush=True)
    Pt.remove()
    json.dump({"model": a.model, "counts": dict(cnt), "n_candidates": len(cand), "units": rows}, open(a.out, "w"), indent=1, default=float)
    print("wrote", a.out, len(rows), "units", dict(cnt), flush=True)


# ------------------------------------------------------------------ statistics
def contrast(rows, fn, boot=2000):
    """per-unit values fn(row) -> mean, task-cluster bootstrap CI, sign-flip p over task means"""
    import numpy as np
    vals = [(r["instance_id"], fn(r)) for r in rows]; vals = [(g_, x) for g_, x in vals if x is not None and not math.isnan(x)]
    if len(vals) < 3: return {"n": len(vals), "error": "too few units"}
    g = np.array([v[0] for v in vals]); d = np.array([v[1] for v in vals], float)
    tm = np.array([d[g == k].mean() for k in np.unique(g)])
    return {"est": float(d.mean()), "n": len(d), "n_tasks": len(tm), "ci": tp.cluster_boot(lambda sel, cid=None: float(d[sel].mean()), g, boot),
            "p_signflip": signflip_p(tm), "sd_task_mean": float(tm.std(ddof=1)) if len(tm) > 1 else None}


def stats(a):
    out = {}
    if a.qa:
        R = json.load(open(a.qa)); rows = R["interchange"]; out["model"] = R["model"]; out["clean"] = R["clean"]; out["counts"] = R["counts"]
        conds = sorted({c for r in rows for c in r["y"]})
        # toward = movement of the margin toward the counterfactual answer; flip = the swap makes the answer the counterfactual one
        tw = lambda r, c: (r["y"][c] - r["clean"]) * r["sgn_cf"] if c in r["y"] else None
        out["toward_cf"] = {c: contrast(rows, lambda r, c=c: tw(r, c), a.boot) for c in conds}
        out["flip_rate"] = {c: contrast(rows, lambda r, c=c: float(r["y"][c] * r["sgn_cf"] > 0) if c in r["y"] else None, a.boot) for c in conds}
        out["minus_random"] = {}
        for c in conds:
            name, f = c.split("@")
            if name.startswith(("probe_dir", "das_r")):
                rk = "random_r1" if name == "probe_dir" else f"random_r{name[5:]}"
                out["minus_random"][c] = contrast(rows, lambda r, c=c, b=f"{rk}@{f}": None if c not in r["y"] or b not in r["y"] else tw(r, c) - tw(r, b), a.boot)
        out["zero_check_max_abs"] = max((abs(r["y"][c] - r["clean"]) for r in rows for c in r["y"] if c.startswith("self@")), default=None)
        if R.get("heads"):
            import numpy as np
            H = R["heads"]; base = H["clean_signed_margin"]; ids = H["held_instance_ids"]; hrows = []
            for k, v in H["ablate"].items():   # per item: drop(top-k) - mean drop(random k) = mean random margin - top-k margin
                if k.startswith("top"):
                    rnd = H["ablate"][f"random{k[3:]}"]
                    hrows.append((k, [{"instance_id": i_, "x": float(np.mean([r_[n] for r_ in rnd])) - t_} for n, (i_, t_) in enumerate(zip(ids, v))]))
            out["heads"] = {"importance_top20": H["importance_top20"],
                            "top_minus_random_drop": {k: contrast(rs, lambda r: r["x"], a.boot) for k, rs in hrows},
                            "accuracy": {k: (float(np.mean([x > 0 for x in v])) if k.startswith("top") else float(np.mean([[x > 0 for x in d] for d in v])))
                                         for k, v in H["ablate"].items()} | {"clean": float(np.mean([x > 0 for x in base]))}}
    if a.nav:
        R = json.load(open(a.nav)); rows = R["units"]; out["model"] = R["model"]; out["counts"] = R["counts"]; out["n_candidates"] = R["n_candidates"]
        y = lambda r, c: r["y"].get(c)
        out["navigate"] = {F: {"struct_drop": contrast(rows, lambda r: y(r, "clean_v") - y(r, f"erase_struct@{F}_v"), a.boot),
                               "random_drop": contrast(rows, lambda r: y(r, "clean_v") - y(r, f"erase_random@{F}_v"), a.boot),
                               "struct_minus_random": contrast(rows, lambda r: y(r, "erase_random@{F}_v".format(F=F)) - y(r, f"erase_struct@{F}_v"), a.boot)}
                           for F in (".44", ".64", ".78", "all")}
        out["rewire"] = contrast(rows, lambda r: None if "rewired_v" not in r["y"] else (y(r, "rewired_w") - y(r, "rewired_v")) - (y(r, "clean_w") - y(r, "clean_v")), a.boot)
        out["zero_check_max_abs"] = max((abs(y(r, "zero_check") - y(r, "clean_v")) for r in rows), default=None)
    json.dump(out, open(a.out, "w"), indent=1, default=float); print(json.dumps(out, default=float)[:1500])


# ------------------------------------------------------------------ selftest
def selftest():
    import numpy as np
    nodes = {"pkg/a.py": ("file", "a", "pkg/a.py", 1, 9), "pkg/a.py:Base": ("class", "Base", "pkg/a.py", 2, 4),
             "pkg/a.py:Base.run": ("function", "run", "pkg/a.py", 3, 4), "pkg/b.py": ("file", "b", "pkg/b.py", 1, 9),
             "pkg/b.py:helper": ("function", "helper", "pkg/b.py", 1, 2), "pkg/b.py:deep": ("function", "deep", "pkg/b.py", 4, 6)}
    edges = [("pkg/a.py", "pkg/a.py:Base", "contain"), ("pkg/a.py:Base", "pkg/a.py:Base.run", "contain"), ("pkg/b.py", "pkg/b.py:helper", "contain"),
             ("pkg/b.py", "pkg/b.py:deep", "contain"), ("pkg/a.py:Base.run", "pkg/b.py:helper", "invoke"), ("pkg/b.py:helper", "pkg/b.py:deep", "invoke"),
             ("pkg/a.py", "pkg/b.py", "import")]
    s = entity_spans("see pkg/a.py:Base.run.x and ./pkg/b.py:3: def deep and pkg/c.py:zz, pkg/a.py.", nodes)
    assert [x[2] for x in s] == ["pkg/a.py:Base.run", "pkg/b.py", "pkg/a.py"], s
    assert s[0][1] - s[0][0] == len("pkg/a.py:Base.run")
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "Issue: x"},
            {"role": "tool", "content": "[hop 1] pkg/a.py:Base.run --calls--> pkg/b.py:helper  def helper():\n[hop 2] pkg/b.py:helper --calls--> pkg/b.py:deep  def deep():"},
            {"role": "tool", "content": "pkg/a.py:Base.run --calls--> pkg/b.py:helper --calls--> pkg/b.py:deep  def deep():"}]
    E = shown_edges(msgs)
    assert [(u, v, r) for u, v, r, _ in E] == [("pkg/a.py:Base.run", "pkg/b.py:helper", "calls"), ("pkg/b.py:helper", "pkg/b.py:deep", "calls"),
                                               ("pkg/a.py:Base.run", "pkg/b.py:helper", "calls"), ("pkg/b.py:helper", "pkg/b.py:deep", "calls")], E
    assert shown_edges(msgs, 3) == E[:2]
    ents = ["pkg/a.py:Base.run", "pkg/b.py:helper", "pkg/b.py:deep", "pkg/a.py"]
    co, sl = cooccurrence(msgs, ents, nodes)
    assert co[0][1] == 2 and sl[0][1] == 1 and sl[0][2] == 1 and co[0][3] == 0 and co[1][2] == 2   # the closure line holds all three
    assert cooccurrence(msgs[:3], ents, nodes)[1][0][2] == 0                                          # before it: never on one line
    adj = adjacency(edges); assert bfs_dist(adj, "pkg/a.py:Base.run", ["pkg/b.py:deep", "pkg/a.py", "pkg/b.py"]) == {"pkg/b.py:deep": 2, "pkg/a.py": 2, "pkg/b.py": 2}
    assert bfs_dist(adjacency(edges, {"invoke"}), "pkg/a.py:Base.run", ["pkg/a.py"]) == {"pkg/a.py": CAP_DIST + 1}
    t = {"ents": ents, "kinds": [nodes[e][0] for e in ents], "last_pos": [10, 20, 30, 40], "n_mentions": [2, 2, 1, 1], "co_msg": co, "same_line": sl,
         "shown": [list(x) for x in E]}
    lab = true_labels(t, (nodes, edges), {})
    assert lab["adj_nc"][0][1] == 1 and lab["adj_nc"][0][3] == 0 and lab["adj_all"][0][3] == 0 and lab["dist"][0][2] == 2 and lab["etype"]["0,1"] == "invoke"
    S, Dm = shown_matrix(t); assert S[0][1] == 1 and S[1][2] == 1 and S[0][2] == 0 and Dm[0][2] == 2 and Dm[0][3] == CAP_DIST + 1
    cv_ = covariates(t, 0, 3); assert len(cv_) == len(COV_NAMES) and cv_[0] == 1.0 and cv_[1] == 1.0 and cv_[6] == 0.0, cv_
    assert covariates(t, 0, 1)[6] == 1.0 and contains_by_name("pkg/a.py:Base", "pkg/a.py:Base.run") and not contains_by_name("pkg/a.py:B", "pkg/a.py:Base")
    # isomorphic relabelling keeps each trajectory's edge count
    from types import SimpleNamespace
    I, J = zip(*[(i, j) for i in range(6) for j in range(i + 1, 6)]); y = np.array([1 if (i, j) in ((0, 1), (1, 2), (3, 4)) else 0 for i, j in zip(I, J)])
    D = SimpleNamespace(y=y, ti=np.zeros(len(y), int), i=np.array(I), j=np.array(J))
    y2 = relabel_iso(D, np.random.default_rng(0)); assert y2.sum() == y.sum() and sorted(np.bincount(np.r_[np.array(I)[y2 == 1], np.array(J)[y2 == 1]], minlength=6)) == sorted(np.bincount(np.r_[np.array(I)[y == 1], np.array(J)[y == 1]], minlength=6))
    # interchange algebra
    import torch
    h = torch.tensor([[1.0, 2.0], [3.0, 5.0], [0.0, 0.0]])
    assert torch.allclose(swap_fn(None, 0, 1)(h.clone())[:2], torch.tensor([[3.0, 5.0], [1.0, 2.0]]))
    Pm = torch.tensor([[1.0, 0.0], [0.0, 0.0]]); hh = swap_fn(Pm, 0, 1)(h.clone()); assert torch.allclose(hh[0], torch.tensor([3.0, 2.0])) and torch.allclose(hh[1], torch.tensor([1.0, 5.0]))
    assert torch.allclose(swap_fn(None, 0, 0)(h.clone()), h)
    # structural probe recovers a planted metric
    rng = np.random.default_rng(0); Zt = rng.standard_normal((60, 2)); Hs = np.c_[Zt, rng.standard_normal((60, 6)) * .1]
    Ii, Jj = zip(*[(i, j) for i in range(60) for j in range(i + 1, 60)]); Ii, Jj = np.array(Ii), np.array(Jj)
    dd = ((Zt[Ii] - Zt[Jj]) ** 2).sum(1); B, mu, sd = fit_struct(Hs, Ii, Jj, dd, rank=2, epochs=400, lr=.05)
    from scipy.stats import spearmanr
    assert spearmanr(struct_pred(B, mu, sd, Hs, Ii, Jj), dd)[0] > .9
    # follow events: an entity shown as a graph neighbour and then queried
    fm = [{"role": "system", "content": "s"}, {"role": "user", "content": "Issue: x"},
          {"role": "assistant", "tool_calls": [{"function": {"name": "graph_neighbors", "arguments": '{"entity": "pkg/a.py:Base.run"}'}}]},
          {"role": "tool", "content": "[hop 1] pkg/a.py:Base.run --calls--> pkg/b.py:helper  def helper():"},
          {"role": "assistant", "tool_calls": [{"function": {"name": "graph_neighbors", "arguments": '{"entity": "pkg/b.py:helper"}'}}]}]
    assert follow_events(fm, nodes) == [(4, 0, "pkg/b.py:helper", 3)]
    assert hop1_lines("[hop 1] a.py:f --calls--> b.py:g  def g():\n[hop 2] b.py:g --calls--> c.py:h  x") == [("a.py:f", "calls", "b.py:g")]
    # controlled items on a toy repository
    import loc_agent as la
    files = {"pkg/__init__.py": "", "pkg/a.py": "from pkg.b import helper\nclass Base:\n    def run(self):\n        return helper()\n",
             "pkg/b.py": "def helper():\n    return deep()\n\ndef deep():\n    x = 1\n    return x\n",
             "pkg/c.py": "from pkg.d import tool\ndef main():\n    return tool()\n", "pkg/d.py": "def tool():\n    return 2\n"}
    its = qa_items_for(la.Repo(files), "t1", "o/r", random.Random(0), n_per=2)
    assert its and all(it["messages"][-1]["role"] == "user" for it in its)
    o1 = [it for it in its if it["type"] == "open1"]
    for it in o1:
        ctx = " ".join(content_of(m) for m in it["messages"][:-1])
        assert it["y"] in ctx and it["cf"] in ctx and it["answer"] != it["cf_answer"]
    print("graphrep selftest OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    e = sp.add_parser("extract"); [e.add_argument(f"--{k}", required=True) for k in ("model", "traces", "graphs", "out")]
    e.add_argument("--results"); e.add_argument("--n", type=int, default=1000); e.add_argument("--max-tok", type=int, default=24000)
    e.add_argument("--device", default="cuda"); e.add_argument("--dtype", help="torch dtype, e.g. float32 (default: bf16 on GPU)"); e.add_argument("--random-init", action="store_true"); e.add_argument("--think", action="store_true")
    z = sp.add_parser("analyze"); z.add_argument("--inputs", nargs="+", required=True); z.add_argument("--graphs", required=True)
    z.add_argument("--out", required=True); z.add_argument("--subspaces"); z.add_argument("--reps", type=int, default=10)
    z.add_argument("--perms", type=int, default=20); z.add_argument("--boot", type=int, default=2000); z.add_argument("--struct-epochs", type=int, default=300)
    z.add_argument("--core", action="store_true", help="primary estimands only (no per-depth, no all-edge-type variant)")
    q = sp.add_parser("qa-build"); [q.add_argument(f"--{k}", required=True) for k in ("data", "repos", "graphs", "out")]; q.add_argument("--items", type=int, default=400)
    r = sp.add_parser("qa-run"); [r.add_argument(f"--{k}", required=True) for k in ("model", "items", "out")]
    r.add_argument("--device", default="cuda"); r.add_argument("--dtype", help="torch dtype, e.g. float32 (default: bf16 on GPU)"); r.add_argument("--max-tok", type=int, default=12000)
    r.add_argument("--das", action="store_true"); r.add_argument("--das-ranks", type=int, nargs="+", default=[1, 4, 16])
    r.add_argument("--das-epochs", type=int, default=3); r.add_argument("--das-lr", type=float, default=1e-3)
    r.add_argument("--heads", action="store_true"); r.add_argument("--max-head-params", type=float, default=9e9)
    r.add_argument("--head-items", type=int, default=60); r.add_argument("--head-k", type=int, nargs="+", default=[1, 4, 16])
    r.add_argument("--head-random-draws", type=int, default=5); r.add_argument("--eval-train", action="store_true")
    r.add_argument("--head-method", choices=["attribution", "exact"], default="attribution")
    r.add_argument("--grad-max-tok", type=int, default=2500, help="questions longer than this are left out of the gradient passes (DAS, attribution)")
    r.add_argument("--head-verify", type=int, default=40, help="attribution shortlist: these top heads are ablated exactly and ranked by that")
    r.add_argument("--das-depths", nargs="+", help="relative depths for DAS, e.g. .44 .64 .78 (default: all probe depths .22-.89)")
    n = sp.add_parser("navigate"); [n.add_argument(f"--{k}", required=True) for k in ("model", "traces", "graphs", "subspaces", "out")]
    n.add_argument("--results"); n.add_argument("--units", type=int, default=300); n.add_argument("--device", default="cuda"); n.add_argument("--dtype")
    n.add_argument("--max-tok", type=int, default=24000); n.add_argument("--think", action="store_true")
    s = sp.add_parser("stats"); s.add_argument("--qa"); s.add_argument("--nav"); s.add_argument("--out", required=True); s.add_argument("--boot", type=int, default=2000)
    sp.add_parser("selftest")
    a = ap.parse_args()
    {"extract": extract, "analyze": analyze, "qa-build": qa_build, "qa-run": qa_run, "navigate": navigate, "stats": stats,
     "selftest": lambda _: selftest()}[a.cmd](a)

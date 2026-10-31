"""PR5 (topology vs value) and PR6 (causal patching) for the tool-call dependency probe (DESIGN 7.7, 8).

perturb  per sampled trajectory, at its median call m with a rule-B dependent: (a) value swap = the shared value in
         output_m replaced by another valid id / path / name of the same kind from the task's code graph; (b) structural =
         output_m replaced by the tool's empty response. Writes perturbed traces (all generated tokens unchanged) for
         `tooldag_probe.py extract --ids`.
pr5      paired change of the (m, j) edge score and of the decoded graph, clean vs each perturbation, scored by the
         fold model that held the task out.
pr6      interchange interventions. Patch site: the token closing tool response m (the first position that has read
         output_m). Conditions per source call m and each rule-B dependent j: clean; at depths .44/.64/.78 the structural
         donor (treatment), a norm-matched random direction, the value-swap donor, resample ablation (same tool type,
         another trajectory), the structural donor of a non-source response at its own closing token; the structural
         donor at depth 0 (a zero check); dose-response h + a (h_donor - h), a in {.25, .5, .75}, at depth .64.
         Outcomes: Y1 call vectors at j's boundary (-> probe edge score), Y2 teacher-forced log-probability of the
         dependent value's tokens in call j, Y3 whether the greedy call at j's turn changes (first dependent only).
pr6stats statistics per depth and control: task-cluster sign-flip p and bootstrap CI; dose-response mixed model.
  python tooldag_causal.py perturb  --npz P1.npz --traces T --graphs G --out DIR
  python tooldag_causal.py pr5      --clean P1.npz --value V.npz --struct S.npz --units DIR/units.json --out OUT.json
  python tooldag_causal.py pr6      --model M --npz P1.npz --traces T --results R --graphs G --out OUT.npz [--units 150]
  python tooldag_causal.py pr6stats --clean P1.npz --pr6 OUT.npz --out OUT.json
  python tooldag_causal.py h6       --model M --npz P1.npz --traces T --results R --graphs G --out H6.json [--units 400]
  python tooldag_causal.py h6stats  --h6 H6.json --out OUT.json
  python tooldag_causal.py selftest
h6 / h6stats: Paper B H6, the causal test of the tool-output probe (see the H6 block below)."""
import argparse, collections, copy, gzip, hashlib, json, math, os, pickle, random, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tooldag_probe as tp
from analysis_behaviour import signflip_p
from loc_agent import ARMS, tool_schema

EMPTY = {"grep": "no matches", "semantic_search": "no matches", "find_entity": "no entity with that name",
         "graph_neighbors": "no neighbours", "read_file": "no such file: {path}", "list_dir": "no .py files under {path!r}"}
DEPTHS6 = (".44", ".64", ".78")   # condition names use these labels: struct@.44, random@.64, ..., struct@0, dose0.25@.64
ALPHAS = (.25, .5, .75)


def call_sites(msgs):
    """per answered non-submit call, in calls_of order: (assistant message index, index among the turn's non-submit
    calls, tool message index, tool name, parsed arguments)"""
    out, pending = [], {}
    for k, m in enumerate(msgs[2:], 2):
        for n_, c in enumerate([c for c in m.get("tool_calls") or [] if c["function"]["name"] != "submit"]):
            pending[c.get("id", c["function"]["name"])] = len(out)
            a = c["function"]["arguments"]
            try: a = json.loads(a) if isinstance(a, str) else a
            except json.JSONDecodeError: a = {}
            out.append([k, n_, None, c["function"]["name"], a if isinstance(a, dict) else {}])
        if m["role"] == "tool":
            i = pending.get(m.get("tool_call_id"))
            if i is not None: out[i][2] = k
    return [tuple(x) for x in out if x[2] is not None]


def witness_value(out_m, args_j, issue):
    """the longest value of call j's arguments credited by rule B to output_m"""
    vs = [v for v in tp.str_values(args_j) if tp.bounded(v, out_m) and not tp.bounded(v, issue)]
    return max(vs, key=len) if vs else None


def load_graph(graphs, iid):
    p = graphs and os.path.join(graphs, iid + ".pkl.gz")
    return pickle.loads(gzip.decompress(open(p, "rb").read()))[0] if p and os.path.exists(p) else None


def swap_value(v, nodes, text, rng):
    """another valid value of the same kind from the task's code graph: a file path for a path, an entity id for an id,
    a definition's short name otherwise; never v itself and never a string already in text"""
    if v in nodes and nodes[v][0] == "file" or v.endswith(".py"): pool = [n for n, x in nodes.items() if x[0] == "file"]
    elif ":" in v: pool = [n for n, x in nodes.items() if x[0] != "file"]
    else: pool = sorted({x[1] for x in nodes.values() if x[0] != "file"})
    pool = sorted(p for p in pool if p != v and len(p) >= 4 and p not in text)
    return rng.choice(pool) if pool else None


def replace_bounded(text, v, v2):
    return re.sub(rf"(?<![\w./:\-]){re.escape(v)}(?![\w/\-])", lambda _: v2, text)


def perturbed(msgs, site, kind, v=None, v2=None):
    """a copy of msgs with call `site`'s tool output perturbed; every other message unchanged"""
    m2 = copy.deepcopy(msgs); k, _, tk, name, args = site
    if kind == "struct": m2[tk]["content"] = EMPTY.get(name, "no matches").format(path=str(args.get("path", "")))
    else: m2[tk]["content"] = replace_bounded(m2[tk]["content"], v, v2)
    return m2


def unit_rng(*key): return random.Random(int(hashlib.sha1(json.dumps(key).encode()).hexdigest()[:12], 16))


def load_npz_meta(path):
    import numpy as np
    z = np.load(path, allow_pickle=True); return z, json.loads(str(z["meta"]))


# ------------------------------------------------------------------ PR5
def perturb(a):
    _, M = load_npz_meta(a.npz)
    traces = {(t["instance_id"], t["arm"]): t for t in map(json.loads, open(a.traces))}
    os.makedirs(a.out, exist_ok=True); units, cnt = [], collections.Counter()
    with open(os.path.join(a.out, "value.jsonl"), "w") as fv, open(os.path.join(a.out, "struct.jsonl"), "w") as fs:
        for t in M["trajs"]:
            B = {tuple(e) for e in t["B"]}; srcs = sorted({i for i, _ in B})
            if not srcs: cnt["no_dependency"] += 1; continue
            n = t["n_calls"]; m = min(srcs, key=lambda i: (abs(i - (n - 1) / 2), i))   # the median call with a dependent
            j = min(jj for i, jj in B if i == m)
            tr = traces[(t["instance_id"], t["arm"])]; sites = call_sites(tr["messages"])
            v = witness_value(t["outputs"][m], t["args"][j], t["issue"])
            nodes = load_graph(a.graphs, t["instance_id"])
            v2 = swap_value(v, nodes, t["outputs"][m], unit_rng(t["instance_id"], t["arm"], m)) if nodes and v else None
            if v2 is None: cnt["no_swap_value"] += 1; continue
            for f, kind in ((fv, "value"), (fs, "struct")):
                f.write(json.dumps({**tr, "messages": perturbed(tr["messages"], sites[m], kind, v, v2), "pr5": {"m": m, "j": j, "kind": kind}}) + "\n")
            units.append({"instance_id": t["instance_id"], "arm": t["arm"], "m": m, "j": j, "value": v, "swap": v2})
    with open(os.path.join(a.out, "ids.txt"), "w") as f: f.writelines(f"{u['instance_id']} {u['arm']}\n" for u in units)
    json.dump(units, open(os.path.join(a.out, "units.json"), "w"), indent=1)
    print(f"PR5 units {len(units)}; skipped {dict(cnt)} -> {a.out}")


def _offsets(M):
    off, out = 0, {}
    for t in M["trajs"]: out[(t["instance_id"], t["arm"])] = (off, t["n_calls"]); off += t["n_calls"]
    return out


def pr5(a):
    import numpy as np
    D = tp.pair_data(a.clean, "B"); oof, models = tp.cv(D, tp.PRIMARY, return_models=True)
    units = json.load(open(a.units)); offc = _offsets(D.M)
    from sklearn.metrics import precision_recall_curve
    pr, rc, th = precision_recall_curve(D.y, oof); f1 = 2 * pr * rc / np.maximum(pr + rc, 1e-12)
    thr = float(th[np.argmax(f1[:-1])])                  # F1-optimal threshold of the clean out-of-fold scores
    out = {"threshold": thr, "n_units": len(units)}
    for kind, path in (("value", a.value), ("struct", a.struct)):
        Dp = tp.pair_data(path, "B"); offp = _offsets(Dp.M); rows = []
        for ui, u in enumerate(units):
            key = (u["instance_id"], u["arm"])
            if key not in offp or key not in offc: continue
            (oc, n), (op, n2) = offc[key], offp[key]
            assert n == n2, key
            f = next(f for te, f in models if u["instance_id"] in te)
            I = np.array([i for j in range(n) for i in range(j)]); J = np.array([j for j in range(n) for i in range(j)])
            P = np.array([[i, j, j - i, n, j / n] for i, j in zip(I, J)], float)
            sc, sp = f(D.H, oc + I, oc + J, P), f(Dp.H, op + I, op + J, P)
            e = int(np.where((I == u["m"]) & (J == u["j"]))[0][0])
            rows.append((u["instance_id"], sp[e] - sc[e], int(((sc > thr) != (sp > thr)).sum()), ui))
        g = np.array([r[0] for r in rows]); d_edge = np.array([r[1] for r in rows]); d_graph = np.array([r[2] for r in rows], float)
        res = {"n": len(rows)}
        for nm, d in (("edge_score_change", d_edge), ("graph_symdiff", d_graph)):
            res[nm] = {"mean": float(d.mean()), "sd": float(d.std(ddof=1)), "cohens_d": float(d.mean() / (d.std(ddof=1) + 1e-12)),
                       "ci": tp.cluster_boot(lambda sel, cid, d=d: float(d[sel].mean()), g, a.boot)}
        out[kind] = res; out[f"_{kind}_rows"] = rows
    if "value" in out and "struct" in out:   # PR2 criterion: |value-swap change| < half the |structural change|, CIs separated
        rv = {r[3]: r for r in out.pop("_value_rows")}; rs = {r[3]: r for r in out.pop("_struct_rows")}
        both = sorted(set(rv) & set(rs))           # units present in both perturbations, paired
        dv, ds = np.array([rv[k][1] for k in both]), np.array([rs[k][1] for k in both]); g = np.array([rs[k][0] for k in both])
        stat = lambda sel, cid=None: 0.5 * abs(ds[sel].mean()) - abs(dv[sel].mean())
        ci = tp.cluster_boot(stat, g, a.boot)
        out["criterion_half_struct_minus_value"] = {"est": float(stat(np.arange(len(both)))), "ci": ci, "met": ci[0] > 0, "n_units": len(both)}
    json.dump(out, open(a.out, "w"), indent=1, default=float); print(json.dumps(out, default=float)[:1500])


# ------------------------------------------------------------------ PR6
class Patcher:
    """forward hooks on the text decoder: PATCH = (layer, relative position(s), fn), or a list of them, replaces residuals
    during the next chunk forward; CAP = relative positions captured at the given layers"""
    def __init__(self, model, layers_needed):
        self.emb, self.blocks = tp.decoder(model); self.L = len(self.blocks)
        self.patch, self.cap_pos, self.cap_layers, self.cap = None, None, layers_needed, {}
        self.hs = [self.emb.register_forward_hook(self._hook(0))] + [b.register_forward_hook(self._hook(l + 1)) for l, b in enumerate(self.blocks)]

    def _hook(self, l):
        def f(_, __, out):
            h = out[0] if isinstance(out, tuple) else out
            for p in (self.patch if isinstance(self.patch, list) else [self.patch] if self.patch is not None else []):
                if p[0] == l: _, rel, fn = p; h[0, rel] = fn(h[0, rel].float()).to(h.dtype).to(h.device)
            if self.cap_pos is not None and l in self.cap_layers:
                self.cap[l] = h[0, self.cap_pos].float().cpu()
        return f

    def remove(self):
        for h in self.hs: h.remove()


def find_nth(seq, token, n):
    """position of the n-th (0-based) occurrence of token in seq, or None"""
    c = -1
    for i, x in enumerate(seq):
        if x == token:
            c += 1
            if c == n: return i
    return None


def value_span(tok, turn, start, end, v):
    """minimal [s, e) within turn[start:end] whose decoded text contains v"""
    best = None
    for s in range(start, end):
        for e in range(s + 1, end + 1):
            if v in tok.decode(turn[s:e]):
                if best is None or e - s < best[1] - best[0]: best = (s, e)
                break
    return best


def pr6(a):
    import numpy as np, torch
    from transformers import AutoTokenizer, DynamicCache
    fam = tp.family_of(a.model); tok = AutoTokenizer.from_pretrained(a.model)
    end_id = tok.convert_tokens_to_ids(tp.FAMILY[fam]["call_end"]); resp_id = tok.convert_tokens_to_ids(tp.FAMILY[fam]["resp_end"])
    _, M = load_npz_meta(a.npz)
    traces = {(t["instance_id"], t["arm"]): t for t in map(json.loads, open(a.traces))}
    res = {(r["instance_id"], r["arm"]): r for r in map(json.loads, open(a.results))} if a.results else {}
    cand = [(ti, i) for ti, t in enumerate(M["trajs"]) for i in sorted({e[0] for e in t["B"]})]
    units = random.Random(0).sample(cand, min(a.units, len(cand)))
    model = tp.load_lm(a.model, a.device); L = len(tp.decoder(model)[1])
    lay = {f: round(float(f) * L) for f in ("0",) + DEPTHS6}; probe_layers = tp.layer_ids(L)
    P = Patcher(model, set(probe_layers) | set(lay.values()))
    conds = ["clean"] + [f"{c}@{f}" for f in DEPTHS6 for c in ("struct", "random", "value", "resample", "nonsource")] + \
            ["struct@0"] + [f"dose{al}@.64" for al in ALPHAS]
    cnt = collections.Counter()
    render = lambda msgs, tools: tp.ids_of(tok.apply_chat_template(tp.server_msgs(msgs, fam), tools=tools, enable_thinking=a.think,
                                                                     tokenize=True, add_generation_prompt=False))
    dev = model.device

    def residual_at(seq, pos):
        """residuals at seq[pos] for the patch layers, from a fresh forward of seq[:pos + 1]"""
        P.patch, P.cap_pos, P.cap = None, torch.tensor([pos]), {}
        with torch.no_grad(): model(torch.tensor([seq[:pos + 1]], device=dev), use_cache=False, logits_to_keep=1)
        out = {f: P.cap[l][0] for f, l in lay.items()}; P.cap_pos = None; return out   # keyed by depth label

    # pass 1: per unit, the clean sequences, sites and donor residuals
    prepared = []
    for ui, (ti, m) in enumerate(units):
        t = M["trajs"][ti]; tr = traces[(t["instance_id"], t["arm"])]; msgs = tr["messages"]
        tools = [tool_schema(x) for x in ARMS[t["arm"]] + ["submit"]]; sites = call_sites(msgs)
        if len(sites) != t["n_calls"]: cnt["site_mismatch"] += 1; continue
        prep = tp.prepare(tok, tr, res.get((t["instance_id"], t["arm"])), fam, a.think, False, end_id, collections.Counter())
        if prep is None: cnt["render_fail"] += 1; continue
        V = {k: (Hk, turn, ng) for k, Hk, turn, _, ng in prep[0]}
        B = {tuple(e) for e in t["B"]}; clo = set(B)
        for _ in range(t["n_calls"]): clo |= {(x, z) for (x, y) in clo for (y2, z) in B if y == y2}
        tool_ord = {k: n_ for n_, k in enumerate(k for k, x in enumerate(msgs) if x["role"] == "tool")}
        deps = []
        for j in sorted(jj for i, jj in B if i == m):
            kj, posj = sites[j][0], sites[j][1]
            if kj not in V: continue
            Hk, turn, ng = V[kj]
            ends = [i for i, x in enumerate(turn) if x == end_id and i + 1 < len(turn)]
            nonsub = [e for e, c in zip(ends, msgs[kj].get("tool_calls") or []) if c["function"]["name"] != "submit"]
            if posj >= len(nonsub) or len(Hk) + len(turn) > a.max_tok: cnt["j_skipped"] += 1; continue
            if Hk.count(resp_id) != sum(1 for x in msgs[:kj] if x["role"] == "tool"): cnt["resp_count_mismatch"] += 1; continue
            v = witness_value(t["outputs"][m], t["args"][j], t["issue"])
            start = nonsub[posj - 1] + 1 if posj else ng
            span = value_span(tok, turn, start, nonsub[posj], v) if v else None
            if span is None: cnt["no_value_span"] += 1; continue
            deps.append({"j": j, "S": Hk + turn, "nH": len(Hk), "ng": ng, "b": len(Hk) + nonsub[posj] + 1,
                         "span": (len(Hk) + span[0], len(Hk) + span[1]), "kj": kj})
        if not deps: cnt["no_dependent_usable"] += 1; continue
        S0 = deps[0]["S"]; p = find_nth(S0, resp_id, tool_ord[sites[m][2]])
        nodes = load_graph(a.graphs, t["instance_id"])
        v0 = witness_value(t["outputs"][m], t["args"][deps[0]["j"]], t["issue"])
        v2 = swap_value(v0, nodes, t["outputs"][m], unit_rng(t["instance_id"], t["arm"], m)) if nodes and v0 else None
        kj0 = deps[0]["kj"]
        donor = {}
        for kind, site_c, vv in (("struct", m, None), ("value", m, v2)):
            if kind == "value" and vv is None: continue
            md = perturbed(msgs, sites[site_c], kind, v0, vv); Hd = render(md[:kj0], tools)
            pd = find_nth(Hd, resp_id, tool_ord[sites[site_c][2]]); donor[kind] = residual_at(Hd, pd)
        ns = [c for c in range(deps[0]["j"]) if c != m and (c, deps[0]["j"]) not in clo and sites[c][2] < kj0]
        mp = unit_rng(t["instance_id"], t["arm"], m, "nonsource").choice(ns) if ns else None
        pp = None
        if mp is not None:
            md = perturbed(msgs, sites[mp], "struct"); Hd = render(md[:kj0], tools)
            donor["nonsource"] = residual_at(Hd, find_nth(Hd, resp_id, tool_ord[sites[mp][2]]))
            pp = find_nth(S0, resp_id, tool_ord[sites[mp][2]])
        prepared.append({"ui": ui, "ti": ti, "m": m, "t": t, "deps": deps, "p": p, "pp": pp, "mp": mp, "donor": donor,
                         "clean_h": residual_at(S0, p), "tool": sites[m][3], "value": v0, "swap": v2})
        if (ui + 1) % 10 == 0: print(f"[pass 1 {ui + 1}/{len(units)}] {dict(cnt)}", flush=True)

    bank = collections.defaultdict(list)                  # resample ablation: clean residuals of same-tool responses
    for u in prepared: bank[u["tool"]].append((u["t"]["instance_id"], u["clean_h"]))

    def cond_fn(u, c):
        """-> (layer, site, replacement fn) or None (clean / unavailable)"""
        if c == "clean": return None
        name, f = c.split("@")
        h0 = u["clean_h"]
        if name == "struct": d = u["donor"]["struct"][f]; return lay[f], u["p"], lambda h: d.to(h.device)
        if name.startswith("dose"):
            al = float(name[4:]); d = u["donor"]["struct"][f]; return lay[f], u["p"], lambda h: h + al * (d.to(h.device) - h)
        if name == "random":
            gen = torch.Generator().manual_seed(int(hashlib.sha1(f"{u['ui']}{f}".encode()).hexdigest()[:8], 16))
            r = torch.randn(h0[f].shape, generator=gen); r = r / r.norm() * (u["donor"]["struct"][f] - h0[f]).norm()
            return lay[f], u["p"], lambda h: h + r.to(h.device)
        if name == "value":
            if "value" not in u["donor"]: return "na"
            d = u["donor"]["value"][f]; return lay[f], u["p"], lambda h: d.to(h.device)
        if name == "resample":
            pool = [x for x in bank[u["tool"]] if x[0] != u["t"]["instance_id"]]
            if not pool: return "na"
            d = unit_rng(u["ui"], "resample").choice(pool)[1][f]; return lay[f], u["p"], lambda h: d.to(h.device)
        if name == "nonsource":
            if u["pp"] is None: return "na"
            d = u["donor"]["nonsource"][f]; return lay[f], u["pp"], lambda h: d.to(h.device)

    # pass 2: every condition, from a cached clean prefix that ends before every patch site
    out_units, Y1, Y2, Y3 = [], [], [], []
    for n_u, u in enumerate(prepared):
        c0 = min(x for x in (u["p"], u["pp"]) if x is not None)
        cache = DynamicCache(); S0 = u["deps"][0]["S"]
        with torch.no_grad():
            P.patch, P.cap_pos = None, None
            model(torch.tensor([S0[:c0]], device=dev), past_key_values=cache, use_cache=True, logits_to_keep=1)
        y1 = np.full((len(u["deps"]), len(conds), len(probe_layers), P.emb.embedding_dim), np.nan, dtype="float16")
        y2 = np.full((len(u["deps"]), len(conds)), np.nan); y3 = np.full(len(conds), np.nan); texts = {}
        for ci, c in enumerate(conds):
            spec = cond_fn(u, c)
            if spec == "na": continue
            for di, dpd in enumerate(u["deps"]):
                S = dpd["S"]
                if S[:c0] != S0[:c0]: continue
                chunk = S[c0:dpd["b"] + 1]; s0, s1 = dpd["span"]
                keep = len(chunk) - (s0 - 1 - c0)
                P.patch = None if spec is None else (spec[0], spec[1] - c0, spec[2])
                P.cap_pos, P.cap = torch.tensor([dpd["b"] - c0]), {}
                with torch.no_grad():
                    o = model(torch.tensor([chunk], device=dev), past_key_values=cache, use_cache=True, logits_to_keep=keep)
                lg = torch.log_softmax(o.logits[0].float(), -1)          # row r predicts chunk position (len - keep + r + 1)
                tgt = S[s0:s1]; rows = [s - 1 - c0 - (len(chunk) - keep) for s in range(s0, s1)]
                y2[di, ci] = float(sum(lg[r_, t_] for r_, t_ in zip(rows, tgt)))
                y1[di, ci] = np.stack([P.cap[l][0].numpy() for l in probe_layers]).astype("float16")
                P.patch, P.cap_pos = None, None; tp.crop_to(cache, c0)
            dpd = u["deps"][0]; S = dpd["S"]                  # Y3: greedy call at the first dependent's turn
            P.patch = None if spec is None else (spec[0], spec[1] - c0, spec[2])
            with torch.no_grad():
                o = model(torch.tensor([S[c0:dpd["nH"] + dpd["ng"]]], device=dev), past_key_values=cache, use_cache=True, logits_to_keep=1)
                P.patch = None; gen = []
                for _ in range(a.decode_tokens):
                    nt = int(o.logits[0, -1].argmax()); gen.append(nt)
                    if nt == end_id or nt in (tok.eos_token_id,): break
                    o = model(torch.tensor([[nt]], device=dev), past_key_values=cache, use_cache=True)
            texts[c] = tok.decode(gen); tp.crop_to(cache, c0)
        for ci, c in enumerate(conds):
            if c in texts: y3[ci] = float(texts[c] != texts["clean"])
        Y1.append(y1); Y2.append(y2); Y3.append(y3)
        out_units.append({"instance_id": u["t"]["instance_id"], "arm": u["t"]["arm"], "traj_index": u["ti"], "m": u["m"],
                          "js": [d["j"] for d in u["deps"]], "tool": u["tool"], "nonsource": u["mp"], "value": u["value"],
                          "swap": u["swap"], "decoded": texts})
        print(f"[pass 2 {n_u + 1}/{len(prepared)}] {u['t']['instance_id']} m={u['m']} js={[d['j'] for d in u['deps']]}", flush=True)
    P.remove()
    np.savez_compressed(a.out, Y1=np.array(Y1, dtype=object), Y2=np.array(Y2, dtype=object), Y3=np.array(Y3),
                        meta=json.dumps({"model": a.model, "conds": conds, "probe_layers": probe_layers, "patch_layers": lay,
                                         "counts": dict(cnt), "units": out_units, "n_sampled": len(units)}))
    print("wrote", a.out, len(out_units), "units", dict(cnt), flush=True)


def pr6stats(a):
    import numpy as np, pandas as pd
    D = tp.pair_data(a.clean, "B"); _, models = tp.cv(D, tp.PRIMARY, return_models=True); offc = _offsets(D.M)
    z, M = load_npz_meta(a.pr6); conds = M["conds"]; ci_ = {c: k for k, c in enumerate(conds)}
    rows = []                                             # one row per (unit, j, condition)
    for u, y1, y2, y3 in zip(M["units"], z["Y1"], z["Y2"], z["Y3"]):
        oc, n = offc[(u["instance_id"], u["arm"])]
        f = next(f for te, f in models if u["instance_id"] in te)
        for di, j in enumerate(u["js"]):
            for c in conds:
                k = ci_[c]
                if np.isnan(y2[di, k]): continue
                H2 = np.vstack([D.H[oc + u["m"]], y1[di, k].astype("float32").mean(0)])
                s = float(f(H2, np.array([0]), np.array([1]), np.array([[u["m"], j, j - u["m"], n, j / n]], float))[0])
                rows.append({"task": u["instance_id"], "pair": f"{u['instance_id']}|{u['arm']}|{u['m']}|{j}", "first": di == 0,
                             "cond": c, "Y1": s, "Y2": float(y2[di, k]), "Y3": float(y3[k]) if di == 0 else np.nan})
    R = pd.DataFrame(rows); out = {"n_units": len(M["units"]), "n_pairs": int(R.pair.nunique()), "counts": M["counts"]}
    W = {y: R.pivot_table(index=["task", "pair"], columns="cond", values=y) for y in ("Y1", "Y2", "Y3")}
    for y, Wy in W.items():
        res = {}
        if "clean" in Wy and "struct@.64" in Wy:
            eff = (Wy["clean"] - Wy["struct@.64"]).dropna()
            res["treatment_effect_vs_clean@.64"] = float(eff.mean())
        for f in DEPTHS6:
            tr = f"struct@{f}"
            if tr not in Wy: continue
            for c in ("random", "value", "resample", "nonsource"):
                cc = f"{c}@{f}"
                if cc not in Wy: continue
                d = (Wy[cc] - Wy[tr]).dropna()                  # > 0: the treatment moves Y further down than the control
                if y == "Y3": d = -d                            # Y3 is 'changed' (1): the treatment should change it more
                if not len(d): continue
                tm = d.groupby(level=0).mean(); g = np.array(d.index.get_level_values(0)); dv = d.values
                res[f"{tr}_vs_{cc}"] = {"tau": float(dv.mean()), "n_pairs": int(len(dv)), "n_tasks": int(len(tm)),
                                        "ci": tp.cluster_boot(lambda sel, cid=None: float(dv[sel].mean()), g, a.boot),
                                        "p_signflip": signflip_p(tm.values)}
        if "struct@0" in Wy and "clean" in Wy: res["zero_check_depth0_max_abs"] = float((Wy["struct@0"] - Wy["clean"]).abs().max())
        out[y] = res
    try:                                                  # dose-response: drop in Y2 ~ alpha + (1 | pair), depth .64
        import statsmodels.formula.api as smf
        W2 = W["Y2"]; parts = []
        for al, c in ((0.0, "clean"), (.25, "dose0.25@.64"), (.5, "dose0.5@.64"), (.75, "dose0.75@.64"), (1.0, "struct@.64")):
            if c in W2: parts.append(pd.DataFrame({"pair": W2.index.get_level_values(1), "alpha": al, "drop": (W2["clean"] - W2[c]).values}))
        dd = pd.concat(parts).dropna()
        fit = smf.mixedlm("drop ~ alpha", dd, groups=dd["pair"]).fit()
        b, p2 = float(fit.params["alpha"]), float(fit.pvalues["alpha"])
        out["dose_response"] = {"slope": b, "p_one_sided": p2 / 2 if b > 0 else 1 - p2 / 2, "n_obs": int(len(dd))}
    except Exception as e:
        out["dose_response"] = {"error": repr(e)}
    json.dump(out, open(a.out, "w"), indent=1, default=float); print(json.dumps(out, default=float)[:2000])


# ------------------------------------------------------------------ H6 (Paper B design): causal test of the tool-output probe
# Unit: a correct episode and the first tool response in it that showed a gold definition (response m). Outcome Y: the
# teacher-forced log-probability of the submitted gold entry's tokens in the final submit call. Interventions on m:
#   erase@F    the probe's 'gold shown' direction v (fitted out of fold on the P1 closing-token states) is set to its
#              non-gold training mean m0 at every token of response m (content + closing), at the layer(s) of F:
#              h <- h - (v.h - m0) v. F = .44 / .64 / .78 (one layer) or all (depths .22 to .89 at once).
#   random@F   the same per-token shift magnitude along a random unit direction (control: any change of that size).
#   erase_close@all / random_close@all   the closing token only.   dose{a}@all   h <- h - a (v.h - m0) v, a = 0, .5, 2.
#   content_gold     response m replaced by the tool's empty output (how much the response matters at all).
#   content_nongold  the same for a response of the trajectory that showed no gold definition (control).
# Readout: (v.h - m0) / (m1 - m0) of response m's closing token at every probe depth, per condition (1 ~ gold-like).
H6_ALL = (1, 2, 3, 4, 5)                        # indices into tp.DEPTHS: .22, .44, .64, .78, .89
H6_ONE = {".44": 2, ".64": 3, ".78": 4}
H6_SETS = (".44", ".64", ".78", "all")
H6_DOSE = (0.0, .5, 2.0)
H6_PRIMARY = "all"                              # fixed after Paper B's pilot


def h6_conds():
    return (["clean"] + [f"{k}@{F}" for F in H6_SETS for k in ("erase", "random")] + ["erase_close@all", "random_close@all"]
            + [f"dose{al:g}@all" for al in H6_DOSE] + ["content_gold", "content_nongold"])


def gold_entry(msgs, gold, graph=None, any_entry=False):
    """(assistant message index of the last submit call, the first submitted entry that matches a gold definition under
    the nesting rule after the canonical repair) or None; any_entry=True (tests only): the first entry, gold or not"""
    from analysis_behaviour import repair, norm_path
    gf = [g for g in gold or [] if ":" in g]
    for k in range(len(msgs) - 1, -1, -1):
        sub = [c for c in msgs[k].get("tool_calls") or [] if c["function"]["name"] == "submit"]
        if not sub: continue
        args = sub[-1]["function"]["arguments"]
        try: args = json.loads(args) if isinstance(args, str) else args
        except json.JSONDecodeError: return None
        locs = args.get("locations") if isinstance(args, dict) else None
        locs = [str(x) for x in (locs if isinstance(locs, list) else [locs] if locs else [])]
        for e in locs[:10]:
            if any_entry and e.strip(): return k, e
            r = repair(e, graph[0], graph[3]) if graph else norm_path(e)
            if ":" in r and any(r == g or g.startswith(r + ".") or r.startswith(g + ".") for g in gf): return k, e
        return None
    return None


def erase_fn(v, m0, u, al=1.0):
    """h -> h - al (v.h - m0) u for each row (u = v: set the probe readout to m0; u random: the same shift elsewhere)"""
    def f(x):
        z = x.reshape(-1, x.shape[-1]); return (z - al * ((z @ v) - m0)[:, None] * u).reshape(x.shape)
    return f


def h6_directions(npz, k=5):
    """'gold shown' directions per task fold and probe depth, fitted on the closing-token states of the other folds'
    tasks (balanced logistic regression on standardised states; v = coef / sd, unit norm, in the raw residual space)
    -> (task -> fold, {fold: {depth index: (v, m0, m1, held-out AUROC) or None}})"""
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    Ds = {i: tp.response_data(npz, "gold", depth=i) for i in H6_ALL}
    g = Ds[H6_ALL[0]].g; tasks = sorted(set(g)); random.Random(0).shuffle(tasks)
    fold_of = {t: n % k for n, t in enumerate(tasks)}; fid = np.array([fold_of[x] for x in g], int)
    dirs = {}
    for f in range(k):
        tr, te = fid != f, fid == f
        for i, D in Ds.items():
            y = D.y
            if tr.sum() < 10 or len(set(y[tr])) < 2: dirs.setdefault(f, {})[i] = None; continue
            X = D.H[tr]; mu, sd = X.mean(0), X.std(0) + 1e-6
            clf = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit((X - mu) / sd, y[tr])
            v = clf.coef_[0] / sd; v = v / np.linalg.norm(v); pr = X @ v
            dirs.setdefault(f, {})[i] = (v.astype("float32"), float(pr[y[tr] == 0].mean()), float(pr[y[tr] == 1].mean()),
                                         tp.auc(D.H[te] @ v, y[te]) if te.any() else float("nan"))
    return fold_of, dirs


def h6(a):
    import numpy as np, torch
    from transformers import AutoTokenizer, DynamicCache
    from analysis_behaviour import Graphs
    fam = tp.family_of(a.model); tok = AutoTokenizer.from_pretrained(a.model)
    end_id = tok.convert_tokens_to_ids(tp.FAMILY[fam]["call_end"])
    ropen, rend = (tok.convert_tokens_to_ids(tp.FAMILY[fam][x]) for x in ("resp_open", "resp_end"))
    _, M = load_npz_meta(a.npz); layers = M["layers"]
    if len(layers) != len(tp.DEPTHS): raise SystemExit("probe depths share a layer on this model; H6 needs 7 distinct layers")
    traces = {(t["instance_id"], t["arm"]): t for t in map(json.loads, open(a.traces))}
    res = {(r["instance_id"], r["arm"]): r for r in map(json.loads, open(a.results))} if a.results else {}
    G = Graphs(a.graphs); fold_of, dirs = h6_directions(a.npz); cnt = collections.Counter()
    cand = []
    for ti, t in enumerate(M["trajs"]):
        shown = t.get("gold_shown")
        if shown is None and not a.relaxed: cnt["labels_unaligned"] += 1; continue
        shown = shown or [0] * t["n_calls"]
        if not a.relaxed and not tp.episode_correct(t, G): cnt["episode_not_correct"] += 1; continue
        gs = [q for q in range(t["n_calls"]) if shown[q] and t["response_captured"][q]]
        if a.relaxed and not gs: gs = [q for q in range(t["n_calls"]) if t["response_captured"][q]]
        if not gs: cnt["no_gold_response"] += 1; continue
        cand.append((ti, gs))
    units = random.Random(0).sample(cand, min(a.units, len(cand)))
    model = tp.load_lm(a.model, a.device); dev = model.device
    P = Patcher(model, set(layers)); conds = h6_conds()
    render = lambda msgs, tools: tp.ids_of(tok.apply_chat_template(tp.server_msgs(msgs, fam), tools=tools, enable_thinking=a.think,
                                                                     tokenize=True, add_generation_prompt=False))
    out_units, fresh = [], None
    for n_u, (ti, gs) in enumerate(units):
        t = M["trajs"][ti]; key = (t["instance_id"], t["arm"]); tr = traces[key]; msgs = tr["messages"]
        tools = [tool_schema(x) for x in ARMS[t["arm"]] + ["submit"]]; sites = call_sites(msgs)
        if len(sites) != t["n_calls"]: cnt["site_mismatch"] += 1; continue
        graph = G(t["instance_id"]); tgt = gold_entry(msgs, t.get("gold"), graph, any_entry=a.relaxed)
        if tgt is None: cnt["no_gold_entry"] += 1; continue
        ks, entry = tgt; m = gs[0]; tk = sites[m][2]
        if tk >= ks: cnt["response_after_submit"] += 1; continue
        prep = tp.prepare(tok, tr, res.get(key), fam, a.think, False, end_id, collections.Counter())
        if prep is None: cnt["render_fail"] += 1; continue
        V = {k: (Hk, turn, ng) for k, Hk, turn, _, ng in prep[0]}
        if ks not in V: cnt["submit_turn_missing"] += 1; continue
        Hs, turn, ng = V[ks]; S = Hs + turn
        if len(S) > a.max_tok: cnt["too_long"] += 1; continue
        span = value_span(tok, turn, ng, len(turn), entry)
        if span is None: cnt["no_entry_span"] += 1; continue
        tool_ord = {k: n_ for n_, k in enumerate(k for k, x in enumerate(msgs) if x["role"] == "tool")}
        rs = {o: (s0, e) for o, s0, e in tp.response_spans(Hs, ropen, rend)}
        if Hs.count(rend) != sum(1 for x in msgs[:ks] if x["role"] == "tool") or tool_ord[tk] not in rs: cnt["resp_count_mismatch"] += 1; continue
        s0, e = rs[tool_ord[tk]]
        dset = dirs.get(fold_of.get(t["instance_id"]), {})
        if any(dset.get(i) is None for i in H6_ALL):
            if not a.relaxed: cnt["no_direction"] += 1; continue
            gen = np.random.default_rng(0); dset = {}
            for i in H6_ALL:
                v = gen.standard_normal(P.emb.embedding_dim).astype("float32"); dset[i] = (v / np.linalg.norm(v), 0.0, 1.0, float("nan"))
        shown = t.get("gold_shown") or [0] * t["n_calls"]
        ngc = [q for q in range(t["n_calls"]) if not shown[q] and q != m and sites[q][2] < ks]
        mn = unit_rng(t["instance_id"], t["arm"], "h6nongold").choice(ngc) if ngc else None
        seqs = {"clean": (S, len(Hs) + span[0], len(Hs) + span[1], e)}
        if render(msgs[:ks], tools) != Hs: cnt["render_differs_no_content_conditions"] += 1
        else:
            for name, q in (("content_gold", m), ("content_nongold", mn)):
                if q is None: continue
                Hd = render(perturbed(msgs, sites[q], "struct")[:ks], tools)
                rd = {o: e_ for o, _, e_ in tp.response_spans(Hd, ropen, rend)}
                if tool_ord[tk] not in rd: cnt[f"{name}_no_response"] += 1; continue
                seqs[name] = (Hd + turn, len(Hd) + span[0], len(Hd) + span[1], rd[tool_ord[tk]])
        c0 = min([s0] + [tp.lcp(S, x[0]) for x in seqs.values()])
        T = lambda x: torch.tensor(x, dtype=torch.float32, device=dev)
        Dv = {i: (T(dset[i][0]), dset[i][1], dset[i][2]) for i in H6_ALL}
        rnd = {}
        for i in H6_ALL:
            r = np.random.default_rng(int(hashlib.sha1(f"{t['instance_id']}|{t['arm']}|{i}".encode()).hexdigest()[:8], 16)).standard_normal(len(dset[i][0]))
            rnd[i] = T((r / np.linalg.norm(r)).astype("float32"))
        span_pos, close_pos = torch.arange(s0, e + 1), torch.tensor([e])

        def patches(c):
            if c in ("clean", "content_gold", "content_nongold"): return []
            name, F = c.split("@")
            idx = H6_ALL if F == "all" else (H6_ONE[F],)
            pos = close_pos if name.endswith("_close") else span_pos
            al = float(name[4:]) if name.startswith("dose") else 1.0
            return [(layers[i], pos, erase_fn(Dv[i][0], Dv[i][1], rnd[i] if name.startswith("random") else Dv[i][0], al)) for i in idx]

        cache = DynamicCache()
        with torch.no_grad():
            P.patch, P.cap_pos = None, None
            model(torch.tensor([S[:c0]], device=dev), past_key_values=cache, use_cache=True, logits_to_keep=1)
        Y, Y1, RD = {}, {}, {}
        for c in conds:
            sk = c if c.startswith("content") else "clean"
            if sk not in seqs: continue
            seq, ta, tb, close = seqs[sk]
            P.patch = [(l, pos - c0, fn) for l, pos, fn in patches(c)] or None
            P.cap_pos, P.cap = torch.tensor([close - c0]), {}
            with torch.no_grad():
                o = model(torch.tensor([seq[c0:tb]], device=dev), past_key_values=cache, use_cache=True, logits_to_keep=tb - ta + 1)
            lg = torch.log_softmax(o.logits[0].float(), -1)          # row r predicts seq[ta + r]
            lp = [float(lg[r_, seq[ta + r_]]) for r_ in range(tb - ta)]
            Y[c], Y1[c] = sum(lp), lp[0]
            RD[c] = {str(tp.DEPTHS[i]): float(((P.cap[layers[i]][0].to(dev) @ Dv[i][0]) - Dv[i][1]) / (Dv[i][2] - Dv[i][1] or 1.0)) for i in H6_ALL}
            P.patch, P.cap_pos = None, None; tp.crop_to(cache, c0)
        if fresh is None:   # the cached path must equal a fresh forward pass of the whole clean sequence
            seq, ta, tb, _ = seqs["clean"]
            with torch.no_grad(): o = model(torch.tensor([seq[:tb]], device=dev), use_cache=False, logits_to_keep=tb - ta + 1)
            lg = torch.log_softmax(o.logits[0].float(), -1); fresh = abs(sum(float(lg[r_, seq[ta + r_]]) for r_ in range(tb - ta)) - Y["clean"])
        out_units.append({"instance_id": t["instance_id"], "arm": t["arm"], "traj_index": ti, "m": m, "nongold": mn, "tool": sites[m][3],
                          "family": tp.TOOL_FAMILY.get(sites[m][3], "G"), "n_gold_shown": int(sum(shown)), "entry": entry,
                          "n_target_tokens": len(seqs["clean"][0][seqs["clean"][1]:seqs["clean"][2]]), "span_tokens": e + 1 - s0,
                          "Y": Y, "Y_first": Y1, "readout": RD, "direction_heldout_auroc": {str(tp.DEPTHS[i]): dset[i][3] for i in H6_ALL}})
        print(f"[{n_u + 1}/{len(units)}] {t['instance_id']} m={m} drop erase@all {Y['clean'] - Y.get('erase@all', float('nan')):.3f} "
              f"random@all {Y['clean'] - Y.get('random@all', float('nan')):.3f} content {Y['clean'] - Y.get('content_gold', float('nan')):.3f} {dict(cnt)}", flush=True)
    P.remove()
    au = {str(tp.DEPTHS[i]): [d[i][3] for d in dirs.values() if d.get(i)] for i in H6_ALL}
    json.dump({"model": a.model, "relaxed": a.relaxed, "conds": conds, "primary": H6_PRIMARY, "counts": dict(cnt), "n_candidates": len(cand),
               "n_sampled": len(units), "fresh_check_abs": fresh, "direction_heldout_auroc_mean": {k: float(np.nanmean(v)) if v else None for k, v in au.items()},
               "units": out_units}, open(a.out, "w"), indent=1, default=float)
    print("wrote", a.out, len(out_units), "units", dict(cnt), flush=True)


def h6stats(a):
    """per contrast: per-unit difference of drops (drop = Y_clean - Y_condition), task-cluster bootstrap CI and sign-flip p
    over task means; the units each model needs for 80% power at the Holm-9 level"""
    import numpy as np
    from scipy.stats import norm
    R = json.load(open(a.h6)); U = R["units"]; nan = float("nan")
    drop = lambda u, c: u["Y"]["clean"] - u["Y"][c] if c in u["Y"] and "clean" in u["Y"] else nan

    def contrast(fn, keep=lambda u: True):
        rows = [(u["instance_id"], fn(u)) for u in U if keep(u)]; rows = [r for r in rows if not math.isnan(r[1])]
        if len(rows) < 3: return {"n_units": len(rows), "error": "too few units"}
        g = np.array([r[0] for r in rows]); d = np.array([r[1] for r in rows], float)
        tm = np.array([d[g == k].mean() for k in np.unique(g)])
        res = {"tau": float(d.mean()), "n_units": len(d), "n_tasks": len(tm), "ci": tp.cluster_boot(lambda sel, cid=None: float(d[sel].mean()), g, a.boot),
               "p_signflip": signflip_p(tm), "sd_task_mean": float(tm.std(ddof=1)) if len(tm) > 1 else nan}
        z = norm.ppf(1 - .05 / 9 / 2) + norm.ppf(.8)
        res["tasks_for_80pct_power_holm9"] = math.ceil((z * res["sd_task_mean"] / res["tau"]) ** 2) if res["tau"] and not math.isnan(res["sd_task_mean"]) else None
        return res
    pr = lambda F, kind="": (lambda u: drop(u, f"erase{kind}@{F}") - drop(u, f"random{kind}@{F}"))
    out = {"model": R["model"], "relaxed": R.get("relaxed"), "n_units": len(U), "n_candidates": R.get("n_candidates"), "counts": R.get("counts"),
           "fresh_check_abs": R.get("fresh_check_abs"), "direction_heldout_auroc_mean": R.get("direction_heldout_auroc_mean"), "primary": R.get("primary")}
    z0 = [abs(drop(u, "dose0@all")) for u in U if "dose0@all" in u["Y"]]
    out["zero_check_max_abs"] = max(z0) if z0 else None
    out["erase_minus_random"] = {F: contrast(pr(F)) for F in H6_SETS}
    out["erase_minus_random_close_only@all"] = contrast(pr("all", "_close"))
    out["drops"] = {c: contrast(lambda u, c=c: drop(u, c)) for c in R["conds"] if c != "clean"}
    out["content_gold_minus_nongold"] = contrast(lambda u: drop(u, "content_gold") - drop(u, "content_nongold"))
    P_ = pr(R.get("primary") or H6_PRIMARY)
    out["primary_single_exposure"] = contrast(P_, lambda u: u["n_gold_shown"] == 1)
    out["primary_by_family"] = {f: contrast(P_, lambda u, f=f: u["family"] == f) for f in ("G", "E", "T")}
    ok = [u for u in U if "erase@all" in u["Y"] and "content_gold" in u["Y"]]
    if len(ok) >= 3:
        e_, c_ = np.array([drop(u, "erase@all") for u in ok]), np.array([drop(u, "content_gold") for u in ok]); g = np.array([u["instance_id"] for u in ok])
        out["erase_share_of_content_effect@all"] = {"est": float(e_.mean() / c_.mean()) if c_.mean() else nan,
                                                    "ci": tp.cluster_boot(lambda sel, cid=None: float(e_[sel].mean() / c_[sel].mean()) if c_[sel].mean() else nan, g, a.boot)}
    out["readout_mean"] = {c: {k: float(np.mean([u["readout"][c][k] for u in U if c in u["readout"]])) for k in U[0]["readout"]["clean"]}
                           for c in R["conds"] if U and any(c in u["readout"] for u in U)}
    out["dose_mean_drop@all"] = {str(al): out["drops"].get(f"dose{al:g}@all", {}).get("tau") for al in H6_DOSE} | {"1": out["drops"].get("erase@all", {}).get("tau")}
    json.dump(out, open(a.out, "w"), indent=1, default=float)
    print(json.dumps({k: out[k] for k in ("model", "n_units", "zero_check_max_abs", "fresh_check_abs")}, default=float),
          json.dumps({F: (v.get("tau"), v.get("p_signflip")) for F, v in out["erase_minus_random"].items()}, default=float))


def selftest():
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "Issue:\nx"},
            {"role": "assistant", "tool_calls": [{"id": "1", "function": {"name": "grep", "arguments": '{"pattern": "foo"}'}},
                                                 {"id": "2", "function": {"name": "find_entity", "arguments": '{"name": "foo"}'}}]},
            {"role": "tool", "tool_call_id": "1", "content": "a/b.py:3: def foo(): a/b.py:foo"},
            {"role": "tool", "tool_call_id": "2", "content": "a/b.py:foo  def foo():"},
            {"role": "assistant", "tool_calls": [{"id": "3", "function": {"name": "read_file", "arguments": '{"path": "a/b.py"}'}},
                                                 {"id": "4", "function": {"name": "submit", "arguments": '{"locations": []}'}}]},
            {"role": "tool", "tool_call_id": "3", "content": "1 def foo():"}, {"role": "tool", "tool_call_id": "4", "content": "submitted"}]
    s = call_sites(msgs)
    assert [(k, n, tk, name) for k, n, tk, name, _ in s] == [(2, 0, 3, "grep"), (2, 1, 4, "find_entity"), (5, 0, 6, "read_file")], s
    assert len(s) == len(tp.calls_of(msgs)[1])
    st = perturbed(msgs, s[0], "struct"); assert st[3]["content"] == "no matches" and st[4] == msgs[4]
    va = perturbed(msgs, s[0], "value", "a/b.py", "c/d.py"); assert va[3]["content"] == "c/d.py:3: def foo(): c/d.py:foo", va[3]
    assert perturbed(msgs, s[2], "struct")[6]["content"] == "no such file: a/b.py"
    assert witness_value("x a/b.py:3 y", '{"path": "a/b.py", "q": "zzzz"}', "issue") == "a/b.py"
    nodes = {"a/b.py": ("file", "b.py", "a/b.py", 1, 9), "c/d.py": ("file", "d.py", "c/d.py", 1, 9),
             "a/b.py:foo": ("function", "foo", "a/b.py", 1, 2), "c/d.py:bar_baz": ("function", "bar_baz", "c/d.py", 1, 2)}
    assert swap_value("a/b.py", nodes, "a/b.py:3", random.Random(0)) == "c/d.py"
    assert swap_value("a/b.py:foo", nodes, "a/b.py:foo", random.Random(0)) == "c/d.py:bar_baz"
    assert find_nth([5, 1, 5, 5], 5, 2) == 3 and find_nth([5], 5, 1) is None
    sub = msgs[:5] + [{"role": "assistant", "tool_calls": [{"id": "9", "function": {"name": "submit", "arguments": '{"locations": ["x/y.py:z", "./a/b.py:C"]}'}}]}]
    assert gold_entry(sub, ["a/b.py:C.m"]) == (5, "./a/b.py:C") and gold_entry(sub, ["q.py:r"]) is None   # nesting rule, path normalised
    assert gold_entry(sub, ["q.py:r"], any_entry=True) == (5, "x/y.py:z") and gold_entry(msgs[:5], ["a/b.py:C"]) is None
    import torch
    v = torch.tensor([1.0, 0, 0]); u = torch.tensor([0, 1.0, 0]); x = torch.tensor([[3.0, 1, 2], [0.5, 0, 0]])
    assert torch.allclose(erase_fn(v, 1.0, v)(x) @ v, torch.tensor([1.0, 1.0]))                  # readout set to m0
    assert torch.allclose(erase_fn(v, 1.0, v, 0.0)(x), x) and torch.allclose(erase_fn(v, 1.0, u)(x)[:, 0], x[:, 0])   # dose 0; random keeps v.h
    assert torch.allclose(erase_fn(v, 1.0, v)(x[0]), torch.tensor([1.0, 1, 2]))                     # a single position works too
    assert len(h6_conds()) == len(set(h6_conds())) and "dose0@all" in h6_conds()
    print("causal selftest OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("perturb"); p.add_argument("--npz", required=True); p.add_argument("--traces", required=True)
    p.add_argument("--graphs", required=True); p.add_argument("--out", required=True)
    p = sp.add_parser("pr5"); [p.add_argument(f"--{k}", required=True) for k in ("clean", "value", "struct", "units", "out")]
    p.add_argument("--boot", type=int, default=2000)
    p = sp.add_parser("pr6"); [p.add_argument(f"--{k}", required=True) for k in ("model", "npz", "traces", "out")]
    p.add_argument("--results"); p.add_argument("--graphs"); p.add_argument("--units", type=int, default=150)
    p.add_argument("--device", default="cuda"); p.add_argument("--max-tok", type=int, default=24000); p.add_argument("--think", action="store_true")
    p.add_argument("--decode-tokens", type=int, default=160)
    p = sp.add_parser("pr6stats"); [p.add_argument(f"--{k}", required=True) for k in ("clean", "pr6", "out")]
    p.add_argument("--boot", type=int, default=2000)
    p = sp.add_parser("h6"); [p.add_argument(f"--{k}", required=True) for k in ("model", "npz", "traces", "out")]
    p.add_argument("--results"); p.add_argument("--graphs"); p.add_argument("--units", type=int, default=400)
    p.add_argument("--device", default="cuda"); p.add_argument("--max-tok", type=int, default=24000); p.add_argument("--think", action="store_true")
    p.add_argument("--relaxed", action="store_true", help="TESTS ONLY: any episode, any response, the first submitted entry; random directions if none")
    p = sp.add_parser("h6stats"); [p.add_argument(f"--{k}", required=True) for k in ("h6", "out")]; p.add_argument("--boot", type=int, default=2000)
    sp.add_parser("selftest")
    a = ap.parse_args()
    {"perturb": perturb, "pr5": pr5, "pr6": pr6, "pr6stats": pr6stats, "h6": h6, "h6stats": h6stats, "selftest": lambda _: selftest()}[a.cmd](a)

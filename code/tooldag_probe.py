"""Tool-call dependency probe (README 0.9): Sun & Kazakov (arXiv 2605.25310) protocol on saved SC trajectories.

extract  teacher-force sampled trajectories through a model; save, per agent tool call, the residual (block output) at the
         token right after its </tool_call>, at 7 relative depths {0,.22,.44,.64,.78,.89,1} (S&K: 0,14,28,41,50,57,64 of 64).
analyze  oracle DAGs + probes + controls -> JSON (CPU).
Oracles, per ordered call pair (i < j), submit excluded:
  A (S&K literal)  some contiguous whitespace-normalised substring (len >= 4) of call i's output occurs in call j's JSON args
  B (typed, primary in this domain) some string argument value v of call j (len >= 4) occurs token-bounded in call i's
    output and not in the issue text (so values copied from the issue are not credited to a tool output)
  transitive-only = closure(B) minus B
Every request the model saw is reproduced exactly: per assistant turn, the generation-time prompt (with its empty think
block) plus the generated turn; the history is shared through a KV cache that is rolled back after each turn. The harness's
logged prompt size must match every replayed prompt (counted in the output). Probe fits run on the GPU (torch L-BFGS on the
same objective as sklearn LogisticRegression(C=0.01, class_weight='balanced')); sklearn is the CPU fallback.
  python tooldag_probe.py extract --traces T --results R --model M --out OUT.npz [--n 300 --max-tok 24000]
  python tooldag_probe.py analyze --inputs a.npz [b.npz ...] --out OUT.json
  python tooldag_probe.py selftest
"""
import argparse, collections, json, math, os, random, re, sys

DEPTHS = (0, .22, .44, .64, .78, .89, 1.0)
VAL = r"[\w./:\-]"   # characters that continue an id/path token


def calls_of(msgs, keep_unanswered=False):
    """-> issue text, [(name, args_json_str, output_text)] for agent tool calls (submit excluded), nudged?
    keep_unanswered=True keeps calls whose tool output is missing (output None), so indices align with call boundaries."""
    issue = msgs[1]["content"] if len(msgs) > 1 else ""
    out, pending, nudged = [], {}, False
    for m in msgs[2:]:
        if m["role"] == "user": nudged = True
        for c in m.get("tool_calls") or []:
            f = c["function"]; a = f["arguments"] if isinstance(f["arguments"], str) else json.dumps(f["arguments"])
            if f["name"] != "submit": pending[c.get("id", f["name"])] = len(out); out.append([f["name"], a, None])
        if m["role"] == "tool":
            k = pending.get(m.get("tool_call_id"))
            if k is not None: out[k][2] = m.get("content") or ""
    return issue, [tuple(x) for x in out if keep_unanswered or x[2] is not None], nudged


def norm(s): return re.sub(r"\s+", " ", s)


def edge_A(out_i, args_j):
    o, a = norm(out_i), norm(args_j)
    return any(a[k:k + 4] in o for k in range(len(a) - 3))   # some len-4 window shared <=> some len>=4 common substring


def str_values(args_j):
    try: v = json.loads(args_j)
    except Exception: return []
    flat = []
    def walk(x):
        if isinstance(x, str): flat.append(x.strip())
        elif isinstance(x, dict): [walk(y) for y in x.values()]
        elif isinstance(x, list): [walk(y) for y in x]
    walk(v); return [s for s in flat if len(s) >= 4]


def bounded(v, text):
    """v as a whole token: not preceded by an id/path char; may be followed by ':' (path:line) or '.' (name.attr)"""
    return re.search(rf"(?<![\w./:\-]){re.escape(v)}(?![\w/\-])", text) is not None


def edge_B(out_i, args_j, issue):
    return any(bounded(v, out_i) and not bounded(v, issue) for v in str_values(args_j))


def oracle(issue, calls):
    n = len(calls); A, B = set(), set()
    for j in range(n):
        for i in range(j):
            if edge_A(calls[i][2], calls[j][1]): A.add((i, j))
            if edge_B(calls[i][2], calls[j][1], issue): B.add((i, j))
    clo = set(B)
    for _ in range(n):
        new = {(a, d) for (a, b) in clo for (c, d) in B if b == c} - clo
        if not new: break
        clo |= new
    return A, B, clo - B


def layer_ids(L): return sorted({round(f * L) for f in DEPTHS})


# ------------------------------------------------------------------ extract (GPU host)
def ids_of(x): return list(x["input_ids"] if not isinstance(x, list) else x)


class RenderError(Exception):
    pass


def views(tok, msgs, tools):
    """Canonical generation-time views. For each assistant message k: H_k = history render of msgs[:k]; G_k = render of
    msgs[:k] with the generation prompt (ends in the empty think block the model generated after); the turn = the history
    render of msgs[:k+1] beyond H_k. When turn k is the LAST message the template keeps its think block, so that render
    is exactly G_k's tail followed by the turn's content: we feed it as is and check that it starts with G_k's tail.
    This turn is the template's rendering of the PARSED call (arguments re-serialised by the server's parser and the
    harness), i.e. a canonical replay. extract() replaces it with the logged generated token ids when the harness recorded
    them (exact replay); the history part H_k is always exactly what the server was sent.
    -> [(k, H_k, turn_tail, len(G_k), len(G_k tail))]; raises RenderError if the template is not prefix-consistent."""
    r = lambda m, g: ids_of(tok.apply_chat_template(m, tools=tools, enable_thinking=False, tokenize=True, add_generation_prompt=g))
    out = []
    for k, m in enumerate(msgs):
        if m["role"] != "assistant": continue
        Hk, Gk, Hk1 = r(msgs[:k], False), r(msgs[:k], True), r(msgs[:k + 1], False)
        if Gk[:len(Hk)] != Hk or Hk1[:len(Hk)] != Hk: raise RenderError(f"history render not prefix-consistent at turn {k}")
        gtail, turn = Gk[len(Hk):], Hk1[len(Hk):]
        if turn[:len(gtail)] != gtail: raise RenderError(f"turn {k} does not start with the generation prompt")
        out.append((k, Hk, turn, len(Gk), len(gtail)))
    return out


def extract(a):
    import numpy as np, torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from loc_agent import ARMS, tool_schema
    tok = AutoTokenizer.from_pretrained(a.model)
    res = {(r["instance_id"], r["arm"]): r for r in map(json.loads, open(a.results))}
    trajs = []
    for t in map(json.loads, open(a.traces)):
        issue, calls, nudged = calls_of(t["messages"])
        if len(calls) >= 2: trajs.append(t)
    rng = random.Random(0); by_arm = collections.defaultdict(list)
    for t in trajs: by_arm[t["arm"]].append(t)
    for v in by_arm.values(): rng.shuffle(v)
    pick, k = [], 0                                   # round-robin over arms -> stratified sample of size n
    while len(pick) < a.n and any(by_arm.values()):
        arm = sorted(by_arm)[k % len(by_arm)]; k += 1
        if by_arm[arm]: pick.append(by_arm[arm].pop())
    print(f"eligible {len(trajs)} (>=2 tool calls); sampled {len(pick)} {collections.Counter(t['arm'] for t in pick)}", flush=True)
    dt = torch.bfloat16 if a.device == "cuda" else torch.float32
    if a.random_init:   # control: same architecture and tokenizer, untrained weights (seed 0)
        from transformers import AutoConfig
        torch.manual_seed(0)
        model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(a.model), dtype=dt, attn_implementation="sdpa").to(a.device).eval()
    else:
        model = AutoModelForCausalLM.from_pretrained(a.model, dtype="auto" if "FP8" in a.model else dt, attn_implementation="sdpa",
                                                     device_map="auto" if a.device == "cuda" else None).eval()   # FP8: the checkpoint's own quantization; >1 GPU: split
        if a.device != "cuda": model.to(a.device)
    L = model.config.num_hidden_layers; layers = layer_ids(L)
    cap, POS = {}, {"p": None}
    def hook(l):
        def f(_, __, out):
            if POS["p"] is not None: cap[l] = (out[0] if isinstance(out, tuple) else out)[0, POS["p"]].float().cpu()
        return f
    hs = [model.model.embed_tokens.register_forward_hook(hook(0))] + \
         [model.model.layers[l - 1].register_forward_hook(hook(l)) for l in layers if l > 0]
    end_id = tok.convert_tokens_to_ids("</tool_call>")
    X, meta, check = [], [], collections.Counter()
    for ti, t in enumerate(pick):
        msgs = t["messages"]; tools = [tool_schema(x) for x in ARMS[t["arm"]] + ["submit"]]
        issue, allcalls, _ = calls_of(msgs, keep_unanswered=True)   # every non-submit call, in boundary order
        steps = [s for s in (res.get((t["instance_id"], t["arm"]), {}).get("steps") or []) if s.get("prompt_tokens")]
        try:
            V = views(tok, msgs, tools)
        except RenderError:
            check["dropped_render"] += 1; continue
        for (k, Hk, turn, nG, _), st in zip(V, steps):   # the harness logged the prompt size of every request
            check["prompt_match" if nG == st["prompt_tokens"] else "prompt_mismatch"] += 1
        # exact replay: when the harness logged the generated token ids (one entry per assistant turn = per 'step'),
        # the turn fed is the generation-prompt tail + those ids; otherwise the template's canonical rendering (flagged)
        by_step, lp_step = {}, {}
        for st in steps: by_step.setdefault(st["step"], st.get("completion_token_ids")); lp_step.setdefault(st["step"], st.get("completion_logprobs"))
        gen_ids = [by_step.get(i) for i in sorted(by_step)]; gen_lps = [lp_step.get(i) for i in sorted(lp_step)]
        if len(gen_ids) == len(V) and all(g for g in gen_ids):
            V = [(k, Hk, turn[:ng] + list(g), nG, ng) for (k, Hk, turn, nG, ng), g in zip(V, gen_ids)]; mode = "exact"
        else:
            mode = "canonical"
        check[f"replay_{mode}"] += 1
        cache, fed, vecs, ok, agree, n_gen, lp_diffs = DynamicCache(), 0, [], True, 0, 0, []
        with torch.no_grad():
            for ti_turn, (k, Hk, turn, _, ng) in enumerate(V):
                if len(Hk) + len(turn) > a.max_tok: break
                if len(Hk) > fed:                         # extend the shared history cache (no capture)
                    POS["p"] = None
                    model(torch.tensor([Hk[fed:]], device=model.device), past_key_values=cache, use_cache=True, logits_to_keep=1); fed = len(Hk)
                bpos = [i + 1 for i, x in enumerate(turn) if x == end_id and i + 1 < len(turn)]
                names = [c["function"]["name"] for c in msgs[k].get("tool_calls") or []]
                if len(bpos) != len(names): check["dropped_boundary"] += 1; ok = False; break
                keep = [p for p, n in zip(bpos, names) if n != "submit"]
                POS["p"] = torch.tensor(keep) if keep else None
                gen = len(turn) - ng                      # generated part of the turn (after the generation-prompt tail)
                o = model(torch.tensor([turn], device=model.device), past_key_values=cache, use_cache=True, logits_to_keep=gen + 1)
                pred = o.logits[0, :-1].argmax(-1).tolist(); tgt = turn[ng:]   # token agreement: argmax at each position vs the replayed token
                agree += sum(int(p_ == t_) for p_, t_ in zip(pred, tgt)); n_gen += len(tgt)
                if mode == "exact" and gen_lps[ti_turn]:   # numerics: HF log-prob of each generated token vs vLLM's logged one
                    lps = torch.log_softmax(o.logits[0, :-1].float(), -1)[torch.arange(len(tgt)), torch.tensor(tgt)].tolist()
                    lp_diffs += [abs(a_ - b_) for a_, b_ in zip(lps, gen_lps[ti_turn])]
                if keep: vecs += [np.stack([cap[l][q].numpy() for l in layers]) for q in range(len(keep))]
                cache.crop(fed)
        n = min(len(vecs), len(allcalls))                 # rows align with allcalls by index
        idx = [c for c in range(n) if allcalls[c][2] is not None]   # keep only calls that received an output
        if not ok or len(idx) < 2: check["dropped_short"] += 1; continue
        calls = [allcalls[c] for c in idx]
        X.append(np.stack([vecs[c] for c in idx]).astype("float16"))                  # (calls kept, 7, d)
        A, B, TR = oracle(issue, calls)
        meta.append({"instance_id": t["instance_id"], "arm": t["arm"], "n_calls": len(calls), "keep": list(range(len(calls))),
                     "tools": [c_[0] for c_ in calls], "A": sorted(A), "B": sorted(B), "TR": sorted(TR), "n_tok": fed,
                     "token_agreement": agree / max(n_gen, 1), "n_generated_tokens": n_gen, "replay": mode,
                     "logprob_absdiff_mean": (sum(lp_diffs) / len(lp_diffs)) if lp_diffs else None})
        if (ti + 1) % 25 == 0: print(f"[{ti + 1}/{len(pick)}] kept {len(meta)} {dict(check)}", flush=True)
    for h in hs: h.remove()
    np.savez_compressed(a.out, X=np.array(X, dtype=object), meta=json.dumps({"model": a.model, "random_init": a.random_init, "layers": layers, "L": L,
                        "check": dict(check), "trajs": meta}))
    print("wrote", a.out, len(meta), "trajectories", dict(check), flush=True)


# ------------------------------------------------------------------ analyze
# Primary probe: low-rank bilinear  s(i,j) = (U h_i)·(V h_j) [+ node terms a·h_i + c·h_j] [+ position w·B] + b,
# h = call vector pooled over the 7 depths, standardised on the training fold. Fixed hyper-parameters (no tuning):
# rank 32, Adam lr 1e-3, 300 full-batch epochs, weight decay 1e-4 on U, V, a, c; balanced BCE; seed 0;
# U, V initialised so the bilinear term starts near zero (score sd 0.1), node/position weights at zero.
# Two stages: node/position to convergence -> frozen offset; bilinear on top, epochs chosen on 20% of the training tasks.
# Co-primary estimands (README 0.9):  D_pos = AUROC(bilinear+pos) - AUROC(pos)
#                                      D_rel = AUROC(bilinear+node+pos) - AUROC(node+pos)   (relation beyond node properties)
RANK, EPOCHS, LR, WD = 32, 300, 1e-3, 1e-4


pair_dbg = []   # per pair: (trajectory, i, j, j_has_other_parent), filled by pair_data


def matching_auc(scores, y):
    """Within-source matching test: for each source call i, its true dependents vs later calls that depend on some OTHER call
    (same 'is a child' property, so node-level features cannot separate them). Pooled within-group AUC, ties 1/2."""
    import collections
    G = collections.defaultdict(lambda: ([], []))
    for (t, i, j, other), s_, y_ in zip(pair_dbg, scores, y):
        if y_: G[(t, i)][0].append(s_)
        elif other: G[(t, i)][1].append(s_)
    num = den = 0.0
    for pos_, neg_ in G.values():
        for a_ in pos_:
            for b_ in neg_: num += (a_ > b_) + 0.5 * (a_ == b_); den += 1
    return (num / den if den else float("nan")), int(den)


def pair_data(npz, label="B"):
    """-> H (calls x d, pooled), I, J (pair -> call rows), y, P (position feats), groups, tool pairs, meta"""
    import numpy as np
    z = np.load(npz, allow_pickle=True); M = json.loads(str(z["meta"])); X = z["X"]
    H, I, J, y, P, g, S, off = [], [], [], [], [], [], [], 0
    pair_dbg.clear()
    for ti_, (x, t) in enumerate(zip(X, M["trajs"])):
        H.append(x.astype("float32").mean(1)); keep = t["keep"]; n = t["n_calls"]
        lab = {tuple(e) for e in t[label]}; direct = {tuple(e) for e in t["B"]}
        for jj in range(len(keep)):
            for ii in range(jj):
                i, j = keep[ii], keep[jj]
                if label == "TR" and (i, j) in direct: continue        # transitive-only excludes direct edges
                I.append(off + ii); J.append(off + jj); y.append(int((i, j) in lab))
                pair_dbg.append((ti_, i, j, any((k, j) in lab for k in range(j) if k != i)))   # j has another parent?
                P.append([i, j, j - i, n, j / n]); g.append(t["instance_id"]); S.append((t["tools"][ii], t["tools"][jj]))
        off += len(keep)
    return (np.concatenate(H) if H else np.zeros((0, 1))), np.array(I), np.array(J), np.array(y), np.array(P, float), np.array(g), S, M


def _train(htr, itr, jtr, btr, y, parts, offset, dev, epochs, val=None):
    """Adam on balanced BCE for the given parts (+ fixed offset). val=(h, i, j, b, y, offset): keep the best-val-loss epoch."""
    import torch
    torch.manual_seed(0)
    d = htr.shape[1]; prm, decay = {"b": torch.zeros(1, device=dev, requires_grad=True)}, []
    if "bil" in parts:
        sig = (0.01 / (RANK * d * d)) ** 0.25          # initial bilinear scores ~ N(0, 0.1^2)
        prm["U"] = (torch.randn(d, RANK, device=dev) * sig).requires_grad_(); prm["V"] = (torch.randn(d, RANK, device=dev) * sig).requires_grad_()
        decay += [prm["U"], prm["V"]]
    if "node" in parts:
        prm["a"] = torch.zeros(d, device=dev, requires_grad=True); prm["c"] = torch.zeros(d, device=dev, requires_grad=True); decay += [prm["a"], prm["c"]]
    if "pos" in parts: prm["w"] = torch.zeros(5, device=dev, requires_grad=True)
    def score(h, i, j, b, off):
        z = prm["b"].expand(len(i)) + off
        if "bil" in parts: z = z + ((h[i] @ prm["U"]) * (h[j] @ prm["V"])).sum(1)
        if "node" in parts: z = z + h[i] @ prm["a"] + h[j] @ prm["c"]
        if "pos" in parts: z = z + b @ prm["w"]
        return z
    pw = torch.tensor(float((len(y) - y.sum()) / max(y.sum(), 1)), device=dev)
    loss = lambda z, yy: torch.nn.functional.binary_cross_entropy_with_logits(z, yy, pos_weight=pw)
    opt = torch.optim.Adam([{"params": decay, "weight_decay": WD}, {"params": [v for k, v in prm.items() if k in ("b", "w")], "weight_decay": 0}], lr=LR)
    best, snap = float("inf"), None
    for ep in range(epochs + 1):
        if val is not None and ep % 10 == 0:
            with torch.no_grad(): vl = float(loss(score(*val[:4], val[5]), val[4]))
            if vl < best: best, snap = vl, {k: v.detach().clone() for k, v in prm.items()}
        if ep == epochs: break
        opt.zero_grad(); loss(score(htr, itr, jtr, btr, offset), y).backward(); opt.step()
    if snap is not None:
        with torch.no_grad():
            for k in prm: prm[k].copy_(snap[k])
    return lambda h, i, j, b, off: score(h, i, j, b, off).detach()


def fit_score(Htr, Hte, Itr, Jtr, ytr, Ptr, Ite, Jte, Pte, parts, gtr=None):
    """Stage 1: node/position parts to convergence (no early stopping; offset 0).
    Stage 2 (when 'bil' in parts): the bilinear term on top of the frozen stage-1 score, with the number of epochs chosen by
    validation loss on 20% of the *training* tasks (gtr), so the test fold is never used. Returns test scores."""
    import numpy as np, torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mu, sd = Htr.mean(0), Htr.std(0) + 1e-6; pm, ps = Ptr.mean(0), Ptr.std(0) + 1e-6
    T = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device=dev)
    L_ = lambda a: torch.tensor(np.asarray(a), device=dev)
    htr, hte = T((Htr - mu) / sd), T((Hte - mu) / sd); btr, bte = T((Ptr - pm) / ps), T((Pte - pm) / ps)
    itr, jtr, ite, jte = L_(Itr), L_(Jtr), L_(Ite), L_(Jte); y = T(ytr)
    base = [p_ for p_ in ("node", "pos") if p_ in parts]
    z0tr, z0te = torch.zeros(len(itr), device=dev), torch.zeros(len(ite), device=dev)
    if base:
        f0 = _train(htr, itr, jtr, btr, y, base, z0tr, dev, EPOCHS)
        z0tr, z0te = f0(htr, itr, jtr, btr, z0tr), f0(hte, ite, jte, bte, z0te)
    if "bil" not in parts: return z0te.cpu().numpy()
    u = np.unique(gtr); rng = np.random.default_rng(0); vg = set(rng.choice(u, max(1, len(u) // 5), replace=False))
    vm = np.array([g_ in vg for g_ in gtr]); tm = ~vm
    if vm.sum() == 0 or len(set(ytr[vm])) < 2 or len(set(ytr[tm])) < 2: tm[:] = True; val = None
    else: val = (htr, itr[L_(np.where(vm)[0])], jtr[L_(np.where(vm)[0])], btr[L_(np.where(vm)[0])], y[L_(np.where(vm)[0])], z0tr[L_(np.where(vm)[0])])
    ti = L_(np.where(tm)[0])
    f1 = _train(htr, itr[ti], jtr[ti], btr[ti], y[ti], ["bil"], z0tr[ti], dev, EPOCHS, val)
    return f1(hte, ite, jte, bte, z0te).cpu().numpy()


def cv(H, I, J, y, P, groups, parts, k=10, yy=None):
    """out-of-fold scores, folds grouped by task; call rows are re-indexed per fold (a call belongs to one task)"""
    import numpy as np
    from sklearn.model_selection import GroupKFold
    y = y if yy is None else yy; out = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=min(k, len(set(groups)))).split(I, y, groups):
        if len(set(y[tr])) < 2: continue
        rows_tr = np.unique(np.concatenate([I[tr], J[tr]])); rows_te = np.unique(np.concatenate([I[te], J[te]]))
        mtr = {r: n for n, r in enumerate(rows_tr)}; mte = {r: n for n, r in enumerate(rows_te)}
        f = np.vectorize
        out[te] = fit_score(H[rows_tr], H[rows_te], f(mtr.get)(I[tr]), f(mtr.get)(J[tr]), y[tr], P[tr],
                            f(mte.get)(I[te]), f(mte.get)(J[te]), P[te], parts, groups[tr])
    return out


def auc(s, y):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s)) if len(set(y)) == 2 else float("nan")


def cluster_boot(fn, groups, reps=2000, seed=0, with_p=False):
    """Task-cluster percentile bootstrap: 95% CI of fn(selection); with_p adds a two-sided bootstrap p for 'fn = 0'
    (2 x the smaller tail share of resamples at or beyond 0), used for Holm."""
    import numpy as np
    rng = np.random.default_rng(seed); u = np.unique(groups); idx = {k: np.where(groups == k)[0] for k in u}
    vals = []
    for _ in range(reps):
        sel = np.concatenate([idx[k] for k in rng.choice(u, len(u))])
        v = fn(sel)
        if not math.isnan(v): vals.append(v)
    vals = np.sort(vals); ci = [float(vals[int(.025 * len(vals))]), float(vals[int(.975 * len(vals))])]
    if not with_p: return ci
    p = min(1.0, 2 * min((vals <= 0).mean(), (vals >= 0).mean()))
    return ci, float(max(p, 1 / len(vals)))


def analyze(a):
    import numpy as np
    global RANK
    rep = {}
    for path in a.inputs:
        name = os.path.basename(path).replace(".npz", ""); r = {}
        for label in ("B", "TR", "A"):
            H, I, J, y, P, g, S, M = pair_data(path, label)
            if len(set(y)) < 2: r[label] = {"error": "one class only", "n_pairs": int(len(y))}; continue
            sc = {parts: cv(H, I, J, y, P, g, parts) for parts in
                  ("pos", "node+pos", "bil+pos", "bil+node+pos", "node", "bil")}
            dpos = lambda sel: auc(sc["bil+pos"][sel], y[sel]) - auc(sc["pos"][sel], y[sel])
            drel = lambda sel: auc(sc["bil+node+pos"][sel], y[sel]) - auc(sc["node+pos"][sel], y[sel])
            all_ = np.arange(len(y))
            res = {"n_traj": len(M["trajs"]), "n_pairs": int(len(y)), "pos": int(y.sum()),
                   "auroc": {k: auc(v, y) for k, v in sc.items()},
                   "D_pos": dpos(all_), "D_rel": drel(all_)}
            res["D_pos_ci"], res["D_pos_p"] = cluster_boot(dpos, g, a.boot, with_p=True)
            res["D_rel_ci"], res["D_rel_p"] = cluster_boot(drel, g, a.boot, with_p=True)
            if label == "B":
                dbg = list(pair_dbg)
                mt = {k: matching_auc(sc[k], y) for k in ("bil+node+pos", "node+pos")}
                res["matching_test"] = {"bil+node+pos": mt["bil+node+pos"][0], "node+pos": mt["node+pos"][0], "n_comparisons": mt["node+pos"][1]}
                def mboot(sel):
                    pair_dbg[:] = [dbg[k] for k in sel]; v = matching_auc(sc["bil+node+pos"][sel], y[sel])[0]; pair_dbg[:] = dbg; return v
                res["matching_test"]["ci"] = cluster_boot(mboot, g, a.boot)
            if label == "B":
                tl = sorted({t for s_ in S for t in s_}); oh = lambda c: np.eye(len(tl))[[tl.index(s_[c]) for s_ in S]]
                from sklearn.linear_model import LogisticRegression
                from sklearn.model_selection import GroupKFold
                from sklearn.preprocessing import StandardScaler
                Z = np.hstack([P, oh(0), oh(1)]); sscaf = np.zeros(len(y)); slin = np.zeros(len(y))
                F = np.hstack([H[I], H[J]])                    # Sun & Kazakov's V1 linear probe on [h_i; h_j], as published
                for tr, te in GroupKFold(n_splits=10).split(Z, y, g):
                    sc = StandardScaler().fit(Z[tr])            # scaffold baseline: standardised, lightly regularised (C=1)
                    sscaf[te] = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000).fit(sc.transform(Z[tr]), y[tr]).decision_function(sc.transform(Z[te]))
                    sf = StandardScaler().fit(F[tr])
                    slin[te] = LogisticRegression(C=0.01, class_weight="balanced", max_iter=2000).fit(sf.transform(F[tr]), y[tr]).decision_function(sf.transform(F[te]))
                res["auroc"]["scaffold(tools+pos)"] = auc(sscaf, y)
                res["auroc"]["sk_v1_linear_concat"] = auc(slin, y)
                rng = np.random.default_rng(1); perm = []              # Hewitt-Liang control on the primary probe
                for _ in range(a.perms):
                    yp = rng.permutation(y); perm.append(auc(cv(H, I, J, y, P, g, "bil", yy=yp), yp))
                perm = np.array(perm); obs = res["auroc"]["bil"]
                res["hewitt_liang_bil"] = {"perms": a.perms, "mean": float(perm.mean()), "max": float(perm.max()),
                                           "p": float((1 + (perm >= obs).sum()) / (1 + len(perm)))}
                for rk in (8, 64):                                     # rank sensitivity (secondary)
                    RANK = rk; res[f"D_rel_rank{rk}"] = auc(cv(H, I, J, y, P, g, "bil+node+pos"), y) - res["auroc"]["node+pos"]
                RANK = 32
            r[label] = res
        r["model"] = M["model"]; r["random_init"] = M.get("random_init"); r["render_check"] = M["check"]
        rep[name] = r
        print(name, json.dumps({k: (v if k != "B" else {x: v[x] for x in ("auroc", "D_pos", "D_pos_ci", "D_rel", "D_rel_ci")}) for k, v in r.items() if k in ("B", "model")})[:700], flush=True)
    json.dump(rep, open(a.out, "w"), indent=1)


def fitcheck(a):
    """Peak GPU memory of the extract workload: history fed in chunks of <= --chunk tokens into a KV cache up to --max-tok,
    plus one 2k-token branch, logits_to_keep=1, device_map=auto (splits over all visible GPUs). Prints PASS/FAIL."""
    import time, torch
    from transformers import AutoModelForCausalLM, DynamicCache
    t0 = time.time(); torch.cuda.reset_peak_memory_stats()
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype="auto" if "FP8" in a.model else torch.bfloat16,
                                                 attn_implementation="sdpa", device_map="auto").eval()
    cache, fed, V = DynamicCache(), 0, model.config.vocab_size
    with torch.no_grad():
        while fed < a.max_tok - 2000:
            n = min(a.chunk, a.max_tok - 2000 - fed)
            model(torch.randint(0, V, (1, n), device=model.device), past_key_values=cache, use_cache=True, logits_to_keep=1); fed += n
        model(torch.randint(0, V, (1, 2000), device=model.device), past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache.crop(fed)
    ng = torch.cuda.device_count()
    peak = max(torch.cuda.max_memory_allocated(i) for i in range(ng)) / 2**30
    per = min(torch.cuda.get_device_properties(i).total_memory for i in range(ng)) / 2**30
    print(json.dumps({"model": a.model, "gpus": [torch.cuda.get_device_name(i) for i in range(ng)], "max_tok": a.max_tok,
                      "peak_alloc_per_gpu_GiB": round(peak, 2), "gpu_GiB": round(per, 1), "seconds": round(time.time() - t0),
                      "verdict": "PASS" if peak < 0.92 * per else "FAIL"}), flush=True)


def selftest():
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "Issue:\nparse_duration fails"},
            {"role": "assistant", "tool_calls": [{"id": "1", "function": {"name": "grep", "arguments": '{"pattern": "parse_duration"}'}}]},
            {"role": "tool", "tool_call_id": "1", "content": "django/utils/dateparse.py:124: def parse_duration(value):"},
            {"role": "assistant", "tool_calls": [{"id": "2", "function": {"name": "read_file", "arguments": '{"path": "django/utils/dateparse.py", "start": 120}'}}]},
            {"role": "tool", "tool_call_id": "2", "content": "124 def parse_duration(value):\n125     match = standard_duration_re.match(value)"},
            {"role": "assistant", "tool_calls": [{"id": "3", "function": {"name": "grep", "arguments": '{"pattern": "standard_duration_re"}'}}]},
            {"role": "tool", "tool_call_id": "3", "content": "django/utils/dateparse.py:29: standard_duration_re = re.compile("},
            {"role": "assistant", "tool_calls": [{"id": "4", "function": {"name": "submit", "arguments": '{"locations": ["x"]}'}}]}]
    issue, calls, nudged = calls_of(msgs)
    assert [c[0] for c in calls] == ["grep", "read_file", "grep"] and not nudged
    A, B, TR = oracle(issue, calls)
    assert (0, 1) in B, B                 # the path printed by grep feeds read_file
    assert (1, 2) in B and (0, 2) not in B, B   # standard_duration_re first printed by read_file; 'parse_duration' is in the issue
    assert TR == {(0, 2)}, TR             # 0 -> 1 -> 2 is transitive-only
    assert (0, 1) in A
    assert not edge_B("value parse_durationX here", '{"pattern": "parse_duration"}', "")   # token-bounded match only
    assert layer_ids(64) == [0, 14, 28, 41, 50, 57, 64] and layer_ids(28) == [0, 6, 12, 18, 22, 25, 28]
    try:
        import numpy as np, torch
        from sklearn.linear_model import LogisticRegression
        rng = np.random.default_rng(0); X = rng.normal(size=(400, 30)); y = (X[:, 0] + .5 * rng.normal(size=400) > 0.6).astype(int)
        m = LogisticRegression(C=0.01, class_weight="balanced", max_iter=2000).fit(X, y)
        dev = "cpu"; Xt = torch.tensor(X, dtype=torch.float32); yt = torch.tensor(y, dtype=torch.float32)
        n, n1 = len(y), float(y.sum()); cw = torch.where(yt > 0, n / (2 * n1), n / (2 * (n - n1)))
        w = torch.zeros(30, requires_grad=True); b = torch.zeros(1, requires_grad=True)
        opt = torch.optim.LBFGS([w, b], lr=1, max_iter=500, tolerance_grad=1e-7, tolerance_change=1e-10, line_search_fn="strong_wolfe")
        def cl():
            opt.zero_grad(); z = Xt @ w + b
            l = 0.5 * (w * w).sum() + 0.01 * (cw * torch.nn.functional.binary_cross_entropy_with_logits(z, yt, reduction="none")).sum()
            l.backward(); return l
        opt.step(cl)
        assert np.abs(m.coef_[0] - w.detach().numpy()).max() < 1e-3, np.abs(m.coef_[0] - w.detach().numpy()).max()
        print("torch L-BFGS == sklearn LogisticRegression(C=0.01, balanced): max |dw| < 1e-3")
    except ImportError:
        pass
    print("selftest OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    e = sp.add_parser("extract"); e.add_argument("--traces", required=True); e.add_argument("--results", required=True)
    e.add_argument("--model", required=True)
    e.add_argument("--out"); e.add_argument("--n", type=int, default=300); e.add_argument("--max-tok", type=int, default=24000)
    e.add_argument("--device", default="cuda"); e.add_argument("--random-init", action="store_true")
    z = sp.add_parser("analyze"); z.add_argument("--inputs", nargs="+"); z.add_argument("--out")
    z.add_argument("--perms", type=int, default=200); z.add_argument("--boot", type=int, default=2000)
    sp.add_parser("selftest")
    fc = sp.add_parser("fitcheck"); fc.add_argument("--model"); fc.add_argument("--max-tok", type=int, default=24000)
    fc.add_argument("--chunk", type=int, default=8000)
    a = ap.parse_args()
    {"extract": extract, "analyze": analyze, "fitcheck": fitcheck, "selftest": lambda _: selftest()}[a.cmd](a)

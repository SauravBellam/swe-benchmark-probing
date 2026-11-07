"""Part 2 §2 (PART2.md, not pre-registered): activation patching of the GI first turn.

Clean input: GI's first turn (system, issue, the scripted grep and its 10 definition lines; seed 1's draw), followed by the
model's own rendering of a submit call, up to the first token where submitting the gold and submitting a swapped
definition differ. Corrupted input: identical, except the gold definition's grep line (and its name in the grep pattern)
is replaced by a distractor definition whose rendering has the same token count, so every position aligns.
Metric: logit(gold token) - logit(swap token) at that position.

Per task: AtP (Kramar et al. 2024) estimates for every layer x position group of the residual stream and for every
attention head (sum over positions of (clean - corrupted activation) . d metric / d activation, on the corrupted run),
then real patching (clean -> corrupted, forward only) of the top-k and k random components; effect = fraction of the
clean - corrupted gap restored.
  python patching.py run --model Qwen/Qwen3-4B --data verified.parquet --repos REPOS [--graphs DIR] --n 50 --out OUT.jsonl
  python patching.py summary --inputs A.jsonl B.jsonl --out S.json    (prints TIGHT if a pass statistic is near its threshold)
  python patching.py power --inputs A.jsonl B.jsonl --out P.json      (tasks needed for the pass criteria and the size contrast)
  python patching.py ablate --model M --patch-file full_M.jsonl --data test.parquet --repos R --n 100 --k 10 --out A.jsonl
  python patching.py ablate-summary --inputs A.jsonl ... --out S.json
  python patching.py --selftest"""
import argparse, gzip, hashlib, json, os, random, sys, time

CODE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, CODE)
GROUPS = ["gold_line", "gold_in_call", "other_lines", "issue", "final", "other"]


# ------------------------------------------------------------------ model plumbing (architecture-agnostic hooks)
def decoder_layers(model):
    import torch
    best = None
    for m in model.modules():
        if isinstance(m, torch.nn.ModuleList) and len(m) > 1 and hasattr(m[0], "self_attn") and (best is None or len(m) > len(best)):
            best = m
    return best


def text_config(model):
    c = model.config
    return getattr(c, "text_config", None) or c


class Hooks:
    """capture / patch the residual stream entering each decoder layer and the per-head attention output (o_proj input).
    Tensors are indexed on their second-to-last axis = sequence, so extra leading axes are carried along."""

    def __init__(self, model):
        self.layers = decoder_layers(model); cfg = text_config(model)
        # per layer: Gemma 4 mixes head sizes across layers (local / global attention), so read them from each layer
        nh = cfg.num_attention_heads
        self.hd = [getattr(L.self_attn, "head_dim", None) or L.self_attn.o_proj.in_features // nh for L in self.layers]
        self.H = [L.self_attn.o_proj.in_features // d for L, d in zip(self.layers, self.hd)]
        self.mode, self.store, self.patch, self.hs = None, {}, {}, []
        for i, L in enumerate(self.layers):
            self.hs.append(L.register_forward_pre_hook(self._hook(("resid", i)), with_kwargs=True))
            self.hs.append(L.self_attn.o_proj.register_forward_pre_hook(self._hook(("head", i)), with_kwargs=True))
        emb = model.get_input_embeddings()
        self.hs.append(emb.register_forward_hook(lambda m, a, out: out.requires_grad_(True) if self.mode == "grad" else out))

    def _hook(self, key):
        def f(mod, args, kwargs):
            x = args[0] if args else kwargs["hidden_states"]
            if self.mode in ("cap", "grad"):
                if self.mode == "grad" and x.requires_grad: x.retain_grad()
                self.store[key] = x if self.mode == "grad" else x.detach()
            if key in self.patch:
                pos, src, sl = self.patch[key]          # positions, clean tensor, channel slice (a head) or None
                x = x.clone(); idx = (Ellipsis, pos, sl if sl is not None else slice(None))
                x[idx] = src[idx]
                return ((x,) + tuple(args[1:]), kwargs) if args else (args, {**kwargs, "hidden_states": x})
        return f

    def close(self):
        for h in self.hs: h.remove()


def metric(model, ids, g_tok, d_tok):
    out = model(input_ids=ids[None]).logits[0, -1].float()
    return out[g_tok] - out[d_tok]


def atp_and_patch(model, hk, clean, corr, g_tok, d_tok, groups, k=10, seed=0):
    """groups: name -> LongTensor of positions. -> dict with clean / corrupted metric, AtP maps, real patching of
    the top-k and k random residual components and heads"""
    import torch
    with torch.no_grad():
        hk.mode, hk.store = "cap", {}; m_clean = metric(model, clean, g_tok, d_tok).item(); C = hk.store
    hk.mode, hk.store = "grad", {}
    with torch.enable_grad():
        m = metric(model, corr, g_tok, d_tok); m.backward()
    m_corr = m.item(); X = hk.store; hk.mode = None
    nL = len(hk.layers); resid = [[0.0] * len(GROUPS) for _ in range(nL)]; heads = [[0.0] * hk.H[i] for i in range(nL)]
    with torch.no_grad():
        for i in range(nL):
            x = X[("resid", i)]; d = (C[("resid", i)] - x.detach()).float() * x.grad.float()
            per_pos = d.sum(-1).reshape(-1, d.shape[-2]).sum(0)
            for j, gname in enumerate(GROUPS): resid[i][j] = per_pos[groups[gname]].sum().item() if len(groups[gname]) else 0.0
            x = X[("head", i)]; d = ((C[("head", i)] - x.detach()).float() * x.grad.float()).sum(-2)
            d = d.reshape(-1, hk.H[i], hk.hd[i]).sum(-1).sum(0)
            heads[i] = d.tolist()
    del X; model.zero_grad(set_to_none=True)
    comps = [("resid", i, j) for i in range(nL) for j in range(len(GROUPS)) if len(groups[GROUPS[j]])] + \
            [("head", i, h) for i in range(nL) for h in range(hk.H[i])]
    est = lambda c: resid[c[1]][c[2]] if c[0] == "resid" else heads[c[1]][c[2]]
    rng = random.Random(seed)
    top = sorted(comps, key=lambda c: -abs(est(c)))
    pick = [c for c in top if c[0] == "resid"][:k] + [c for c in top if c[0] == "head"][:k]
    rest = [c for c in comps if c not in pick]; pick += rng.sample(rest, min(2 * k, len(rest)))
    gap = m_clean - m_corr; real = []
    allpos = torch.arange(clean.shape[0], device=clean.device)
    with torch.no_grad():
        for c in pick:
            if c[0] == "resid":
                hk.patch = {("resid", c[1]): (groups[GROUPS[c[2]]], C[("resid", c[1])], None)}
            else:
                hk.patch = {("head", c[1]): (allpos, C[("head", c[1])], slice(c[2] * hk.hd[c[1]], (c[2] + 1) * hk.hd[c[1]]))}
            mp = metric(model, corr, g_tok, d_tok).item()
            real.append({"comp": list(c), "atp": est(c), "patched": mp, "restored": (mp - m_corr) / gap if gap else None})
        hk.patch = {}
    return {"m_clean": m_clean, "m_corr": m_corr, "atp_resid": resid, "atp_heads": heads, "real": real}


# ------------------------------------------------------------------ task inputs
def gi_messages(repo, issue, gold, swap=None):
    """GI's first turn as loc_agent.run_agent builds it (seed 1); swap = (gold id, distractor id): show the distractor's
    grep line and name instead of the gold's"""
    import loc_agent as la
    args, text, shown = repo.inject(gold, True, [hashlib.sha1(issue.encode()).hexdigest(), 1])
    if swap:
        g, d = swap
        gl, dl = render_line(repo, g), render_line(repo, d)
        text = text.replace(gl, dl)
        args = {"pattern": args["pattern"].replace(repo.nodes[g][1], repo.nodes[d][1])}
    msgs = [{"role": "system", "content": la.SYSTEM_VARIANTS["main"]}, {"role": "user", "content": f"Issue:\n{issue[:6000]}"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "scripted_inject", "type": "function",
             "function": {"name": "grep", "arguments": args}}]},
            {"role": "tool", "tool_call_id": "scripted_inject", "content": text}]
    return msgs, text, shown


def render_line(repo, nid):
    path = repo.nodes[nid][2]; i = repo.def_line(nid)
    return f"{path}:{i}: {repo.lines[path][i - 1].strip()[:160]}"


def render(tok, msgs, loc):
    import loc_agent as la
    tools = [la.tool_schema(t) for t in la.ARMS["GI"]] + [la.tool_schema("submit")]
    full = msgs + [{"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function",
                    "function": {"name": "submit", "arguments": {"locations": [loc]}}}]}]
    return tok.apply_chat_template(full, tools=tools, tokenize=False, enable_thinking=False)


def build(tok, inst, repos, rng, tries=400):
    """-> dict(clean ids, corrupted ids, gold / swap token, position groups) or (None, reason)"""
    import hop_depth as hd, loc_agent as la
    files = hd.load_files(os.path.join(repos, inst["repo"].replace("/", "__")), inst["base_commit"])
    repo = la.Repo(files, None, la.graph_for(inst["instance_id"], files))
    gold = hd.patch_targets(inst["patch"], repo.nodes, repo.spans)
    fc = [g for g in gold if repo.nodes[g][0] in ("function", "class")]
    if len(fc) != 1: return None, "not exactly one function/class gold"
    g = fc[0]; issue = inst["problem_statement"]
    msgs, text, shown = gi_messages(repo, issue, set(gold))
    if g not in shown: return None, "gold not injected"
    s_clean = render(tok, msgs, g)
    pool = sorted(n for n in repo.ents if repo.nodes[n][0] in ("function", "class") and n not in shown and n not in gold
                  and len(repo.by_name.get(repo.nodes[n][1], [])) == 1 and repo.nodes[n][1] != repo.nodes[g][1])
    rng.shuffle(pool)
    a_g = tok(s_clean, add_special_tokens=False)["input_ids"]
    for d in pool[:tries]:
        msgs_c, text_c, _ = gi_messages(repo, issue, set(gold), (g, d))
        s_corr = render(tok, msgs_c, g)
        b_g = tok(s_corr, add_special_tokens=False)["input_ids"]
        if len(b_g) != len(a_g): continue
        a_d = tok(render(tok, msgs, d), add_special_tokens=False)["input_ids"]
        p = next((i for i, (x, y) in enumerate(zip(a_g, a_d)) if x != y), None)
        if p is None or p < len(a_g) - 60: continue          # the first difference must lie in the submit call
        enc = tok(s_clean, add_special_tokens=False, return_offsets_mapping=True)
        off = enc["offset_mapping"][:p]
        spans = {"gold_line": [span(s_clean, render_line(repo, g), text)],
                 "gold_in_call": name_spans(s_clean, repo.nodes[g][1], s_clean.find('"pattern"', s_clean.find(issue[:6000])), s_clean.find(text)),
                 "other_lines": [span(s_clean, l, text) for l in text.split("\n") if l != render_line(repo, g)],
                 "issue": [(s_clean.find(issue[:6000]), s_clean.find(issue[:6000]) + len(issue[:6000]))]}
        end_tool = s_clean.find(text) + len(text)
        pos = {k: [] for k in GROUPS}
        for t, (a, b) in enumerate(off):
            k = next((k for k, ss in spans.items() for (x, y) in ss if x >= 0 and a < y and b > x), None)
            pos[k or ("final" if a >= end_tool else "other")].append(t)
        return {"task": inst["instance_id"], "gold": g, "swap": d, "clean": a_g[:p], "corr": b_g[:p], "g_tok": a_g[p],
                "d_tok": a_d[p], "groups": pos, "n_tokens": p}, None
    return None, "no same-length distractor"


def span(s, line, text):
    base = s.find(text); i = s.find(line, base)
    return (i, i + len(line)) if i >= 0 else (-1, -1)


def name_spans(s, name, start, before):
    """occurrences of the gold name in the scripted grep call's pattern (between its "pattern" key and the tool output)"""
    out, i = [], max(start, 0)
    while (i := s.find(name, i)) >= 0 and i < before:
        out.append((i, i + len(name))); i += len(name)
    return out


# ------------------------------------------------------------------ commands
def run(a):
    import torch, pandas as pd
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import loc_agent as la
    la.GRAPH_CACHE = a.graphs
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda").eval()
    for p in model.parameters(): p.requires_grad_(False)
    hk = Hooks(model)
    insts = pd.read_parquet(a.data).to_dict("records"); random.Random(0).shuffle(insts)
    done = {json.loads(l)["task"] for l in open(a.out)} if os.path.exists(a.out) else set()
    n_ok, skips, rng = len(done), {}, random.Random(1)
    with open(a.out, "a") as f:
        for inst in insts:
            if n_ok >= a.n: break
            if inst["instance_id"] in done: continue
            t0 = time.time()
            try:
                x, why = build(tok, inst, a.repos, rng)
            except Exception as e:
                x, why = None, f"build error {type(e).__name__}"
            if x is None: skips[why] = skips.get(why, 0) + 1; continue
            dev = model.device
            groups = {k: torch.tensor(v, dtype=torch.long, device=dev) for k, v in x["groups"].items()}
            torch.cuda.reset_peak_memory_stats()
            r = atp_and_patch(model, hk, torch.tensor(x["clean"], device=dev), torch.tensor(x["corr"], device=dev),
                              x["g_tok"], x["d_tok"], groups, k=a.k)
            rec = {"task": x["task"], "model": a.model, "gold": x["gold"], "swap": x["swap"], "n_tokens": x["n_tokens"],
                   "group_sizes": {k: len(v) for k, v in x["groups"].items()}, "secs": round(time.time() - t0, 1),
                   "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1), **r}
            f.write(json.dumps(rec) + "\n"); f.flush(); n_ok += 1
            print(f"[{n_ok}/{a.n}] {x['task']} tokens={x['n_tokens']} clean={r['m_clean']:+.2f} corr={r['m_corr']:+.2f} "
                  f"secs={rec['secs']} peak={rec['peak_gb']}GB", flush=True)
    print("skipped:", json.dumps(skips))


def per_task(r, min_gap):
    """-> (AtP / gap and real restored fractions of the patched components, final-position and gold-line AtP fractions)"""
    gap = r["m_clean"] - r["m_corr"]
    if gap <= min_gap: return None
    est = [x["atp"] / gap for x in r["real"]]; real = [x["restored"] for x in r["real"]]
    col = lambda g: sum(row[GROUPS.index(g)] for row in r["atp_resid"]) / gap / len(r["atp_resid"])
    return est, real, col("final"), col("gold_line")


def stats(R, a):
    """pilot pass statistics of one model on the task records R"""
    import numpy as np
    from scipy.stats import spearmanr
    gap = np.array([r["m_clean"] - r["m_corr"] for r in R]); T = [t for t in (per_task(r, a.min_gap) for r in R) if t]
    est = [e for t in T for e in t[0]]; real = [x for t in T for x in t[1]]
    rho = spearmanr(est, real).statistic if len(est) > 2 else float("nan")
    return {"share_gap_gt_min": float((gap > a.min_gap).mean()), "spearman_atp_vs_real": float(rho)}


def summary(a):
    """pass table; 95% task-bootstrap CIs; 'tight' = a statistic within 0.10 of its threshold or its CI crossing it"""
    import numpy as np
    out, rng = {}, np.random.default_rng(0)
    for p in a.inputs:
        R = [json.loads(l) for l in open(p)]
        if not R: continue
        s = stats(R, a); thr = {"share_gap_gt_min": a.min_share, "spearman_atp_vs_real": a.min_rho}
        boots = [stats([R[i] for i in rng.integers(0, len(R), len(R))], a) for _ in range(a.reps)]
        clean = np.array([r["m_clean"] for r in R])
        s.update({"n_tasks": len(R), "median_gap": float(np.median([r["m_clean"] - r["m_corr"] for r in R])),
                  "share_clean_prefers_gold": float((clean > 0).mean()), "peak_gb": max(r["peak_gb"] for r in R),
                  "secs_per_task": float(np.mean([r["secs"] for r in R]))})
        s["ci95"] = {k: [float(np.nanpercentile([b[k] for b in boots], q)) for q in (2.5, 97.5)] for k in thr}
        s["pass"] = all(s[k] >= v for k, v in thr.items())
        s["tight"] = any(abs(s[k] - v) < 0.10 or s["ci95"][k][0] < v <= s["ci95"][k][1] for k, v in thr.items())
        out[R[0]["model"]] = s
    json.dump(out, open(a.out, "w"), indent=1); print(json.dumps(out, indent=1))
    print("TIGHT" if any(s["tight"] for s in out.values()) else "NOT_TIGHT")
    return out


def power(a, grid=(100, 200, 300, 400, 500, 750, 1000)):
    """resampling power analysis from the pilot records: for n tasks per model, (1) the probability that each model passes
    the pilot criteria, (2) the power of the small - large model contrast (Welch t, alpha 0.05) of the final-position and
    gold-line AtP fractions. Eligible test tasks: about 60% of the 500 (one function/class gold), x the GI draws (seeds) used."""
    import numpy as np
    from scipy.stats import ttest_ind
    rng = np.random.default_rng(0)
    M = {}
    for p in a.inputs:
        R = [json.loads(l) for l in open(p)]
        if R: M[R[0]["model"]] = R
    names = list(M); out = {"models": names, "grid": {}}
    for n in grid:
        row = {}
        for m, R in M.items():
            ok = [all(v >= t for v, t in zip(stats([R[i] for i in rng.integers(0, len(R), n)], a).values(), (a.min_share, a.min_rho)))
                  for _ in range(a.reps // 10)]
            row[f"p_pass[{m}]"] = float(np.mean(ok))
        if len(names) >= 2:
            T = {m: [t for t in (per_task(r, a.min_gap) for r in M[m]) if t] for m in names[:2]}
            for k, nm in ((2, "final"), (3, "gold_line")):
                x0 = np.array([t[k] for t in T[names[0]]]); x1 = np.array([t[k] for t in T[names[1]]])
                if len(x0) > 2 and len(x1) > 2:
                    hits = [ttest_ind(rng.choice(x0, n), rng.choice(x1, n), equal_var=False).pvalue < 0.05 for _ in range(a.reps // 10)]
                    row[f"power_contrast_{nm}"] = float(np.mean(hits)); row[f"observed_diff_{nm}"] = float(x0.mean() - x1.mean())
        out["grid"][n] = row
    need = {k: next((n for n in grid if out["grid"][n].get(k, 0) >= 0.8), None) for k in out["grid"][grid[0]]
            if k.startswith(("p_pass", "power_"))}
    out["n_for_80pct"] = need
    json.dump(out, open(a.out, "w"), indent=1); print(json.dumps(out, indent=1))
    return out


class Ablate:
    """mean-ablation of attention heads: each chosen head's slice of the o_proj input is replaced, at every position,
    by its mean over the positions of the task's clean prompt (captured first with capture=True)"""

    def __init__(self, hk):
        self.hk, self.heads, self.mean, self.capture = hk, set(), {}, False
        self.hs = [L.self_attn.o_proj.register_forward_pre_hook(self._f(i)) for i, L in enumerate(hk.layers)]

    def _f(self, i):
        def f(mod, args):
            x = args[0]
            if self.capture: self.mean[i] = x.detach().reshape(-1, x.shape[-1]).float().mean(0); return None
            hs = [h for (l, h) in self.heads if l == i]
            if not hs: return None
            x = x.clone(); d = self.hk.hd[i]
            for h in hs: x[..., h * d:(h + 1) * d] = self.mean[i][h * d:(h + 1) * d].to(x.dtype)
            return (x,) + tuple(args[1:])
        return f

    def close(self):
        for h in self.hs: h.remove()


def top_heads(patch_file, k, min_n=20, min_layer=0):
    """heads ranked by mean real restored fraction in the full patching records (tasks with gap > 1 logit); layers below
    min_layer are excluded (early heads break generation generically rather than the use of the shown answer)"""
    import numpy as np
    by = {}
    for r in map(json.loads, (gzip.open(patch_file, "rt") if patch_file.endswith(".gz") else open(patch_file))):
        if r["m_clean"] - r["m_corr"] <= 1: continue
        for x in r["real"]:
            if x["comp"][0] == "head" and x["restored"] is not None and x["comp"][1] >= min_layer:
                by.setdefault(tuple(x["comp"][1:]), []).append(x["restored"])
    ranked = sorted(((float(np.mean(v)), k_) for k_, v in by.items() if len(v) >= min_n), reverse=True)
    return [k_ for _, k_ in ranked[:k]]


def ablate(a):
    """PART2 2.2: ablate the top-k heads from full patching (and k random heads from the same layers, 3 draws) on the GI
    first turn; outcomes: the gold - swap logit metric, and whether the greedy first action names the gold file or definition"""
    import torch, pandas as pd
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import loc_agent as la
    la.GRAPH_CACHE = a.graphs
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda").eval()
    for p in model.parameters(): p.requires_grad_(False)
    hk = Hooks(model); ab = Ablate(hk)
    top = top_heads(a.patch_file, a.k, min_layer=int(a.min_layer_frac * len(hk.layers) + 0.999)); rng = random.Random(0)
    pool = [(l, h) for l in sorted({l for l, _ in top}) for h in range(hk.H[l]) if (l, h) not in top]
    conds = {"none": [], "top": top, **{f"rand{j}": [pool[i] for i in rng.sample(range(len(pool)), min(len(top), len(pool)))] for j in range(3)}}
    print("top heads", top, flush=True)
    insts = pd.read_parquet(a.data).to_dict("records"); random.Random(0).shuffle(insts)
    n_ok, rng2, dev = 0, random.Random(1), model.device
    with open(a.out, "w") as f:
        for inst in insts:
            if n_ok >= a.n: break
            try: x, why = build(tok, inst, a.repos, rng2)
            except Exception: x = None
            if x is None: continue
            import hop_depth as hd
            files = hd.load_files(os.path.join(a.repos, inst["repo"].replace("/", "__")), inst["base_commit"])
            repo = la.Repo(files, None, la.graph_for(inst["instance_id"], files))
            gold = set(hd.patch_targets(inst["patch"], repo.nodes, repo.spans))
            msgs, _, _ = gi_messages(repo, inst["problem_statement"], gold)
            tools = [la.tool_schema(t) for t in la.ARMS["GI"]] + [la.tool_schema("submit")]
            gen_ids = tok.apply_chat_template(msgs, tools=tools, add_generation_prompt=True, enable_thinking=False, return_tensors="pt", return_dict=True)["input_ids"].to(dev)
            g = x["gold"]; gpath = repo.nodes[g][2]
            names = [q for q in g.split(":", 1)[1].split(".") if not q.startswith("__")]   # Class.method -> Class, method
            clean = torch.tensor(x["clean"], device=dev)
            ab.heads, ab.capture = set(), True
            with torch.no_grad(): model(input_ids=clean[None])
            ab.capture = False
            rec = {"task": x["task"], "model": a.model, "gold": g, "top_heads": top}
            for c, hs in conds.items():
                ab.heads = set(hs)
                with torch.no_grad():
                    mval = metric(model, clean, x["g_tok"], x["d_tok"]).item()
                    out = model.generate(gen_ids, max_new_tokens=a.max_new, do_sample=False)
                txt = tok.decode(out[0, gen_ids.shape[1]:], skip_special_tokens=False)
                rec[c] = {"metric": mval, "hit": gpath in txt or any(q in txt for q in names), "call": wellformed(txt), "text": txt[:400]}
            ab.heads = set()
            f.write(json.dumps(rec) + "\n"); f.flush(); n_ok += 1
            print(f"[{n_ok}/{a.n}] {x['task']} " + " ".join(f"{c}={rec[c]['metric']:+.2f}/{int(rec[c]['hit'])}" for c in conds), flush=True)
    ab.close()


def wellformed(txt):
    """a complete tool call with a JSON object naming the tool (Qwen3 hermes format: <tool_call>{...}</tool_call>)"""
    import re
    m = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", txt, re.S)
    try: return bool(m) and "name" in json.loads(m.group(1))
    except ValueError: return False


def ablate_summary(a):
    """per model: well-formed-call rate, gold-vs-swap metric and first-action gold rate by condition; paired bootstrap of the
    top - random drop, for the hit rate both unconditional and conditional on a well-formed call (generic breakage shows
    up as a call-rate drop, not as a conditional hit-rate drop)"""
    import numpy as np
    out, rng = {}, np.random.default_rng(0)
    conds = ("none", "top", "rand0", "rand1", "rand2")
    ci = lambda d: [float(np.percentile([d[rng.integers(0, len(d), len(d))].mean() for _ in range(a.reps)], q)) for q in (2.5, 97.5)] if len(d) else None
    for p in a.inputs:
        R = [json.loads(l) for l in (gzip.open(p, "rt") if p.endswith(".gz") else open(p))]
        if not R: continue
        for r in R:
            for c in conds: r[c].setdefault("call", wellformed(r[c].get("text", "")))
        rand = lambda r, k: np.mean([float(r[f"rand{j}"][k]) for j in range(3)])
        d_m = np.array([rand(r, "metric") - r["top"]["metric"] for r in R])
        d_h = np.array([rand(r, "hit") - float(r["top"]["hit"]) for r in R])
        d_c = np.array([rand(r, "call") - float(r["top"]["call"]) for r in R])
        cond = []
        for r in R:   # tasks where the top condition and at least one random draw gave a well-formed call
            rc = [float(r[f"rand{j}"]["hit"]) for j in range(3) if r[f"rand{j}"]["call"]]
            if r["top"]["call"] and rc: cond.append(np.mean(rc) - float(r["top"]["hit"]))
        cond = np.array(cond)
        out[R[0]["model"]] = {"n_tasks": len(R), "top_heads": R[0]["top_heads"],
                              "call_rate": {c: float(np.mean([r[c]["call"] for r in R])) for c in conds},
                              "hit_rate": {c: float(np.mean([r[c]["hit"] for r in R])) for c in conds},
                              "hit_rate_given_call": {c: (float(np.mean([r[c]["hit"] for r in R if r[c]["call"]])) if any(r[c]["call"] for r in R) else None) for c in conds},
                              "metric_mean": {c: float(np.mean([r[c]["metric"] for r in R])) for c in conds},
                              "extra_metric_drop_top_vs_random": float(d_m.mean()), "ci95_metric": ci(d_m),
                              "extra_call_drop_top_vs_random": float(d_c.mean()), "ci95_call": ci(d_c),
                              "extra_hit_drop_top_vs_random": float(d_h.mean()), "ci95_hit": ci(d_h),
                              "extra_hit_drop_given_call": float(cond.mean()) if len(cond) else None, "n_given_call": len(cond), "ci95_hit_given_call": ci(cond)}
    json.dump(out, open(a.out, "w"), indent=1); print(json.dumps(out, indent=1))


def selftest():
    """a small random Qwen3: patching the residual stream entering layer 0 at every position restores the clean metric
    exactly; patching nothing restores nothing; AtP is exact for the embedding-level patch of a linear readout direction
    up to curvature, so its sign must match the real effect on most components"""
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=97, hidden_size=64, intermediate_size=128, num_hidden_layers=3, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=16, max_position_embeddings=128)
    model = Qwen3ForCausalLM(cfg).eval()
    for p in model.parameters(): p.requires_grad_(False)
    hk = Hooks(model); assert len(hk.layers) == 3 and hk.H == [4] * 3 and hk.hd == [16] * 3
    clean = torch.randint(0, 97, (20,)); corr = clean.clone(); corr[5:8] = torch.randint(0, 97, (3,))
    groups = {k: torch.tensor([], dtype=torch.long) for k in GROUPS}
    groups["gold_line"] = torch.arange(5, 8); groups["other"] = torch.tensor([i for i in range(20) if not 5 <= i < 8])
    r = atp_and_patch(model, hk, clean, corr, 3, 4, groups, k=3)
    by = {tuple(x["comp"]): x for x in r["real"]}
    full = ("resid", 0, GROUPS.index("gold_line"))
    assert full in by and abs(by[full]["restored"] - 1) < 1e-4, by.get(full)          # layer 0, the changed positions = clean run
    other = ("resid", 0, GROUPS.index("other"))
    if other in by: assert abs(by[other]["restored"]) < 1e-4, by[other]               # unchanged positions: nothing to restore
    signs = [np.sign(x["atp"]) == np.sign(x["patched"] - r["m_corr"]) for x in r["real"] if abs(x["patched"] - r["m_corr"]) > 1e-3]
    assert sum(signs) >= 0.6 * len(signs), signs
    ab = Ablate(hk); ab.capture = True
    with torch.no_grad(): model(input_ids=clean[None])
    ab.capture = False; base = metric(model, clean, 3, 4).item()
    ab.heads = set(); assert abs(metric(model, clean, 3, 4).item() - base) < 1e-5
    ab.heads = {(l, h) for l in range(3) for h in range(4)}; assert abs(metric(model, clean, 3, 4).item() - base) > 1e-4
    ab.close(); hk.close(); print("patching selftest OK")


if __name__ == "__main__":
    import numpy as np
    if "--selftest" in sys.argv: selftest(); sys.exit()
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["run", "summary", "power", "ablate", "ablate-summary"])
    ap.add_argument("--model"); ap.add_argument("--data"); ap.add_argument("--repos"); ap.add_argument("--graphs")
    ap.add_argument("--n", type=int, default=50); ap.add_argument("--k", type=int, default=10); ap.add_argument("--out", required=True)
    ap.add_argument("--inputs", nargs="+"); ap.add_argument("--min-gap", type=float, default=1.0)
    ap.add_argument("--min-share", type=float, default=0.6); ap.add_argument("--min-rho", type=float, default=0.5)
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--patch-file"); ap.add_argument("--max-new", type=int, default=160)
    ap.add_argument("--min-layer-frac", type=float, default=0.25, help="ablate: exclude heads in the first quarter of layers")
    a = ap.parse_args()
    {"run": run, "summary": summary, "power": power, "ablate": ablate, "ablate-summary": ablate_summary}[a.cmd](a)

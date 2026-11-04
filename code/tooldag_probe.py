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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loc_agent import ARMS, tool_schema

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
# Model families. call_end: the token closing a tool call (the call boundary is the token after it); resp_end: the token
# closing a tool response (the PR6 patch site); parts: the server hands this template OpenAI content parts.
FAMILY = {"qwen": {"call_end": "</tool_call>", "resp_open": "<tool_response>", "resp_end": "</tool_response>", "parts": False},
          "gemma": {"call_end": "<tool_call|>", "resp_open": "<|tool_response>", "resp_end": "<tool_response|>", "parts": True}}
TOOL_FAMILY = {"grep": "G", "read_file": "G", "list_dir": "G", "semantic_search": "E", "find_entity": "T", "graph_neighbors": "T",
               "graph_closure": "T"}


def response_spans(H, open_id, end_id, start=0):
    """[(ordinal, first content position, closing position)] of the tool responses whose closing token lies at or after
    `start` in the token list H; ordinal = index among all tool responses of H"""
    out, n, o = [], 0, None
    for p_, x in enumerate(H):
        if x == open_id: o = p_
        elif x == end_id:
            if p_ >= start and o is not None: out.append((n, o + 1, p_))
            n += 1; o = None
    return out


def answered_tool_messages(msgs):
    """index of the tool message answering each answered non-submit call, in calls_of order"""
    pending, out = {}, []
    order = []
    for k, m in enumerate(msgs[2:], 2):
        for c in m.get("tool_calls") or []:
            if c["function"]["name"] != "submit": pending[c.get("id", c["function"]["name"])] = len(order); order.append(None)
        if m["role"] == "tool":
            q = pending.get(m.get("tool_call_id"))
            if q is not None: order[q] = k
    return [k for k in order if k is not None]


def call_labels(msgs, res_row):
    """per answered non-submit call (calls_of order): (gold shown?, nodes shown, characters shown), from the harness log;
    None if the log's call entries do not line up with the trajectory"""
    steps = [st for st in (res_row or {}).get("steps") or [] if st.get("tool") not in (None, "submit") and not st.get("scripted")]
    _, allc, _ = calls_of(msgs, keep_unanswered=True)
    if len(steps) != len(allc): return None
    return [(bool(st.get("gold_revealed")), int(st.get("n_revealed") or 0), int(st.get("obs_chars") or 0)) for st, c in zip(steps, allc) if c[2] is not None]


def family_of(model_name): return "gemma" if "gemma" in model_name.lower() else "qwen"


def ids_of(x): return list(x["input_ids"] if not isinstance(x, list) else x)


class RenderError(Exception):
    pass


def server_msgs(msgs, fam):
    """The messages exactly as vLLM hands them to the chat template: tool-call arguments parsed from JSON strings to
    objects (vLLM _postprocess_messages), and, for Gemma 4 (whose template takes OpenAI content parts), every string
    content turned into [{'type': 'text', 'text': ...}]. With this, rendered prompt sizes equal the harness's logged
    prompt_tokens on every turn checked (Qwen3-0.6B 1,473/1,473; Gemma 4 E2B 2,222/2,222; 12B 6,353/6,353)."""
    out = []
    for m in msgs:
        m = dict(m)
        if m.get("tool_calls"):
            tc = []
            for c in m["tool_calls"]:
                a = c["function"].get("arguments")
                if isinstance(a, str):
                    try: a = json.loads(a) if a.strip() else {}
                    except json.JSONDecodeError: a = {}
                tc.append({**c, "function": {**c["function"], "arguments": a if a is not None else {}}})
            m["tool_calls"] = tc
        if FAMILY[fam]["parts"] and isinstance(m.get("content"), str): m["content"] = [{"type": "text", "text": m["content"]}]
        out.append(m)
    return out


def logged_steps(res_row):
    """first step entry per model request (a turn with several tool calls logs one entry per call)"""
    first = {}
    for st in (res_row or {}).get("steps") or []:
        if st.get("prompt_tokens") and st["step"] not in first: first[st["step"]] = st
    return [first[k] for k in sorted(first)]


def views(tok, msgs, tools, fam="qwen", think=False):
    """Generation-time views. For each assistant message k: H_k = history render of msgs[:k] (exactly what the server
    was sent); G_k = the same with the generation prompt; gtail = G_k beyond H_k (e.g. Qwen3's empty think block).
    The canonical generated part is the history render of msgs[:k+1] beyond H_k, minus its longest common prefix with
    gtail (Qwen3 keeps the think block on the last turn; Gemma 4 12B drops the empty thought channel from history).
    turn = gtail + generated. This is the template's rendering of the PARSED call (canonical replay); extract() swaps in
    the logged generated token ids when present (exact replay).
    -> [(k, H_k, turn, len(G_k), len(gtail))]; raises RenderError if the template is not prefix-consistent."""
    sm = server_msgs(msgs, fam)
    r = lambda m, g: ids_of(tok.apply_chat_template(m, tools=tools, enable_thinking=think, tokenize=True, add_generation_prompt=g))
    out = []
    for k, m in enumerate(sm):
        if m["role"] != "assistant": continue
        Hk, Gk, Hk1 = r(sm[:k], False), r(sm[:k], True), r(sm[:k + 1], False)
        if Gk[:len(Hk)] != Hk: raise RenderError(f"generation prompt does not extend the history at turn {k}")
        c0 = lcp(Hk, Hk1)
        # Gemma 4 closes a model turn holding text + a tool call with '<turn|>' while it is the last message, and drops
        # that token once the next message exists: the history is append-only except for <= REWRITE_MAX final tokens
        if c0 < len(Hk) - REWRITE_MAX: raise RenderError(f"history render not prefix-consistent at turn {k}")
        gtail, tail = Gk[len(Hk):], Hk1[c0:]
        c = lcp(gtail, tail)
        out.append((k, Hk, gtail + tail[c:], len(Gk), len(gtail)))
    return out


REWRITE_MAX = 3


def lcp(a, b):
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]: n += 1
    return n


def crop_to(cache, n):
    d = cache.get_seq_length() - n
    if d > 0: cache.crop(-d)


def exact_turn(turn, ng, gen, end_id):
    """generation-prompt tail + logged generated ids; if the logged ids stop at the last call's end marker (the stop
    token is not always returned), the template's tokens after that marker are appended so the boundary exists"""
    t = turn[:ng] + list(gen)
    if t and t[-1] == end_id and end_id in turn[ng:]:
        last = len(turn) - 1 - turn[::-1].index(end_id)
        t += turn[last + 1:]
    return t


def load_lm(name, device, random_init=False, dtype=None):
    """Qwen3: AutoModelForCausalLM. Gemma 4 (multimodal checkpoints; the 12B is a different architecture class from
    E2B/E4B): AutoModelForMultimodalLM, falling back to AutoModelForImageTextToText. FP8 checkpoints keep their own
    quantization; on CUDA the model is split over all visible GPUs."""
    import torch, transformers as T
    dt = getattr(torch, dtype) if dtype else torch.bfloat16 if device == "cuda" else torch.float32   # dtype: e.g. float32 on GPUs without bf16 (V100)
    cls = T.AutoModelForCausalLM if family_of(name) == "qwen" else (getattr(T, "AutoModelForMultimodalLM", None) or T.AutoModelForImageTextToText)
    if random_init:   # control: same architecture and tokenizer, untrained weights (seed 0)
        torch.manual_seed(0)
        return cls.from_config(T.AutoConfig.from_pretrained(name), dtype=dt, attn_implementation="sdpa").to(device).eval()
    m = cls.from_pretrained(name, dtype="auto" if "FP8" in name else dt, attn_implementation="sdpa",
                            device_map="auto" if device == "cuda" else None).eval()
    return m if device == "cuda" else m.to(device)


def decoder(model):
    """(token-embedding module, list of decoder blocks) of the TEXT decoder: the module holding both embed_tokens and a
    'layers' ModuleList, outside any vision/audio tower (Qwen3: model.model; Gemma 4: model.model.language_model)"""
    import torch
    best = None
    for name, mod in model.named_modules():
        if any(x in name for x in ("vision", "audio")): continue
        if hasattr(mod, "embed_tokens") and isinstance(getattr(mod, "layers", None), torch.nn.ModuleList):
            if best is None or len(mod.layers) > len(best.layers): best = mod
    if best is None: raise RuntimeError("text decoder not found")
    return best.embed_tokens, list(best.layers)


def alt_positions(tok, turn, ends):
    """alternative position per call: the last token of the call's arguments = the last token before the end marker
    that is not whitespace, a closing brace/quote or a string delimiter"""
    out = []
    for e in ends:
        q = e - 1
        while q > 0 and tok.decode([turn[q]]).strip() in ("", "}", '"', '}"', "<|\"|>", '"}', "}}"): q -= 1
        out.append(q)
    return out


def traj_key(t):
    """(instance_id, arm[, source model]); the source is set on common-input trajectories, which mix models"""
    return (t["instance_id"], t["arm"]) + ((t["source"],) if t.get("source") else ())


def select_trajectories(traces, n, ids=None):
    """trajectories with >= 2 answered non-submit calls; ids (set of traj_key tuples) restricts to those, in file order;
    otherwise n by round-robin over arms, each arm list shuffled with random.Random(0)"""
    trajs = [t for t in map(json.loads, open(traces)) if len(calls_of(t["messages"])[1]) >= 2]
    if ids is not None: return [t for t in trajs if traj_key(t) in ids]
    rng = random.Random(0); by_arm = collections.defaultdict(list)
    for t in trajs: by_arm[t["arm"]].append(t)
    for v in by_arm.values(): rng.shuffle(v)
    pick, k = [], 0
    while len(pick) < n and any(by_arm.values()):
        arm = sorted(by_arm)[k % len(by_arm)]; k += 1
        if by_arm[arm]: pick.append(by_arm[arm].pop())
    return pick


def prepare(tok, t, res_row, fam, think, foreign, end_id, check):
    """-> (views with the replayed turns, replay mode, per-turn logged log-probs) or None (dropped and counted)"""
    msgs = t["messages"]; tools = [tool_schema(x) for x in ARMS[t["arm"]] + ["submit"]]
    try:
        V = views(tok, msgs, tools, fam, think)
    except RenderError:
        check["dropped_render"] += 1; return None
    steps = logged_steps(res_row)
    if foreign:   # another model's trajectory rendered with this model's template: canonical, no size check
        check["replay_foreign"] += 1; return V, "foreign", [None] * len(V)
    for (k, Hk, turn, nG, _), st in zip(V, steps):
        check["prompt_match" if nG == st["prompt_tokens"] else "prompt_mismatch"] += 1
    gen = [st.get("completion_token_ids") for st in steps]; lps = [st.get("completion_logprobs") for st in steps]
    if len(gen) == len(V) and all(gen):
        check["replay_exact"] += 1
        return [(k, Hk, exact_turn(turn, ng, g, end_id), nG, ng) for (k, Hk, turn, nG, ng), g in zip(V, gen)], "exact", lps
    check["replay_canonical"] += 1
    return V, "canonical", [None] * len(V)


def extract(a):
    import numpy as np, torch
    from transformers import AutoTokenizer, DynamicCache
    fam = family_of(a.model)
    tok = AutoTokenizer.from_pretrained(a.model)
    res = {(r["instance_id"], r["arm"]): r for r in map(json.loads, open(a.results))} if a.results else {}
    ids = {tuple(l.split()) for l in open(a.ids) if l.strip()} if a.ids else None
    pick = select_trajectories(a.traces, a.n, ids)
    print(f"model {a.model} ({fam}); selected {len(pick)} {collections.Counter(t['arm'] for t in pick)}", flush=True)
    model = load_lm(a.model, a.device, a.random_init)
    emb, blocks = decoder(model); L = len(blocks); layers = layer_ids(L)
    cap, POS, SEG, segcap = {}, {"p": None}, {"s": None}, {}
    def hook(l):
        def f(_, __, out):
            h = out[0] if isinstance(out, tuple) else out
            if POS["p"] is not None: cap[l] = h[0, POS["p"]].float().cpu()
            if SEG["s"] is not None:   # tool responses fed in this chunk: closing-token state and mean over the content tokens
                segcap[l] = [(h[0, e].float().cpu(), h[0, s0:e].float().mean(0).cpu() if e > s0 else h[0, e].float().cpu()) for s0, e in SEG["s"]]
        return f
    hs = [emb.register_forward_hook(hook(0))] + [blocks[l - 1].register_forward_hook(hook(l)) for l in layers if l > 0]
    end_id = tok.convert_tokens_to_ids(FAMILY[fam]["call_end"])
    ropen_id, rend_id = tok.convert_tokens_to_ids(FAMILY[fam]["resp_open"]), tok.convert_tokens_to_ids(FAMILY[fam]["resp_end"])
    X, XA, XR, XRS, meta, check = [], [], [], [], [], collections.Counter()
    for ti, t in enumerate(pick):
        msgs = t["messages"]
        issue, allcalls, _ = calls_of(msgs, keep_unanswered=True)   # every non-submit call, in boundary order
        prep = prepare(tok, t, res.get((t["instance_id"], t["arm"])), fam, a.think, a.foreign, end_id, check)
        if prep is None: continue
        V, mode, gen_lps = prep
        cache, cached, vecs, alts, ok, agree, n_gen, lp_diffs = DynamicCache(), [], [], [], True, 0, 0, []
        resp = {}   # tool-response ordinal -> (closing-token states, content-mean states), (7, d) each
        with torch.no_grad():
            for ti_turn, (k, Hk, turn, _, ng) in enumerate(V):
                if len(Hk) + len(turn) > a.max_tok: break
                c = 0 if a.no_cache else lcp(cached, Hk)  # the history cache is rolled back to its common prefix with H_k
                if c < len(cached): check["cache_rollback"] += c > 0; crop_to(cache, c); cached = cached[:c]
                if len(Hk) > c:                           # extend it to H_k, capturing the tool responses fed in this chunk
                    POS["p"] = None
                    spans = [sp for sp in response_spans(Hk, ropen_id, rend_id, c) if sp[1] >= c and sp[0] not in resp]
                    if Hk.count(rend_id) != sum(1 for m_ in msgs[:k] if m_["role"] == "tool"):   # e.g. the closing string inside an output
                        check["response_count_mismatch"] += 1; spans = []
                    SEG["s"] = [(s0 - c, e - c) for _, s0, e in spans] or None; segcap.clear()
                    model(torch.tensor([Hk[c:]], device=model.device), past_key_values=cache, use_cache=True, logits_to_keep=1); cached = list(Hk)
                    for q, (n_, _, _) in enumerate(spans):
                        resp[n_] = (np.stack([segcap[l][q][0].numpy() for l in layers]), np.stack([segcap[l][q][1].numpy() for l in layers]))
                    SEG["s"] = None
                names = [c["function"]["name"] for c in msgs[k].get("tool_calls") or []]
                # a turn with no parsed call (e.g. malformed <tool_call> text the server could not parse) has no boundary
                ends = [i for i, x in enumerate(turn) if x == end_id and i + 1 < len(turn)] if names else []
                if len(ends) != len(names): check["dropped_boundary"] += 1; ok = False; break
                keep = [n_ != "submit" for n_ in names]
                bpos = [e + 1 for e, kp in zip(ends, keep) if kp]
                apos = [p_ for p_, kp in zip(alt_positions(tok, turn, ends), keep) if kp]
                POS["p"] = torch.tensor(bpos + apos) if bpos else None
                gen = len(turn) - ng                      # generated part of the turn (after the generation-prompt tail)
                o = model(torch.tensor([turn], device=model.device), past_key_values=cache, use_cache=True, logits_to_keep=gen + 1)
                pred = o.logits[0, :-1].argmax(-1).tolist(); tgt = turn[ng:]   # token agreement: argmax vs the replayed token
                agree += sum(int(p_ == t_) for p_, t_ in zip(pred, tgt)); n_gen += len(tgt)
                if mode == "exact" and gen_lps[ti_turn]:   # numerics: HF log-prob of each generated token vs vLLM's logged one
                    lg = torch.log_softmax(o.logits[0, :-1].float(), -1)
                    lps = lg[torch.arange(len(tgt)), torch.tensor(tgt)].tolist()
                    lp_diffs += [abs(a_ - b_) for a_, b_ in zip(lps, gen_lps[ti_turn])]
                nb = len(bpos)
                vecs += [np.stack([cap[l][q].numpy() for l in layers]) for q in range(nb)]
                alts += [np.stack([cap[l][nb + q].numpy() for l in layers]) for q in range(nb)]
                crop_to(cache, len(cached))
        n = min(len(vecs), len(allcalls))                 # rows align with allcalls by index
        idx = [c for c in range(n) if allcalls[c][2] is not None]   # keep only calls that received an output
        if not ok or len(idx) < 2: check["dropped_short"] += 1; continue
        calls = [allcalls[c] for c in idx]
        X.append(np.stack([vecs[c] for c in idx]).astype("float16")); XA.append(np.stack([alts[c] for c in idx]).astype("float16"))
        # tool-response states aligned with the kept calls: call -> its tool message -> that message's ordinal among tool messages
        tool_ord = {k_: n_ for n_, k_ in enumerate(k_ for k_, m_ in enumerate(msgs) if m_["role"] == "tool")}
        sites = answered_tool_messages(msgs)          # tool-message index per answered non-submit call, calls_of order
        have = [tool_ord.get(sites[q]) in resp if q < len(sites) else False for q in range(len(calls))]
        zero = np.zeros((len(layers), X[-1].shape[2]), "float32")
        XR.append(np.stack([resp[tool_ord[sites[q]]][0] if have[q] else zero for q in range(len(calls))]).astype("float16"))
        XRS.append(np.stack([resp[tool_ord[sites[q]]][1] if have[q] else zero for q in range(len(calls))]).astype("float16"))
        labels = call_labels(msgs, res.get((t["instance_id"], t["arm"])))
        check["responses_captured"] += sum(have); check["responses_missing"] += len(have) - sum(have)
        if labels is None or len(labels) != len(calls): check["labels_unaligned"] += 1
        A, B, TR = oracle(issue, calls)
        meta.append({"instance_id": t["instance_id"], "arm": t["arm"], "source": t.get("source"), "n_calls": len(calls), "keep": list(range(len(calls))),
                     "tools": [c_[0] for c_ in calls], "A": sorted(A), "B": sorted(B), "TR": sorted(TR), "n_tok": len(cached),
                     "token_agreement": agree / max(n_gen, 1), "n_generated_tokens": n_gen, "replay": mode,
                     "logprob_absdiff_mean": (sum(lp_diffs) / len(lp_diffs)) if lp_diffs else None,
                     "issue": issue, "args": [c_[1] for c_ in calls], "outputs": [c_[2] for c_ in calls],
                     "response_captured": have, "gold_shown": [l_[0] for l_ in labels] if labels and len(labels) == len(calls) else None,
                     "nodes_shown": [l_[1] for l_ in labels] if labels and len(labels) == len(calls) else None,
                     "submitted": (res.get((t["instance_id"], t["arm"])) or {}).get("submitted"),
                     "gold": (res.get((t["instance_id"], t["arm"])) or {}).get("gold")})
        if (ti + 1) % 25 == 0: print(f"[{ti + 1}/{len(pick)}] kept {len(meta)} {dict(check)}", flush=True)
    for h in hs: h.remove()
    np.savez_compressed(a.out, X=np.array(X, dtype=object), XA=np.array(XA, dtype=object), XR=np.array(XR, dtype=object), XRS=np.array(XRS, dtype=object),
                        meta=json.dumps({"model": a.model, "family": fam, "random_init": a.random_init, "foreign": a.foreign,
                                         "think": a.think, "layers": layers, "L": L, "check": dict(check), "trajs": meta}))
    print("wrote", a.out, len(meta), "trajectories", dict(check), flush=True)


# ------------------------------------------------------------------ analyze
# Primary probe: low-rank bilinear  s(i,j) = (U h_i)·(V h_j) [+ node terms a·h_i + c·h_j] [+ w·features(i,j)] + b,
# h = call vector pooled over the 7 depths, standardised on the training fold. Fixed hyper-parameters (no tuning):
# rank 32, Adam lr 1e-3, 300 full-batch epochs, weight decay 1e-4 on U, V, a, c; balanced BCE; seed 0;
# U, V initialised so the bilinear term starts near zero (score sd 0.1), node/feature weights at zero.
# Two stages: node/features to convergence -> frozen offset; bilinear on top, epochs chosen on 20% of the training tasks.
# A probe is named by its parts: bil, node, pos (position features), lex (lexical-overlap features).
#   D_pos = AUROC(bil+pos) - AUROC(pos)                          (PR1: decodable beyond order)
#   D_rel = AUROC(bil+node+pos) - AUROC(node+pos)                (PR2: relation beyond per-call properties)
#   D_lex = AUROC(bil+node+pos+lex) - AUROC(node+pos+lex)        (PR2: relation beyond string overlap)
RANK, EPOCHS, LR, WD = 32, 300, 1e-3, 1e-4
PRIMARY = "bil+node+pos"
TOK = re.compile(r"[\w./:\-]{4,}")
LEN_BINS = ((4, 8), (9, 20), (21, 10 ** 9))


def lex_features(out_i, args_j):
    """[log(1 + longest common substring), token Jaccard, log(1 + shared tokens)], tokens = runs of >= 4 id/path chars"""
    import difflib
    o, a_ = norm(out_i), norm(args_j)
    m = difflib.SequenceMatcher(None, o, a_, autojunk=False).find_longest_match(0, len(o), 0, len(a_)).size
    to, ta = set(TOK.findall(out_i)), set(TOK.findall(args_j))
    sh = len(to & ta)
    return [math.log1p(m), sh / max(len(to | ta), 1), math.log1p(sh)]


def witness(out_i, args_j, issue):
    """(length of the longest value of args_j credited by rule B, length of the longest value shown in out_i that rule B
    does not credit because it is also in the issue); a rule-B negative with the second > 0 is an overlap-matched hard negative"""
    pos = neg = 0
    for v in str_values(args_j):
        if bounded(v, out_i):
            if bounded(v, issue): neg = max(neg, len(v))
            else: pos = max(pos, len(v))
    return pos, neg


_LEX = {}


def pair_data(npz, label="B", depth=None, alt=False):
    """All ordered call pairs (i < j) of one extraction file -> namespace with call vectors H (pooled over depths, or one
    depth index; alt: the last-argument-token position), pair indices I, J into H, labels y, position features P, task
    groups g, and per pair: trajectory ti, call indices i, j, whether j has another parent, tool types, lexical features L
    (None if the file has no call texts), witness lengths wpos / wneg."""
    import numpy as np
    from types import SimpleNamespace
    z = np.load(npz, allow_pickle=True); M = json.loads(str(z["meta"])); X = z["XA" if alt else "X"]
    H, rows, off = [], [], 0
    texts = all("outputs" in t for t in M["trajs"])
    for ti_, (x, t) in enumerate(zip(X, M["trajs"])):
        x = x.astype("float32"); H.append(x.mean(1) if depth is None else x[:, depth])
        n = t["n_calls"]; lab = {tuple(e) for e in t[label]}; direct = {tuple(e) for e in t["B"]}
        for j in range(n):
            for i in range(j):
                if label == "TR" and (i, j) in direct: continue      # transitive-only excludes direct edges
                lx, wp, wn = [0.0] * 3, 0, 0
                if texts:
                    key = (npz, ti_, i, j)
                    if key not in _LEX: _LEX[key] = (lex_features(t["outputs"][i], t["args"][j]), *witness(t["outputs"][i], t["args"][j], t["issue"]))
                    lx, wp, wn = _LEX[key]
                rows.append((off + i, off + j, int((i, j) in lab), [i, j, j - i, n, j / n], t["instance_id"], ti_, i, j,
                             any((k, j) in lab for k in range(j) if k != i), t["tools"][i], t["tools"][j], lx, wp, wn))
        off += n
    c = list(zip(*rows)) if rows else [[] for _ in range(14)]
    A = lambda k, dt=None: np.array(c[k], dtype=dt)
    return SimpleNamespace(H=np.concatenate(H) if H else np.zeros((0, 1)), I=A(0, int), J=A(1, int), y=A(2, int), P=A(3, float),
                           g=A(4), ti=A(5, int), i=A(6, int), j=A(7, int), other=A(8, bool), tool_i=A(9), tool_j=A(10),
                           L=A(11, float) if texts else None, wpos=A(12, int), wneg=A(13, int), M=M)


def feats(D, parts):
    """the w-term's features for a probe: position and/or lexical columns"""
    import numpy as np
    cols = ([D.P] if "pos" in parts else []) + ([D.L] if "lex" in parts else [])
    return np.hstack(cols) if cols else np.zeros((len(D.y), 0))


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
    if "w" in parts: prm["w"] = torch.zeros(btr.shape[1], device=dev, requires_grad=True)
    def score(h, i, j, b, off):
        z = prm["b"].expand(len(i)) + off
        # project each call once, then index by pair: the same scores as h[i] @ U, ~10x less work (calls << pairs)
        if "bil" in parts: z = z + ((h @ prm["U"])[i] * (h @ prm["V"])[j]).sum(1)
        if "node" in parts: z = z + (h @ prm["a"])[i] + (h @ prm["c"])[j]
        if "w" in parts: z = z + b @ prm["w"]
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


def fit_model(H, Itr, Jtr, ytr, Ftr, parts, gtr, pca_dim=None):
    """Fit one probe on training pairs (rows of H indexed by Itr, Jtr; Ftr = feats). Stage 1: node/feature terms to
    convergence (offset 0). Stage 2 (when 'bil' in parts): the bilinear term on top of the frozen stage-1 score, epochs
    chosen by validation loss on 20% of the training tasks (gtr), so test data are never used. Call vectors are
    standardised (and, with pca_dim, projected to that many PCA components) using training rows only.
    -> score(H2, I2, J2, F2): scores for any pairs of any call-vector matrix (e.g. perturbed replays)."""
    import numpy as np, torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rows = np.unique(np.concatenate([Itr, Jtr])); mu, sd = H[rows].mean(0), H[rows].std(0) + 1e-6
    proj = None
    if pca_dim and H.shape[1] > pca_dim:
        Z = (H[rows] - mu) / sd; proj = np.linalg.svd(Z - Z.mean(0), full_matrices=False)[2][:pca_dim].T
    fm, fs = (Ftr.mean(0), Ftr.std(0) + 1e-6) if Ftr.shape[1] else (0.0, 1.0)
    T = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32, device=dev)
    L_ = lambda x: torch.tensor(np.asarray(x), device=dev)
    def prep(H2, F2):
        z = (H2 - mu) / sd
        return T(z @ proj if proj is not None else z), T((F2 - fm) / fs)
    h, b = prep(H, Ftr); itr, jtr, y = L_(Itr), L_(Jtr), T(ytr)
    base = (["node"] if "node" in parts else []) + (["w"] if Ftr.shape[1] else [])
    z0 = torch.zeros(len(itr), device=dev); f0 = None
    if base:
        f0 = _train(h, itr, jtr, b, y, base, z0, dev, EPOCHS); z0 = f0(h, itr, jtr, b, z0)
    f1 = None
    if "bil" in parts:
        u = np.unique(gtr); rng = np.random.default_rng(0); vg = set(rng.choice(u, max(1, len(u) // 5), replace=False))
        vm = np.array([g_ in vg for g_ in gtr]); tm = ~vm
        if vm.sum() == 0 or len(set(ytr[vm])) < 2 or len(set(ytr[tm])) < 2: tm[:] = True; val = None
        else:
            v = L_(np.where(vm)[0]); val = (h, itr[v], jtr[v], b[v], y[v], z0[v])
        t_ = L_(np.where(tm)[0])
        f1 = _train(h, itr[t_], jtr[t_], b[t_], y[t_], ["bil"], z0[t_], dev, EPOCHS, val)
    def score(H2, I2, J2, F2):
        h2, b2 = prep(H2, F2); i2, j2 = L_(I2), L_(J2); z = torch.zeros(len(i2), device=dev)
        if f0 is not None: z = f0(h2, i2, j2, b2, z)
        if f1 is not None: z = f1(h2, i2, j2, b2, z)
        return z.cpu().numpy()
    return score


def folds(D, k=10, seed=0):
    """grouped k-fold over pairs: tasks shuffled with numpy seed `seed` and dealt to folds in turn (every pair of a task in
    one fold) -> [(train idx, test idx)]. Seed 0 is the primary split; seeds 0..REPS-1 are the repetitions."""
    import numpy as np
    u = np.unique(D.g); np.random.default_rng(seed).shuffle(u); k = min(k, len(u))
    f = {t: n % k for n, t in enumerate(u)}; fid = np.array([f[t] for t in D.g])
    return [(np.where(fid != q)[0], np.where(fid == q)[0]) for q in range(k)]


def cv(D, parts, y=None, return_models=False, seed=0, pca_dim=None):
    """out-of-fold scores of one probe; return_models adds [(test task set, scorer)] for scoring perturbed replays"""
    import numpy as np
    y = D.y if y is None else y; F = feats(D, parts); out = np.zeros(len(y)); models = []
    for tr, te in folds(D, seed=seed):
        if len(set(y[tr])) < 2: continue
        f = fit_model(D.H, D.I[tr], D.J[tr], y[tr], F[tr], parts, D.g[tr], pca_dim)
        out[te] = f(D.H, D.I[te], D.J[te], F[te]); models.append((set(D.g[te]), f))
    return (out, models) if return_models else out


def auc(s, y):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s)) if len(set(y)) == 2 else float("nan")


def auprc(s, y):
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(y, s)) if len(set(y)) == 2 else float("nan")


def pooled_within(s, y, strata, allowed):
    """pooled within-stratum AUC: sum over the allowed strata of (wins + ties/2) / sum of |pos| x |neg|"""
    import numpy as np
    from scipy.stats import rankdata
    num = den = 0.0
    for k in allowed:
        m = strata == k; yp = y[m]; n1 = int(yp.sum()); n0 = len(yp) - n1
        if n1 == 0 or n0 == 0: continue
        r = rankdata(s[m]); num += r[yp == 1].sum() - n1 * (n1 + 1) / 2; den += n1 * n0
    return num / den if den else float("nan")


def matching_auc(s, D, sel=None, cid=None, same_tool=False):
    """Within-source matching test: for each source call i, its rule-B dependents vs later calls that are dependents of
    some OTHER call (same 'is a child' property, so per-call features cannot separate them); same_tool restricts each
    comparison to candidates of the true dependent's tool type. Pooled within-group AUC, ties 1/2. In a bootstrap draw
    (cid = draw index per pair) each drawn copy of a task forms its own groups."""
    import numpy as np
    sel = np.arange(len(D.y)) if sel is None else sel; cid = np.zeros(len(sel), int) if cid is None else cid
    G = collections.defaultdict(lambda: ([], []))
    for k, c in zip(sel, cid):
        if D.y[k]: G[(c, D.ti[k], D.i[k])][0].append((s[k], D.tool_j[k]))
        elif D.other[k]: G[(c, D.ti[k], D.i[k])][1].append((s[k], D.tool_j[k]))
    num = den = 0.0
    for pos_, neg_ in G.values():
        for a_, ta in pos_:
            for b_, tb in neg_:
                if same_tool and ta != tb: continue
                num += (a_ > b_) + 0.5 * (a_ == b_); den += 1
    return num / den if den else float("nan")


def cluster_boot(fn, groups, reps=2000, seed=0, with_p=False):
    """Task-cluster percentile bootstrap: 95% CI of fn(selection, draw ids); with_p adds a two-sided bootstrap p for
    'fn = 0' (2 x the smaller tail share of resamples at or beyond 0, floored at 1/reps), used for Holm."""
    import numpy as np
    rng = np.random.default_rng(seed); u = np.unique(groups); idx = {k: np.where(groups == k)[0] for k in u}
    vals = []
    for _ in range(reps):
        draw = rng.choice(u, len(u))
        sel = np.concatenate([idx[k] for k in draw]); cid = np.concatenate([np.full(len(idx[k]), n) for n, k in enumerate(draw)])
        v = fn(sel, cid)
        if not math.isnan(v): vals.append(v)
    if not vals: return ([float("nan")] * 2, float("nan")) if with_p else [float("nan")] * 2   # e.g. no positives (tiny smoke data)
    vals = np.sort(vals); ci = [float(vals[int(.025 * len(vals))]), float(vals[int(.975 * len(vals))])]
    if not with_p: return ci
    p = min(1.0, 2 * min((vals <= 0).mean(), (vals >= 0).mean()))
    return ci, float(max(p, 1 / len(vals)))


def within_traj_perm(D, rng):
    """labels permuted within each (trajectory, tool_i, tool_j) cell: keeps every trajectory's edge count and the tool-type
    composition of its edges"""
    import numpy as np
    y = D.y.copy()
    cells = collections.defaultdict(list)
    for k in range(len(y)): cells[(D.ti[k], D.tool_i[k], D.tool_j[k])].append(k)
    for ks in cells.values():
        ks = np.array(ks); y[ks] = y[rng.permutation(ks)]
    return y


def corrected_t(vals, k=10):
    """corrected resampled t-test over the r x k fold-level values of repeated k-fold CV (Nadeau & Bengio 2003): the
    variance is inflated by n_test / n_train = 1 / (k - 1) for the overlap between training sets, so the CI and p cover
    training (refit) variability as well as test-task variability -> (mean, 95% CI, two-sided p)"""
    import numpy as np
    from scipy import stats
    v = np.array([x for x in vals if not math.isnan(x)]); n = len(v)
    if n < 2: return float("nan"), [float("nan")] * 2, float("nan")
    se = math.sqrt((1 / n + 1 / (k - 1)) * v.var(ddof=1)); m = float(v.mean())
    if se <= 1e-12 * max(1.0, abs(m)): return m, [m, m], 0.0 if abs(m) > 1e-12 else 1.0   # equal values up to rounding
    t = m / se; q = stats.t.ppf(.975, n - 1)
    return m, [m - q * se, m + q * se], float(2 * stats.t.sf(abs(t), n - 1))


def estimate(fn, D, a, S, minus=0.0):
    """Probe estimand fn(scores by probe, selection, bootstrap draw ids) - minus. Primary inference: mean over the
    REPS x 10 folds of repeated grouped CV with the corrected resampled t-test. Secondary: the task-cluster percentile
    bootstrap of the primary split's pooled out-of-fold scores (conditional on the fitted probes)."""
    import numpy as np
    vals = [fn(S[r], te, None) - minus for r in range(len(S)) for _, te in folds(D, seed=r)]
    m, ci, p = corrected_t(vals)
    bci = cluster_boot(lambda sel, cid: fn(S[0], sel, cid) - minus, D.g, a.boot)
    return {"est": m + minus, "ci": [c + minus for c in ci], "p": p, "n_folds": len(vals),
            "pooled_oof": fn(S[0], np.arange(len(D.y)), None), "boot_ci": [c + minus for c in bci]}


def analyze_label(path, label, a, depth=None, alt=False, full=True, pca_dim=None):
    import numpy as np
    D = pair_data(path, label, depth, alt)
    if len(set(D.y)) < 2: return {"error": "one class only", "n_pairs": int(len(D.y))}
    has_lex = D.L is not None
    probes = ["pos", "node+pos", "bil+pos", PRIMARY] + (["node", "bil", "pos+lex", "node+pos+lex", "bil+node+pos+lex"] if full and has_lex else ["node", "bil"] if full else [])
    sc = {p_: cv(D, p_, pca_dim=pca_dim) for p_ in probes}
    rep = ["pos", "bil+pos", "node+pos", PRIMARY] + (["node+pos+lex", "bil+node+pos+lex"] if full and has_lex else [])
    S = [{p_: sc[p_] for p_ in rep}] + [{p_: cv(D, p_, seed=r, pca_dim=pca_dim) for p_ in rep} for r in range(1, a.reps)]
    dif = lambda p1, p2: (lambda S_, sel, cid=None: auc(S_[p1][sel], D.y[sel]) - auc(S_[p2][sel], D.y[sel]))
    res = {"n_traj": len(D.M["trajs"]), "n_pairs": int(len(D.y)), "pos": int(D.y.sum()), "positive_rate": float(D.y.mean()),
           "auroc": {p_: auc(s_, D.y) for p_, s_ in sc.items()}, "auprc": {p_: auprc(s_, D.y) for p_, s_ in sc.items()},
           "D_pos": estimate(dif("bil+pos", "pos"), D, a, S), "D_rel": estimate(dif(PRIMARY, "node+pos"), D, a, S)}
    if not full: return res
    if has_lex: res["D_lex"] = estimate(dif("bil+node+pos+lex", "node+pos+lex"), D, a, S)
    if label == "TR": res["underpowered"] = bool(D.y.sum() < 50)
    if label != "B": return res
    s = sc[PRIMARY]; res["_oof"] = (D, s)
    res["score_icc_within_trajectory"] = score_icc(s, D)
    res["matching_auc"] = estimate(lambda S_, sel, cid: matching_auc(S_[PRIMARY], D, sel, cid), D, a, S, 0.5)
    res["matching_auc_same_tool"] = estimate(lambda S_, sel, cid: matching_auc(S_[PRIMARY], D, sel, cid, True), D, a, S, 0.5)
    res["matching_auc_node_pos"] = matching_auc(sc["node+pos"], D)
    # PR2 matching criterion: the GAIN over the per-call + position probe. Position features differ between candidate
    # calls, so the matching AUC alone can exceed 0.5 with no relational information (development pilot, 2026-10-28)
    res["matching_auc_gain"] = estimate(lambda S_, sel, cid: matching_auc(S_[PRIMARY], D, sel, cid) - matching_auc(S_["node+pos"], D, sel, cid), D, a, S)
    if has_lex:   # overlap-matched: rule-B positives vs hard negatives (a value of args_j shown in output_i, but also in the issue)
        hard = (D.y == 1) | ((D.y == 0) & (D.wneg > 0))
        res["overlap_matched_auroc"] = estimate(lambda S_, sel, cid: auc(S_[PRIMARY][sel][hard[sel]], D.y[sel][hard[sel]]), D, a, S, 0.5)
        res["overlap_matched_n"] = {"pos": int(D.y.sum()), "hard_neg": int(((D.y == 0) & (D.wneg > 0)).sum())}
        vlen = np.where(D.y == 1, D.wpos, D.wneg)
        for lo, hi in LEN_BINS:
            m = hard & (vlen >= lo) & (vlen <= hi)
            res[f"overlap_matched_auroc_len{lo}-{hi if hi < 10 ** 9 else 'inf'}"] = {
                "est": auc(s[m], D.y[m]), "n_pos": int((D.y[m] == 1).sum()), "n_neg": int((D.y[m] == 0).sum()),
                "ci": cluster_boot(lambda sel, cid: auc(s[sel][m[sel]], D.y[sel][m[sel]]), D.g, a.boot) if len(set(D.y[m])) == 2 else None}
    tp_ = np.array([f"{x}>{y_}" for x, y_ in zip(D.tool_i, D.tool_j)]); dist = np.minimum(D.j - D.i, 4)
    for nm, st in (("tool_pair", tp_), ("distance", dist)):
        ok = [k for k in set(st) if D.y[st == k].sum() >= 20 and (st == k).sum() > D.y[st == k].sum()]   # strata with >= 20 positives
        res[f"stratified_auroc_{nm}"] = estimate(lambda S_, sel, cid, st=st, ok=ok: pooled_within(S_[PRIMARY][sel], D.y[sel], st[sel], ok), D, a, S, 0.5)
        res[f"stratified_auroc_{nm}"]["strata"] = sorted(map(str, ok))
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    tl = sorted({t for t in np.concatenate([D.tool_i, D.tool_j])}); oh = lambda col: np.eye(len(tl))[[tl.index(x) for x in col]]
    Z = np.hstack([D.P, oh(D.tool_i), oh(D.tool_j)]); F = np.hstack([D.H[D.I], D.H[D.J]])
    sscaf, slin = np.zeros(len(D.y)), np.zeros(len(D.y))
    for tr, te in folds(D):
        z_ = StandardScaler().fit(Z[tr])              # scaffold baseline: standardised, lightly regularised (C = 1)
        sscaf[te] = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000).fit(z_.transform(Z[tr]), D.y[tr]).decision_function(z_.transform(Z[te]))
        f_ = StandardScaler().fit(F[tr])              # Sun & Kazakov's V1 linear probe on [h_i; h_j], as published
        slin[te] = LogisticRegression(C=0.01, class_weight="balanced", max_iter=2000).fit(f_.transform(F[tr]), D.y[tr]).decision_function(f_.transform(F[te]))
    res["auroc"]["scaffold(tools+pos)"] = auc(sscaf, D.y); res["auroc"]["sk_v1_linear_concat"] = auc(slin, D.y)
    res["auprc"]["scaffold(tools+pos)"] = auprc(sscaf, D.y); res["auprc"]["sk_v1_linear_concat"] = auprc(slin, D.y)
    rng = np.random.default_rng(1); hl, wt = [], []
    for _ in range(a.perms):
        yp = rng.permutation(D.y); hl.append(auc(cv(D, "bil", y=yp), yp))              # Hewitt-Liang (global permutation)
        yw = within_traj_perm(D, rng); wt.append(auc(cv(D, PRIMARY, y=yw), yw))        # within-trajectory permutation
    for nm, perm, obs in (("hewitt_liang_bil", hl, res["auroc"]["bil"]), ("within_traj_perm_primary", wt, res["auroc"][PRIMARY])):
        perm = np.array(perm)
        res[nm] = {"perms": a.perms, "mean": float(perm.mean()), "max": float(perm.max()), "selectivity": obs - float(perm.mean()),
                   "p": float((1 + (perm >= obs).sum()) / (1 + len(perm)))}
    global RANK
    for rk in (8, 64):                                 # rank sensitivity
        RANK = rk; res[f"D_rel_rank{rk}"] = auc(cv(D, PRIMARY), D.y) - res["auroc"]["node+pos"]
    RANK = 32
    traj_n = np.array([D.M["trajs"][t]["n_calls"] for t in D.ti]); traj_rate = {}
    for t in set(D.ti): traj_rate[t] = D.y[D.ti == t].mean()
    rate = np.array([traj_rate[t] for t in D.ti])
    strata = {"length": np.where(traj_n <= 4, "2-4", np.where(traj_n <= 9, "5-9", ">=10")),
              "arm": np.array([D.M["trajs"][t]["arm"] for t in D.ti]),
              "positive_rate": np.where(rate < .1, "<.10", np.where(rate < .25, ".10-.25", ">=.25"))}
    res["pr3_strata"] = {nm: {k: {"n_pairs": int((st == k).sum()), "n_pos": int(D.y[st == k].sum()),
                                  "D_rel": (auc(s[st == k], D.y[st == k]) - auc(sc["node+pos"][st == k], D.y[st == k])) if D.y[st == k].sum() >= 20 else None}
                              for k in sorted(set(st))} for nm, st in strata.items()}
    return res


def score_icc(s, D):
    """one-way ICC(1) of the primary probe's out-of-fold scores within trajectories, computed separately for positive
    and negative pairs (so the label itself does not create the correlation) and averaged weighted by pair count. This
    is the rho of the design effect 1 + (m - 1) rho used in the power analysis."""
    import numpy as np
    out, w = 0.0, 0
    for c in (0, 1):
        m = D.y == c; g, x = D.ti[m], s[m]
        groups = [x[g == t] for t in np.unique(g)]; groups = [q for q in groups if len(q) >= 2]
        if len(groups) < 2: continue
        n_ = np.array([len(q) for q in groups]); N, k = n_.sum(), len(groups); gm = x.mean()
        msb = sum(len(q) * (q.mean() - gm) ** 2 for q in groups) / (k - 1)
        msw = sum(((q - q.mean()) ** 2).sum() for q in groups) / (N - k)
        n0 = (N - (n_ ** 2).sum() / N) / (k - 1)
        icc = (msb - msw) / (msb + (n0 - 1) * msw) if msb + (n0 - 1) * msw > 0 else float("nan")
        out += icc * N; w += N
    return float(out / w) if w else float("nan")


# ------------------------------------------------------------------ tool-output representation (DESIGN 7)
# Unit: one tool response. Representation: the residual at the token closing the response (primary; pooled over the 7
# depths) or the mean over its content tokens. Labels from the harness log: "gold" = the response showed a gold
# definition (primary); "used" = a later call reuses a value from it (rule B). Surface cues (the w-term, "pos" slot):
# tool family, output length (characters, lines), entities shown, lexical overlap with the issue, position.
#   R = AUROC(state + surface) - AUROC(surface): what the state carries beyond surface cues.
ID_RE = re.compile(r"[A-Za-z_][\w./]*\.py(?::[\w.]+)?|[A-Za-z_]\w{3,}")


def surface_features(t, q):
    out, issue = t["outputs"][q] or "", t["issue"] or ""
    fam = TOOL_FAMILY.get(t["tools"][q], "G"); n = t["n_calls"]
    oi, ii = set(ID_RE.findall(out)), set(ID_RE.findall(issue))
    shown = (t.get("nodes_shown") or [0] * n)[q]
    return [fam == "G", fam == "E", fam == "T", math.log1p(len(out)), math.log1p(out.count("\n") + 1), math.log1p(shown),
            len(oi & ii) / max(len(oi | ii), 1), math.log1p(len(oi & ii)), q, q / n, n]


def episode_correct(t, graphs):
    """canonical function Acc@10 of the trajectory's episode (DESIGN.md 6.2), None if it has no function-level gold"""
    from analysis_behaviour import episode
    return episode({"instance_id": t["instance_id"], "submitted": t.get("submitted"), "gold": t.get("gold") or []}, graphs)["canonical"]


def response_data(npz, label="gold", depth=None, span=False, family=None, graphs=None):
    """one row per captured tool response with a label -> namespace usable by cv / estimate / within_traj_perm.
    gold: the response showed a gold definition; used: a later call reuses a value from it (rule B);
    uptake: responses that showed a gold definition only, labelled by whether the episode ended correct"""
    import numpy as np
    from types import SimpleNamespace
    from analysis_behaviour import Graphs
    z = np.load(npz, allow_pickle=True); M = json.loads(str(z["meta"])); XR = z["XRS" if span else "XR"]
    G = Graphs(graphs) if label == "uptake" else None
    H, rows = [], []
    for ti_, (x, t) in enumerate(zip(XR, M["trajs"])):
        if label in ("gold", "uptake") and t.get("gold_shown") is None: continue
        ok = episode_correct(t, G) if label == "uptake" else None
        if label == "uptake" and ok is None: continue
        srcs = {e[0] for e in t["B"]}
        for q in range(t["n_calls"]):
            if not t["response_captured"][q]: continue
            if label == "uptake" and not t["gold_shown"][q]: continue
            fam = TOOL_FAMILY.get(t["tools"][q], "G")
            if family and fam != family: continue
            y = {"gold": lambda: t["gold_shown"][q], "uptake": lambda: ok, "used": lambda: q in srcs}[label]()
            v = x[q].astype("float32"); H.append(v.mean(0) if depth is None else v[depth])
            rows.append((int(y), surface_features(t, q), t["instance_id"], ti_, q, fam))
    n = len(rows); c = list(zip(*rows)) if rows else [[] for _ in range(6)]
    return SimpleNamespace(H=np.array(H) if H else np.zeros((0, 1)), I=np.arange(n), J=np.arange(n), y=np.array(c[0], int),
                           P=np.array(c[1], float), g=np.array(c[2]), ti=np.array(c[3], int), i=np.array(c[4], int), j=np.array(c[4], int),
                           tool_i=np.array(c[5]), tool_j=np.array(c[5]), L=None, M=M)


def analyze_responses_label(path, label, a, depth=None, span=False, family=None, full=True):
    import numpy as np
    D = response_data(path, label, depth, span, family, getattr(a, "graphs", None))
    if len(D.y) < 20 or len(set(D.y)) < 2 or len(set(D.g)) < 4:
        return {"error": "too few responses or one class", "n": int(len(D.y)), "pos": int(D.y.sum())}
    probes = ["pos", "node+pos"] + (["node"] if full else [])
    sc = {p_: cv(D, p_) for p_ in probes}
    S = [{p_: sc[p_] for p_ in ("pos", "node+pos")}] + [{p_: cv(D, p_, seed=r) for p_ in ("pos", "node+pos")} for r in range(1, a.reps)]
    res = {"n_responses": int(len(D.y)), "pos": int(D.y.sum()), "positive_rate": float(D.y.mean()), "n_tasks": int(len(set(D.g))),
           "auroc": {p_: auc(s_, D.y) for p_, s_ in sc.items()}, "auprc": {p_: auprc(s_, D.y) for p_, s_ in sc.items()},
           "R": estimate(lambda S_, sel, cid=None: auc(S_["node+pos"][sel], D.y[sel]) - auc(S_["pos"][sel], D.y[sel]), D, a, S)}
    if not full: return res
    res["score_icc_within_trajectory"] = score_icc(sc["node+pos"], D)
    rng = np.random.default_rng(1); hl, wt = [], []
    for _ in range(a.perms):
        yp = rng.permutation(D.y); hl.append(auc(cv(D, "node", y=yp), yp))                   # Hewitt-Liang on the state alone
        yw = within_traj_perm(D, rng); wt.append(auc(cv(D, "node+pos", y=yw), yw))            # within trajectory and tool family
    for nm, perm, obs in (("hewitt_liang_state", hl, res["auroc"]["node"]), ("within_traj_perm_primary", wt, res["auroc"]["node+pos"])):
        perm = np.array(perm)
        res[nm] = {"perms": a.perms, "mean": float(perm.mean()), "max": float(perm.max()), "selectivity": obs - float(perm.mean()),
                   "p": float((1 + (perm >= obs).sum()) / (1 + len(perm)))}
    return res


def analyze_responses(a):
    """tool-output representation estimands per extraction file (DESIGN 7.7): labels gold (primary) and used; per tool
    family (G, E, T); per depth; content-mean representation; JSON per file"""
    import numpy as np
    rep = {}
    for path in a.inputs:
        name = os.path.basename(path).replace(".npz", "")
        M = json.loads(str(np.load(path, allow_pickle=True)["meta"]))
        if "XR" not in np.load(path, allow_pickle=True).files: rep[name] = {"error": "no tool-response states in this file"}; continue
        r = {"model": M["model"], "random_init": M.get("random_init"), "replay": replay_summary(M)}
        for label in a.labels.split(","):
            r[label] = analyze_responses_label(path, label, a)
            r[label]["by_family"] = {f: analyze_responses_label(path, label, a, family=f, full=False) for f in ("G", "E", "T")}
        if not a.core:
            r["gold_per_depth"] = {str(f): analyze_responses_label(path, "gold", a, depth=k, full=False) for k, f in enumerate(DEPTHS)}
            r["gold_content_mean"] = analyze_responses_label(path, "gold", a, span=True, full=False)
        rep[name] = r
        print(name, json.dumps({k: r[k].get("R") for k in a.labels.split(",")}, default=str)[:600], flush=True)
    json.dump(rep, open(a.out, "w"), indent=1, default=float)


def replay_summary(M):
    import numpy as np
    T_ = M["trajs"]; ex = [t for t in T_ if t.get("replay") == "exact"]
    lp = [t["logprob_absdiff_mean"] for t in ex if t.get("logprob_absdiff_mean") is not None]
    return {"check": M["check"], "n_traj": len(T_), "exact_share": len(ex) / max(len(T_), 1),
            "token_agreement_mean": float(np.mean([t["token_agreement"] for t in T_])) if T_ else None,
            "token_agreement_exact_mean": float(np.mean([t["token_agreement"] for t in ex])) if ex else None,
            "logprob_absdiff_mean": float(np.mean(lp)) if lp else None,
            # pre-specified: mean |log p_HF - log p_vLLM| <= 0.05 nats. Token agreement is descriptive: the replayed
            # trajectories are sampled at T = 0.7, so the replayed token is often not the argmax.
            "agreement_criterion_met": (bool(np.mean(lp) <= 0.05) if lp else None)}


def analyze(a):
    import numpy as np
    rep, saved = {}, collections.defaultdict(list)
    for path in a.inputs:
        name = os.path.basename(path).replace(".npz", "")
        M = json.loads(str(np.load(path, allow_pickle=True)["meta"]))
        r = {"model": M["model"], "random_init": M.get("random_init"), "foreign": M.get("foreign"), "replay": replay_summary(M)}
        for label in (("B",) if a.core else ("B", "TR", "A")):   # --core (development pilot): rule-B estimands only
            r[label] = analyze_label(path, label, a)
        if "_oof" in r["B"]:   # primary out-of-fold scores (for the label audit and the report)
            D, s_ = r["B"].pop("_oof")
            for k in range(len(D.y)):
                # field "source_file", not "file": "file" is numpy.savez_compressed's own first argument
                for f, v in (("model", M["model"]), ("source_file", name), ("instance_id", D.M["trajs"][D.ti[k]]["instance_id"]),
                             ("arm", D.M["trajs"][D.ti[k]]["arm"]), ("i", D.i[k]), ("j", D.j[k]), ("y", D.y[k]), ("score", s_[k])):
                    saved[f].append(v)
        if a.core: rep[name] = r; continue
        r["per_depth"] = {str(f): analyze_label(path, "B", a, depth=k, full=False) for k, f in enumerate(DEPTHS)}
        if "XA" in np.load(path, allow_pickle=True).files: r["alt_position"] = analyze_label(path, "B", a, alt=True, full=False)
        d = pair_data(path, "B").H.shape[1]
        if d > 512:
            r["pca512"] = analyze_label(path, "B", a, full=False, pca_dim=512)
        rep[name] = r
        B = r["B"]
        print(name, json.dumps({k: B.get(k) for k in ("auroc", "D_pos", "D_rel", "D_lex", "matching_auc")}, default=str)[:900], flush=True)
    json.dump(rep, open(a.out, "w"), indent=1, default=float)
    np.savez_compressed(a.out + ".scores.npz", **{k: np.array(v) for k, v in saved.items()})


def xhw(a):
    """DESIGN 12.1: the same trajectories extracted on two GPUs (a = RTX 5090, b = A100). Probes are fitted on a's
    features (primary split); every held-out pair is scored from both feature sets by the SAME fitted probe, so the
    comparison is paired. EQ1: delta AUROC of the primary probe; EQ2: delta D_rel and delta matching AUC; TOST: the 90%
    task-cluster bootstrap CI of each delta inside +-DELTA. EQ3 (descriptive): per-call cosine and relative L2 of the pooled vectors."""
    import numpy as np
    Da, Db = pair_data(a.a, "B"), pair_data(a.b, "B")
    ka = [traj_key(t) for t in Da.M["trajs"]]; kb = [traj_key(t) for t in Db.M["trajs"]]
    assert ka == kb, "the two extractions must hold the same trajectories in the same order"
    assert np.array_equal(Da.I, Db.I) and np.array_equal(Da.y, Db.y)
    sa, sb = {}, {}
    for p_ in (PRIMARY, "node+pos"):
        oof, models = cv(Da, p_, return_models=True); sa[p_] = oof; sb[p_] = np.zeros(len(Da.y)); F = feats(Da, p_)
        for (tr, te), (_, f) in zip(folds(Da), models): sb[p_][te] = f(Db.H, Db.I[te], Db.J[te], F[te])
    stats = {"EQ1_delta_auroc": lambda sel, cid=None: auc(sb[PRIMARY][sel], Da.y[sel]) - auc(sa[PRIMARY][sel], Da.y[sel]),
             "EQ2_delta_D_rel": lambda sel, cid=None: (auc(sb[PRIMARY][sel], Da.y[sel]) - auc(sb["node+pos"][sel], Da.y[sel]))
                                                      - (auc(sa[PRIMARY][sel], Da.y[sel]) - auc(sa["node+pos"][sel], Da.y[sel])),
             "EQ2_delta_matching_auc": lambda sel, cid=None: matching_auc(sb[PRIMARY], Da, sel, cid) - matching_auc(sa[PRIMARY], Da, sel, cid)}
    out = {"model": Da.M["model"], "n_traj": len(ka), "n_pairs": int(len(Da.y)), "delta": a.delta}
    for nm, fn in stats.items():
        rng = np.random.default_rng(0); u = np.unique(Da.g); idx = {k: np.where(Da.g == k)[0] for k in u}; vals = []
        for _ in range(a.boot):
            draw = rng.choice(u, len(u)); sel = np.concatenate([idx[k] for k in draw])
            cid = np.concatenate([np.full(len(idx[k]), n) for n, k in enumerate(draw)]); vals.append(fn(sel, cid))
        vals = np.sort(vals); ci90 = [float(vals[int(.05 * len(vals))]), float(vals[int(.95 * len(vals))])]
        out[nm] = {"est": float(fn(np.arange(len(Da.y)))), "ci90": ci90, "equivalent": -a.delta < ci90[0] and ci90[1] < a.delta}
    cos = (Da.H * Db.H).sum(1) / (np.linalg.norm(Da.H, axis=1) * np.linalg.norm(Db.H, axis=1) + 1e-12)
    rl2 = np.linalg.norm(Da.H - Db.H, axis=1) / (np.linalg.norm(Da.H, axis=1) + 1e-12)
    out["EQ3"] = {"cosine": {"mean": float(cos.mean()), "p1": float(np.percentile(cos, 1)), "min": float(cos.min())},
                  "relative_l2": {"mean": float(rl2.mean()), "p99": float(np.percentile(rl2, 99)), "max": float(rl2.max())}}
    json.dump(out, open(a.out, "w"), indent=1); print(json.dumps(out, indent=1))


def fitcheck(a):
    """Peak GPU memory of the extract workload: history fed in chunks of <= --chunk tokens into a KV cache up to --max-tok,
    plus one 2k-token branch with logits over the whole branch (as in extract), device_map=auto (splits over all visible GPUs). Prints PASS/FAIL."""
    import time, torch
    from transformers import DynamicCache
    t0 = time.time(); torch.cuda.reset_peak_memory_stats()
    model = load_lm(a.model, "cuda")
    cache, fed, V = DynamicCache(), 0, decoder(model)[0].num_embeddings
    with torch.no_grad():
        while fed < a.max_tok - 2000:
            n = min(a.chunk, a.max_tok - 2000 - fed)
            model(torch.randint(0, V, (1, n), device=model.device), past_key_values=cache, use_cache=True, logits_to_keep=1); fed += n
        model(torch.randint(0, V, (1, 2000), device=model.device), past_key_values=cache, use_cache=True, logits_to_keep=2000)
        crop_to(cache, fed)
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
    e = sp.add_parser("extract"); e.add_argument("--traces", required=True); e.add_argument("--results")
    e.add_argument("--model", required=True); e.add_argument("--ids", help="file of 'instance_id arm' lines: replay exactly these")
    e.add_argument("--foreign", action="store_true", help="trajectories of another model: canonical replay, no size check")
    e.add_argument("--think", action="store_true", help="trajectories generated with thinking on")
    e.add_argument("--no-cache", action="store_true", help="test: a fresh forward pass per turn (no shared history cache)")
    e.add_argument("--out"); e.add_argument("--n", type=int, default=1000); e.add_argument("--max-tok", type=int, default=24000)
    e.add_argument("--device", default="cuda"); e.add_argument("--random-init", action="store_true")
    z = sp.add_parser("analyze"); z.add_argument("--inputs", nargs="+"); z.add_argument("--out")
    z.add_argument("--perms", type=int, default=200); z.add_argument("--boot", type=int, default=2000)
    z.add_argument("--reps", type=int, default=10, help="repetitions of grouped 10-fold CV (corrected resampled t-test)")
    z.add_argument("--core", action="store_true", help="development pilot: rule-B estimands only (no TR / A labels, per-depth, alternative position, PCA)")
    sp.add_parser("selftest")
    ar = sp.add_parser("analyze-responses"); ar.add_argument("--inputs", nargs="+"); ar.add_argument("--out")
    ar.add_argument("--perms", type=int, default=200); ar.add_argument("--boot", type=int, default=2000); ar.add_argument("--reps", type=int, default=10)
    ar.add_argument("--core", action="store_true", help="labels and families only (no per-depth / content-mean variants)")
    ar.add_argument("--labels", default="gold,used,uptake", help="comma list of gold, used, uptake")
    ar.add_argument("--graphs", help="code-graph directory, for the canonical score behind the uptake label")
    x = sp.add_parser("xhw"); x.add_argument("--a", required=True); x.add_argument("--b", required=True); x.add_argument("--out", required=True)
    x.add_argument("--delta", type=float, default=0.01); x.add_argument("--boot", type=int, default=2000)
    fc = sp.add_parser("fitcheck"); fc.add_argument("--model"); fc.add_argument("--max-tok", type=int, default=24000)
    fc.add_argument("--chunk", type=int, default=8000)
    a = ap.parse_args()
    {"extract": extract, "analyze": analyze, "analyze-responses": analyze_responses, "fitcheck": fitcheck, "xhw": xhw, "selftest": lambda _: selftest()}[a.cmd](a)

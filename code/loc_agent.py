"""Paper 2 step 2: localization-only agent; arms differ only in their tool set.

  G  = grep, read_file, list_dir                      (+ submit)
  E  = G + semantic_search   (Qwen3-Embedding-0.6B over function/class nodes)
  T  = G + find_entity, graph_neighbors   (hop_depth.py's LocAgent-style graph)
  ET = all tools
  T+ = T + graph_closure   (D1: ranked two-hop closure with relation paths)

Graph-tool presentation (roadmap A2): --graph-style raw|compressed, --graph-obs-chars (budget of graph tools only;
the raw line cap is graph_obs_chars // 80, i.e. 50 lines at the default 4000). --scripted-hop2 (roadmap C5): after the
agent's first graph_neighbors call the harness expands, once, the shown neighbour with the most issue-word overlap.

  python loc_agent.py --selftest
  python loc_agent.py --data verified.parquet --depth hop_depth.csv --repos REPOS --out OUT --url http://localhost:8000/v1
"""
import argparse, collections, gzip, hashlib, json, os, pickle, random, re, sys, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hop_depth as hd

MAX_STEPS, OBS_CHARS = 30, 4000
GREP_SECONDS, GREP_LINE_CHARS = 10, 2000   # grep time budget per call and max characters searched per line
SYSTEM = ("You are a code localization agent. Given a GitHub issue and a Python repository, find the functions, methods "
          "or classes that must be edited to resolve the issue. Explore with the tools, then call submit once with a "
          "ranked list of locations, most likely first, each as 'path/to/file.py:QualifiedName' (e.g. "
          "'pkg/mod.py:Class.method'), or 'path/to/file.py' for module-level code. Do not write a patch.")
# Paraphrased system prompts (same instructions, different wording) for the wording check; fixed before the freeze.
SYSTEM_VARIANTS = {
    "main": SYSTEM,
    "p1": ("Your job is to localize code. You receive a GitHub issue and a Python repository. Identify which functions, "
           "methods or classes would have to change to fix the issue. Use the tools to explore, then call submit exactly "
           "once with your locations ranked from most to least likely, written as 'path/to/file.py:QualifiedName' "
           "(for example 'pkg/mod.py:Class.method'), or as 'path/to/file.py' for module-level code. Do not write a fix."),
    "p2": ("Read the GitHub issue below and find where in this Python repository the fix belongs. Investigate with the "
           "available tools. When you are done, call submit one time with a ranked list (best guess first) of the "
           "functions, methods or classes to edit, each as 'path/to/file.py:QualifiedName', e.g. 'pkg/mod.py:Class.method' "
           "('path/to/file.py' for module-level code). Do not produce a patch."),
}
PROMPT_VARIANT = "main"   # --prompt-variant

TOOLS = {
    "grep": ("Regex search over the repository's .py files. Returns up to 40 'path:line: text' matches.",
             {"pattern": "string", "path_prefix": "string"}, ["pattern"]),
    "read_file": ("Read lines of a file with line numbers (max 120 lines).",
                  {"path": "string", "start": "integer", "end": "integer"}, ["path"]),
    "list_dir": ("List the files and subdirectories under a directory ('' = repository root).", {"path": "string"}, []),
    "semantic_search": ("Embedding search: the 10 functions/classes whose code is most similar in meaning to a "
                        "natural-language or code query.", {"query": "string"}, ["query"]),
    "find_entity": ("Find functions/classes by name. Returns entity ids 'path:QualifiedName' with signatures.",
                    {"name": "string"}, ["name"]),
    "graph_neighbors": ("Code-graph neighbours of an entity id or file path: what it contains, calls, imports, "
                        "inherits, and what calls/imports/inherits/contains it. hops = 1 or 2.",
                        {"entity": "string", "hops": "integer"}, ["entity"]),
    "graph_closure": ("Ranked two-hop code-graph neighbourhood of an entity id: everything within two calls/imports/"
                      "inherits/contains steps, shown with its relation path and ranked by overlap with the issue's words.",
                      {"entity": "string", "k": "integer"}, ["entity"]),
    "submit": ("Submit the final ranked list of locations and stop.", {"locations": "array"}, ["locations"]),
}
ARMS = {"N": [],   # no repository access: one turn, submit only (tool_choice=required), scored like every other arm
        "G": ["grep", "read_file", "list_dir"], "E": ["grep", "read_file", "list_dir", "semantic_search"],
        "T": ["grep", "read_file", "list_dir", "find_entity", "graph_neighbors"],
        "ET": ["grep", "read_file", "list_dir", "semantic_search", "find_entity", "graph_neighbors"],
        "T+": ["grep", "read_file", "list_dir", "find_entity", "graph_neighbors", "graph_closure"]}
GRAPH_TOOLS = {"graph_neighbors", "graph_closure"}
GRAPH_STYLE, GRAPH_OBS, SCRIPTED_HOP2 = "raw", OBS_CHARS, False   # --graph-style, --graph-obs-chars, --scripted-hop2
REL = {"out": {"contain": "contains", "invoke": "calls", "import": "imports", "inherit": "inherits"},
       "in": {"contain": "contained by", "invoke": "called by", "import": "imported by", "inherit": "inherited by"}}
STOP = {"self", "def", "the", "and", "for", "with", "return", "none", "true", "false", "this", "that", "not", "from", "init", "py"}


def words(s):
    """lower-cased identifier sub-words (snake_case and CamelCase split), length >= 3"""
    return {w.lower() for w in re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])", s) if len(w) >= 3} - STOP


def tool_schema(name):
    desc, props, req = TOOLS[name]
    p = {k: ({"type": "array", "items": {"type": "string"}} if t == "array" else {"type": t}) for k, t in props.items()}
    return {"type": "function", "function": {"name": name, "description": desc,
                                             "parameters": {"type": "object", "properties": p, "required": req}}}


class Repo:
    """One instance's repository snapshot + graph. Every tool returns a list of (line, node ids on that line);
    call() renders lines up to OBS_CHARS and reveals only the nodes on lines the model actually sees."""

    def __init__(self, files, embedder=None, graph=None):
        self.files = files
        self.lines = {p: s.split("\n") for p, s in files.items()}
        self.nodes, edges, self.by_name, self.spans = graph or hd.build_graph(files)
        self.adj = collections.defaultdict(list)
        for a, b, ty in edges:
            self.adj[a].append((b, ty, "out")); self.adj[b].append((a, ty, "in"))
        self.ents = [n for n, v in self.nodes.items() if v[0] != "file"]
        self.emb = embedder.index([self.node_text(n) for n in self.ents]) if embedder else None
        self.embedder = embedder
        self.issue_words = set()   # set per episode by run_agent; ranks compressed / closure / scripted expansions

    def overlap(self, nid):
        return len(words(nid + " " + self.sig(nid)) & self.issue_words)

    def resolve(self, entity):
        if entity in self.nodes: return entity
        hits = [n for n in self.nodes if n.endswith(entity)]
        return hits[0] if len(hits) == 1 else None

    def two_hop(self, e):
        """v -> relation path from e, 1-hop neighbours first, each node once (first path found)"""
        paths = {}
        for v, ty, d in self.adj[e]:
            if v != e and v not in paths: paths[v] = [(REL[d][ty], v)]
        for x, p in list(paths.items()):
            for v, ty, d in self.adj[x]:
                if v != e and v not in paths: paths[v] = p + [(REL[d][ty], v)]
        return paths

    def node_text(self, nid):
        k, short, path, s, e = self.nodes[nid]
        return f"{nid}\n" + "\n".join(self.lines[path][s - 1:min(e, s + 40)])

    def sig(self, nid):
        k, short, path, s, e = self.nodes[nid]
        return self.lines[path][s - 1].strip()[:120] if k != "file" else ""

    def at(self, path, line):
        return hd.innermost(self.spans, path, line)

    @staticmethod
    def norm(path):
        """'.', './x', '/x' -> repository-relative ('' = root). Before Oct 22 '.' listed nothing ('no .py files under .'),
        which sent Gemma 12B into loops (441/640 episodes called list_dir('.')); Qwen almost never used these forms."""
        p = str(path or "").strip()
        while p.startswith("./"): p = p[2:]
        p = p.lstrip("/")
        return "" if p in (".", "") else p

    def grep(self, pattern, path_prefix=""):
        path_prefix = self.norm(path_prefix)
        try:
            rx = re.compile(pattern)
        except re.error:
            rx = re.compile(re.escape(pattern))
        out, t0 = [], time.time()
        for p in sorted(self.files):
            if path_prefix and not p.startswith(path_prefix): continue
            if time.time() - t0 > GREP_SECONDS: return out + [(f"[grep stopped after {GREP_SECONDS}s]", ())]
            for i, l in enumerate(self.lines[p], 1):
                if rx.search(l[:GREP_LINE_CHARS]):   # bounded line length limits catastrophic backtracking
                    out.append((f"{p}:{i}: {l.strip()[:160]}", {self.at(p, i)}))
                    if len(out) >= 40: return out + [("[truncated at 40 matches]", ())]
        return out or [("no matches", ())]

    def read_file(self, path, start=1, end=None):
        path = self.norm(path)
        if path not in self.lines: return [(f"no such file: {path}", ())]
        start = max(1, int(start or 1)); end = min(int(end or start + 79), start + 119, len(self.lines[path]))
        return [(f"{i:5d} {self.lines[path][i - 1]}", {self.at(path, i)}) for i in range(start, end + 1)]

    def list_dir(self, path=""):
        path = self.norm(path)
        pre = path.strip("/") + "/" if path.strip("/") else ""
        kids = sorted({p[len(pre):].split("/")[0] + ("/" if "/" in p[len(pre):] else "") for p in self.files if p.startswith(pre)})
        return [(k, ()) for k in kids[:100]] or [(f"no .py files under {path!r}", ())]

    def semantic_search(self, query):
        ids = self.embedder.search(self.emb, query, 10)
        hits = [self.ents[i] for i in ids]
        return [(f"{n}  {self.sig(n)}", {n}) for n in hits]

    def find_entity(self, name):
        name = name.split(":")[-1]
        hits = [n for n in self.ents if n.split(":", 1)[1] == name or n.split(":", 1)[1].endswith("." + name)
                or self.nodes[n][1] == name][:20]
        return [(f"{n}  {self.sig(n)}", {n}) for n in hits] or [("no entity with that name", ())]

    def graph_neighbors(self, entity, hops=1):
        e = self.resolve(entity)
        if e is None: return [(f"unknown entity {entity!r}; use find_entity to get an id", ())]
        if GRAPH_STYLE == "compressed": return self.graph_neighbors_compressed(e, int(hops or 1))
        entity, cap = e, GRAPH_OBS // 80
        out, frontier, seen = [], [entity], {entity}
        for h in range(1, min(int(hops or 1), 2) + 1):
            nxt = []
            for u in frontier:
                for v, ty, d in self.adj[u]:
                    if v in seen: continue
                    seen.add(v); nxt.append(v)
                    rel = REL[d][ty]
                    out.append((f"[hop {h}] {u} --{rel}--> {v}  {self.sig(v)}", {v}))
            frontier = nxt
        return out[:cap] + ([(f"[truncated at {cap}]", ())] if len(out) > cap else []) or [("no neighbours", ())]

    def graph_neighbors_compressed(self, e, hops):
        """A2 T-compressed (LocAgent-style): 1-hop neighbours grouped by relation with counts, <= 10 per relation ranked by
        issue-word overlap; hops=2 adds the deduplicated 2-hop set, top 20 by overlap, with relation paths."""
        paths = self.two_hop(e)
        one = [v for v, p in paths.items() if len(p) == 1]
        if not one: return [("no neighbours", ())]
        groups = collections.defaultdict(list)
        for v in one: groups[paths[v][0][0]].append(v)
        out = []
        for rel, vs in sorted(groups.items(), key=lambda kv: -len(kv[1])):
            out.append((f"{rel} ({len(vs)}):", ()))
            out += [(f"  {v}  {self.sig(v)}", {v}) for v in sorted(vs, key=lambda v: -self.overlap(v))[:10]]
            if len(vs) > 10: out.append((f"  ... {len(vs) - 10} more", ()))
        if hops >= 2:
            two = [v for v, p in paths.items() if len(p) == 2]
            top = sorted(two, key=lambda v: -self.overlap(v))[:20]
            out.append((f"2-hop ({len(two)} entities, top {len(top)} by overlap with the issue):", ()))
            for v in top:
                (r1, x), (r2, _) = paths[v]
                out.append((f"  {e} --{r1}--> {x} --{r2}--> {v}  {self.sig(v)}", {x, v}))
        return out

    def graph_closure(self, entity, k=20):
        """D1: all nodes within two hops, ranked by issue-word overlap (1-hop first on ties), k lines with paths"""
        e = self.resolve(entity)
        if e is None: return [(f"unknown entity {entity!r}; use find_entity to get an id", ())]
        paths = self.two_hop(e)
        ranked = sorted(paths, key=lambda v: (-self.overlap(v), len(paths[v])))[:max(1, min(int(k or 20), 40))]
        out = [(f"{e}" + "".join(f" --{r}--> {n}" for r, n in paths[v]) + f"  {self.sig(v)}", {n for _, n in paths[v]})
               for v in ranked]
        return out + [(f"[{len(paths)} entities within two hops; top {len(ranked)} shown]", ())] if out else [("no neighbours", ())]

    def call(self, name, args):
        """-> (text exactly as shown to the model, node ids on the shown lines)."""
        try:
            items = getattr(self, name)(**args)
        except (TypeError, ValueError) as e:
            items = [(f"bad arguments for {name}: {e}", ())]
        shown, rev, n = [], set(), 0
        budget = GRAPH_OBS if name in GRAPH_TOOLS else OBS_CHARS
        for line, nids in items:
            if n + len(line) + 1 > budget:
                shown.append("[output truncated]"); break
            shown.append(line); rev.update(nids); n += len(line) + 1
        return "\n".join(shown), rev


class Embedder:
    """Qwen3-Embedding-0.6B, last-token pooling, cached by text hash (most functions repeat across base commits)."""

    def __init__(self, model="Qwen/Qwen3-Embedding-0.6B", cache=None):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model, padding_side="left")
        self.model = AutoModel.from_pretrained(model, torch_dtype=torch.float16).cuda().eval()
        self.cache, self.cache_path, self.lock = {}, cache, threading.Lock()
        if cache and os.path.exists(cache):
            import numpy as np
            z = np.load(cache, allow_pickle=False); self.cache = dict(zip(z["keys"].tolist(), z["vecs"]))

    def _embed(self, texts, bs=64):
        torch, outs = self.torch, []
        for i in range(0, len(texts), bs):
            b = self.tok(texts[i:i + bs], padding=True, truncation=True, max_length=256, return_tensors="pt").to("cuda")
            with torch.no_grad():
                h = self.model(**b).last_hidden_state[:, -1]
            outs.append(torch.nn.functional.normalize(h.float(), dim=-1).cpu().numpy())
        import numpy as np
        return np.concatenate(outs) if outs else np.zeros((0, 1024), "float32")

    def index(self, texts):
        import numpy as np
        keys = [hashlib.sha1(t.encode()).hexdigest() for t in texts]
        with self.lock:
            todo = sorted({k: t for k, t in zip(keys, texts) if k not in self.cache}.items())
            if todo:
                for (k, _), v in zip(todo, self._embed([t for _, t in todo])): self.cache[k] = v
            return np.stack([self.cache[k] for k in keys])

    def search(self, mat, query, k):
        q = "Instruct: Given a description of a software issue, retrieve the code that is relevant\nQuery: " + query
        with self.lock:
            v = self._embed([q])[0]
        return (-(mat @ v)).argsort()[:k].tolist()

    def save(self):
        import numpy as np
        if self.cache_path:
            with self.lock:
                np.savez(self.cache_path, keys=list(self.cache), vecs=np.stack(list(self.cache.values())))


class PotionEmbedder(Embedder):
    """B6: a weak static embedder (model2vec potion-base-8M, CPU, mean of static token vectors; the kind of dense
    retriever SWE-Explore found close to random). Same interface and cache as Embedder; no instruction prefix."""

    def __init__(self, model="minishlab/potion-base-8M", cache=None):
        from model2vec import StaticModel
        self.m = StaticModel.from_pretrained(model)
        cache = cache and cache.replace(".npz", "_potion.npz")   # never read Qwen vectors (1024-d) for the same text hash
        self.cache, self.cache_path, self.lock = {}, cache, threading.Lock()
        if cache and os.path.exists(cache):
            import numpy as np
            z = np.load(cache, allow_pickle=False); self.cache = dict(zip(z["keys"].tolist(), z["vecs"]))

    def _embed(self, texts, bs=256):
        import numpy as np
        if not texts: return np.zeros((0, 256), "float32")
        v = np.asarray(self.m.encode(list(texts), batch_size=bs), dtype="float32")
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-8)

    def search(self, mat, query, k):
        with self.lock:
            v = self._embed([query])[0]
        return (-(mat @ v)).argsort()[:k].tolist()


class STEmbedder(PotionEmbedder):
    """A3 embedder sweep: any sentence-transformers model (e.g. BAAI/bge-base-en-v1.5, flax-sentence-embeddings/st-codesearch-distilroberta-base),
    GPU, normalised, no instruction prefix; its own cache file per model."""

    def __init__(self, model, cache=None):
        from sentence_transformers import SentenceTransformer
        self.m = SentenceTransformer(model, trust_remote_code=True, device="cuda")
        self.m.max_seq_length = 512
        cache = cache and cache.replace(".npz", "_" + re.sub(r"\W+", "_", model.rstrip("/").split("/")[-1]) + ".npz")
        self.cache, self.cache_path, self.lock = {}, cache, threading.Lock()
        if cache and os.path.exists(cache):
            import numpy as np
            z = np.load(cache, allow_pickle=False); self.cache = dict(zip(z["keys"].tolist(), z["vecs"]))

    def _embed(self, texts, bs=64):
        import numpy as np
        if not texts: return np.zeros((0, self.m.get_sentence_embedding_dimension()), "float32")
        return np.asarray(self.m.encode(list(texts), batch_size=bs, normalize_embeddings=True), dtype="float32")


GRAPH_CACHE = None  # --graph-cache DIR: <instance_id>.pkl.gz from precompute.py (identical to hd.build_graph, ~50x faster)


def graph_for(iid, files):
    p = GRAPH_CACHE and os.path.join(GRAPH_CACHE, iid + ".pkl.gz")
    if p and os.path.exists(p):
        with open(p, "rb") as f: return pickle.loads(gzip.decompress(f.read()))
    return hd.build_graph(files)


NO_THINK = False    # --no-think: Qwen3 hybrid models (e.g. Qwen3-8B) answer without a thinking block
MAX_TOKENS = 2048   # --max-tokens: per request (thinking-on runs use more, since reasoning tokens count against it)
TEMPERATURE = 0.0   # --temperature
SEED = None         # --seed: per-request sampling seed (vLLM), for reproducible T>0 runs
FORCE_FIRST = {}    # --force-first "E=semantic_search;T=find_entity,graph_neighbors": tools required on turns 0, 1, ...


def parse_force_first(spec):
    """'E=semantic_search;T=find_entity,graph_neighbors' -> {'E': ['semantic_search'], 'T': [...]}"""
    out = {}
    for part in filter(None, (spec or "").split(";")):
        arm, tools = part.split("=")
        out[arm.strip()] = [t.strip() for t in tools.split(",") if t.strip()]
        assert all(t in ARMS[arm.strip()] for t in out[arm.strip()]), f"{part}: tool not in arm {arm}"
    return out


FORCED_MAX_TOKENS, FORCED_TRIES = 256, 2   # a named (forced) call can run away under constrained decoding at T=0


def chat(url, model, messages, tools, tool_choice="auto", max_tokens=2048):
    body = {"model": model, "messages": messages, "tools": tools, "tool_choice": tool_choice,
            "temperature": TEMPERATURE, "max_tokens": max_tokens}
    if SEED is not None: body["seed"] = SEED
    if NO_THINK: body["chat_template_kwargs"] = {"enable_thinking": False}
    body["logprobs"], body["return_tokens_as_token_ids"] = True, True   # log the generated token ids (exact probe replay)
    body = json.dumps(body).encode()
    req = urllib.request.Request(url + "/chat/completions", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)


def run_agent(repo, issue, arm, gold, url, model):
    tools = [tool_schema(t) for t in ARMS[arm] + ["submit"]]
    msgs = [{"role": "system", "content": SYSTEM_VARIANTS[PROMPT_VARIANT]}, {"role": "user", "content": f"Issue:\n{issue[:6000]}"}]
    steps, submitted, revealed, first_hit, usage, force = [], None, set(), None, 0, False
    seq, fpos, ftries = FORCE_FIRST.get(arm, []), 0, 0   # forced sequence advances only on a valid forced call
    repo.issue_words, scripted = words(issue), None   # scripted: (entity, nodes shown) of the first graph_neighbors call
    force = arm == "N"   # arm N: the single turn must call submit
    for step in range(1 if arm == "N" else MAX_STEPS):  # MAX_STEPS can be raised with --max-steps (B-cap)
        t0 = time.time()
        forced_tool = seq[fpos] if fpos < len(seq) else None
        try:  # a turn without a tool call makes the next turn require one (at T=0 the model otherwise repeats itself)
            choice = ({"type": "function", "function": {"name": forced_tool}} if forced_tool
                      else "required" if force else "auto")
            r = chat(url, model, msgs, tools, choice, FORCED_MAX_TOKENS if forced_tool else MAX_TOKENS)
        except Exception as e:  # context overflow or server error ends the episode
            steps.append({"step": step, "error": str(e)[:200]}); break
        u = r.get("usage", {}); usage = u.get("total_tokens", usage)
        gen_ids, gen_lp = _token_ids(r["choices"][0])
        meta = {"step": step, "secs": round(time.time() - t0, 2), "prompt_tokens": u.get("prompt_tokens"),
                "completion_tokens": u.get("completion_tokens"), "finish": r["choices"][0].get("finish_reason"), "forced": force,
                "forced_tool": forced_tool, "completion_token_ids": gen_ids, "completion_logprobs": gen_lp}
        truncated = meta["finish"] == "length"
        m = r["choices"][0]["message"]
        msgs.append({k: m[k] for k in ("role", "content", "tool_calls") if m.get(k) is not None})
        calls = m.get("tool_calls") or []
        force = not calls
        if forced_tool:  # advance on a valid forced call; retry a cut-off/unparseable one, then give up on it
            ok = bool(calls) and not truncated and _args_ok(calls[0])
            ftries = 0 if ok else ftries + 1
            if ok or ftries >= FORCED_TRIES: fpos, ftries = fpos + 1, 0
        if not calls:
            msgs.append({"role": "user", "content": "Use a tool, or call submit with your ranked locations."})
            steps.append({**meta, "tool": None, "content": (m.get("content") or "")[:2000]}); continue
        for c in calls:
            name = c["function"]["name"]
            args = _parse_args(c)
            bad = truncated or not _args_ok(c)
            c["function"]["arguments"] = json.dumps(args)   # history must stay valid JSON, or the server rejects every later turn
            if bad and name != "submit":
                text, rev = (f"invalid arguments for {name} (output cut off or not JSON); call it again with short arguments", set())
            elif name == "submit":
                locs = args.get("locations", [])
                submitted = [str(x) for x in (locs if isinstance(locs, list) else [locs] if locs else [])]
                text, rev = "submitted", set()
            elif name in ARMS[arm]:
                text, rev = repo.call(name, args)
            else:
                text, rev = f"tool {name} is not available", set()
            if SCRIPTED_HOP2 and scripted is None and name == "graph_neighbors" and not bad and rev:
                scripted = (repo.resolve(str(args.get("entity", ""))), rev)
            g = rev & gold
            if g and first_hit is None: first_hit = step
            revealed |= g
            steps.append({**meta, "tool": name, "args": args, "n_revealed": len(rev), "gold_revealed": sorted(g),
                          "obs_chars": len(text), "bad_args": bad})
            msgs.append({"role": "tool", "tool_call_id": c.get("id", name), "content": text})
        if submitted is None and scripted and scripted[1] is not None:   # C5: one harness-made expansion, shown as the agent's own call
            src, shown = scripted; scripted = (src, None)
            cands = [v for v in sorted(shown) if v != src and repo.nodes[v][0] != "file"]
            if cands:
                v = max(cands, key=repo.overlap)   # sorted() + max: ties go to the first id, deterministic
                args = {"entity": v, "hops": 1}
                text, rev = repo.call("graph_neighbors", args)
                g = rev & gold
                if g and first_hit is None: first_hit = step
                revealed |= g
                msgs.append({"role": "assistant", "content": "", "tool_calls": [{"id": "scripted_hop2", "type": "function",
                             "function": {"name": "graph_neighbors", "arguments": json.dumps(args)}}]})
                msgs.append({"role": "tool", "tool_call_id": "scripted_hop2", "content": text})
                steps.append({"step": step, "scripted": True, "tool": "graph_neighbors", "args": args, "n_revealed": len(rev),
                              "gold_revealed": sorted(g), "obs_chars": len(text), "bad_args": False})
        if submitted is not None: break
    return {"submitted": submitted, "steps": steps, "first_gold_step": first_hit, "gold_revealed": sorted(revealed),
            "n_steps": len(steps), "tokens": usage, "messages": msgs}


def _token_ids(choice):
    """(generated token ids, their log-probabilities under the serving engine) from vLLM's logprobs with
    return_tokens_as_token_ids ('token_id:123'); (None, None) if unavailable"""
    try:
        c = choice["logprobs"]["content"]
        return [int(t["token"].split(":", 1)[1]) for t in c], [round(float(t["logprob"]), 5) for t in c]
    except (KeyError, TypeError, ValueError, IndexError):
        return None, None


def _parse_args(c):
    try:
        a = json.loads(c["function"].get("arguments") or "{}")
    except json.JSONDecodeError:
        return {}
    return a if isinstance(a, dict) else {}


def _args_ok(c):
    try:
        return isinstance(json.loads(c["function"].get("arguments") or "{}"), dict)
    except json.JSONDecodeError:
        return False


def score(submitted, gold, gold_files):
    sub = submitted or []
    files = list(dict.fromkeys(s.split(":")[0] for s in sub))
    funcs = [s for s in sub if ":" in s]
    gf = {g for g in gold if ":" in g}

    def match(s, g):  # 'a.py:C.m' matches gold 'a.py:C.m' or a gold nested inside it / it nested inside gold
        return s == g or g.startswith(s + ".") or s.startswith(g + ".")
    f10 = funcs[:10]
    return {"file_acc5": float(set(gold_files) <= set(files[:5])),
            "file_recall5": len(set(gold_files) & set(files[:5])) / max(len(gold_files), 1),
            "func_acc10": float(bool(gf) and all(any(match(s, g) for s in f10) for g in gf)) if gf else None,
            "func_recall10": (sum(any(match(s, g) for s in f10) for g in gf) / len(gf)) if gf else None}


def one(job):
    """All requested arms on one instance; the graph (and the embedding index) is built once."""
    inst, arms, a, embedder = job
    repo_dir = os.path.join(a.repos, inst["repo"].replace("/", "__"))
    files = hd.load_files(repo_dir, inst["base_commit"])
    repo = Repo(files, embedder if {"E", "ET"} & set(arms) else None, graph_for(inst["instance_id"], files))
    gold = hd.patch_targets(inst["patch"], repo.nodes, repo.spans)
    gold_files = sorted({repo.nodes[g][2] for g in gold})
    out = []
    for arm in arms:
        t0 = time.time()
        try:
            res = run_agent(repo, inst["problem_statement"], arm, gold, a.url, a.model)
            out.append({"instance_id": inst["instance_id"], "arm": arm, "bucket": inst["bucket"], "gold": sorted(gold),
                        "seconds": round(time.time() - t0, 1), **score(res["submitted"], gold, gold_files), **res})
        except Exception as e:
            out.append({"instance_id": inst["instance_id"], "arm": arm, "bucket": inst["bucket"], "error": f"{type(e).__name__}: {e}"[:300]})
    return out


def selftest():
    files = {"pkg/__init__.py": "", "pkg/a.py": "from pkg.b import helper\nclass Base:\n    def run(self):\n        return helper()\n",
             "pkg/b.py": "def helper():\n    return deep()\n\ndef deep():\n    x = 1\n    return x\n"}
    r = Repo(files)
    t, rev = r.call("grep", {"pattern": r"def deep"}); assert "pkg/b.py:4" in t and rev == {"pkg/b.py:deep"}, (t, rev)
    t, rev = r.call("find_entity", {"name": "run"}); assert "pkg/a.py:Base.run" in rev, t
    t, rev = r.call("graph_neighbors", {"entity": "pkg/b.py:helper"}); assert "pkg/b.py:deep" in rev and "calls" in t, t
    t, rev = r.call("read_file", {"path": "pkg/a.py", "start": 3, "end": 4}); assert rev == {"pkg/a.py:Base.run"}, rev
    assert r.call("list_dir", {"path": ""})[0].startswith("pkg/")
    for root in (".", "./", "/", " . "): assert r.call("list_dir", {"path": root})[0].startswith("pkg/"), root
    assert r.call("list_dir", {"path": "./pkg"})[0] == r.call("list_dir", {"path": "pkg"})[0]
    assert r.call("read_file", {"path": "./pkg/a.py"})[0] == r.call("read_file", {"path": "pkg/a.py"})[0]
    assert r.call("grep", {"pattern": "def", "path_prefix": "./pkg"})[0] == r.call("grep", {"pattern": "def", "path_prefix": "pkg"})[0]
    global OBS_CHARS
    keep, OBS_CHARS = OBS_CHARS, 30   # only the first read line fits -> only its node is revealed
    t, rev = r.call("read_file", {"path": "pkg/b.py", "start": 1, "end": 6})
    OBS_CHARS = keep
    assert rev == {"pkg/b.py:helper"} and "truncated" in t, (t, rev)
    t, rev = r.call("grep", {"pattern": 5}); assert t.startswith("bad arguments"), t
    global GRAPH_STYLE, GRAPH_OBS
    r.issue_words = words("deep helper returns wrong value")
    assert words("EmailValidator.validate_domain_part self") == {"email", "validator", "validate", "domain", "part"}
    t, rev = r.call("graph_closure", {"entity": "pkg/a.py:Base.run"})
    assert "pkg/a.py:Base.run --calls--> pkg/b.py:helper --calls--> pkg/b.py:deep" in t and "pkg/b.py:deep" in rev, t
    assert t.index("pkg/b.py:helper") < t.index("pkg/a.py:Base "), t   # overlap ranks helper/deep above the class
    GRAPH_STYLE = "compressed"
    t, rev = r.call("graph_neighbors", {"entity": "pkg/a.py:Base.run", "hops": 2})
    GRAPH_STYLE = "raw"
    assert "calls (1):" in t and "2-hop (" in t and "--calls--> pkg/b.py:helper --calls--> pkg/b.py:deep" in t, t
    big = Repo({"m.py": "def hub():\n" + "".join(f"    f{i}()\n" for i in range(120)) + "".join(f"def f{i}():\n    pass\n" for i in range(120))})
    assert big.call("graph_neighbors", {"entity": "m.py:hub"})[0].count("\n") < 60
    GRAPH_OBS = 16000
    t, _ = big.call("graph_neighbors", {"entity": "m.py:hub"})
    GRAPH_OBS = OBS_CHARS
    assert t.count("--calls-->") == 120 and "truncated" not in t, t[-200:]
    global chat, SCRIPTED_HOP2   # C5: a scripted expansion follows the first graph_neighbors call, once
    real, turns = chat, iter([("graph_neighbors", {"entity": "pkg/a.py:Base.run"}), ("graph_neighbors", {"entity": "pkg/a.py:Base"}),
                              ("submit", {"locations": ["pkg/b.py:deep"]})])
    chat = lambda *a, **k: (lambda n, ar: {"choices": [{"finish_reason": "tool_calls", "message": {"role": "assistant", "tool_calls": [
        {"id": n, "type": "function", "function": {"name": n, "arguments": json.dumps(ar)}}]}}]})(*next(turns))
    SCRIPTED_HOP2 = True
    res = run_agent(r, "helper gives the wrong value", "T", {"pkg/b.py:deep"}, "", "")
    chat, SCRIPTED_HOP2 = real, False
    sc = [x for x in res["steps"] if x.get("scripted")]
    assert len(sc) == 1 and sc[0]["args"]["entity"] == "pkg/b.py:helper" and sc[0]["gold_revealed"] == ["pkg/b.py:deep"], res["steps"]
    assert res["first_gold_step"] == 0 and res["submitted"] == ["pkg/b.py:deep"], res
    s = score(["pkg/b.py:deep", "pkg/a.py"], {"pkg/b.py:deep"}, ["pkg/b.py"])
    assert s["file_acc5"] == 1 and s["func_acc10"] == 1, s
    s = score(["pkg/a.py:Base"], {"pkg/a.py:Base.run"}, ["pkg/a.py"]); assert s["func_acc10"] == 1, s
    s = score([], {"pkg/a.py:Base.run"}, ["pkg/a.py"]); assert s["file_acc5"] == 0 and s["func_acc10"] == 0, s
    assert parse_force_first("E=semantic_search;T=find_entity,graph_neighbors") == {
        "E": ["semantic_search"], "T": ["find_entity", "graph_neighbors"]}
    assert parse_force_first("") == {}
    print("selftest OK")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--data"); ap.add_argument("--depth"); ap.add_argument("--repos"); ap.add_argument("--out")
    ap.add_argument("--url", default="http://localhost:8000/v1"); ap.add_argument("--model", help="served model id (required for runs; no default)")
    ap.add_argument("--per-bucket", type=int, default=40, help="0 = all 500 tasks"); ap.add_argument("--arms", default="G,E,T,ET")
    ap.add_argument("--prompt-variant", default="main", choices=sorted(SYSTEM_VARIANTS), help="system prompt wording")
    ap.add_argument("--workers", type=int, default=16); ap.add_argument("--limit", type=int)
    ap.add_argument("--no-think", action="store_true"); ap.add_argument("--emb-cache")
    ap.add_argument("--embed-model", default="Qwen/Qwen3-Embedding-0.6B", help="hub id or local directory (offline runs)")
    ap.add_argument("--embedder", choices=["qwen", "potion", "st"], default="qwen",
                    help="B6: potion = weak static embedder; A3: st = sentence-transformers model given by --embed-model")
    ap.add_argument("--max-steps", type=int, default=30); ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--temperature", type=float, default=0.0); ap.add_argument("--seed", type=int)
    ap.add_argument("--force-first", default="", help="e.g. 'E=semantic_search;T=find_entity,graph_neighbors'")
    ap.add_argument("--graph-style", choices=["raw", "compressed"], default="raw")
    ap.add_argument("--graph-obs-chars", type=int, default=OBS_CHARS)
    ap.add_argument("--scripted-hop2", action="store_true"); ap.add_argument("--buckets", help="e.g. hop2 (after sampling)")
    ap.add_argument("--graph-cache", help="directory of precomputed graphs (precompute.py graphs)")
    ap.add_argument("--only-pairs", help="file of 'instance_id arm' lines: run exactly these episodes (harness-fix reruns)")
    ap.add_argument("--skip-sample", type=int, default=0, help="drop the seeded K-per-bucket sample (B1: --per-bucket 0 --skip-sample 40 = 340 tasks)")
    a = ap.parse_args()
    global NO_THINK, TEMPERATURE, SEED, FORCE_FIRST, MAX_STEPS, GRAPH_STYLE, GRAPH_OBS, SCRIPTED_HOP2, GRAPH_CACHE, PROMPT_VARIANT, MAX_TOKENS
    GRAPH_CACHE = a.graph_cache
    MAX_STEPS, GRAPH_STYLE, GRAPH_OBS, SCRIPTED_HOP2 = a.max_steps, a.graph_style, a.graph_obs_chars, a.scripted_hop2
    print(f"config: graph_style {GRAPH_STYLE} graph_obs_chars {GRAPH_OBS} scripted_hop2 {SCRIPTED_HOP2} max_steps {MAX_STEPS}", flush=True)
    NO_THINK, TEMPERATURE, SEED, FORCE_FIRST = a.no_think, a.temperature, a.seed, parse_force_first(a.force_first)
    PROMPT_VARIANT, MAX_TOKENS = a.prompt_variant, a.max_tokens
    print(f"config: model {a.model} temperature {TEMPERATURE} seed {SEED} force_first {FORCE_FIRST} no_think {NO_THINK}", flush=True)
    if a.selftest: return selftest()
    if not a.model: raise SystemExit("--model is required (no default model)")
    import pandas as pd
    depth = pd.read_csv(a.depth)
    data = pd.read_parquet(a.data).merge(depth[["instance_id", "bucket"]], on="instance_id")
    rng, pick = random.Random(0), []
    for b in ["hop0", "hop1", "hop2", "hop3+"]:
        ids = sorted(data[data.bucket == b].instance_id); rng.shuffle(ids); pick += ids[: a.per_bucket]
    if a.per_bucket == 0: pick = list(data.instance_id)   # all 500 Verified tasks, incl. no_mention / unreachable (no hop label)
    if a.skip_sample:   # B1: the tasks outside the seeded K-per-bucket sample (the 340 not in the 160 already run)
        rng2, skip = random.Random(0), set()
        for b in ["hop0", "hop1", "hop2", "hop3+"]:
            ids = sorted(data[data.bucket == b].instance_id); rng2.shuffle(ids); skip |= set(ids[: a.skip_sample])
        pick = [i for i in pick if i not in skip]
    insts = data[data.instance_id.isin(pick)].sort_values("instance_id").to_dict("records")
    if a.buckets: insts = [i for i in insts if i["bucket"] in a.buckets.split(",")]
    only = {tuple(l.split()) for l in open(a.only_pairs) if l.strip()} if a.only_pairs else None
    if only is not None:
        data_all = data.to_dict("records")   # the pairs may lie outside the sample: take their tasks from all 500
        insts = sorted([i for i in data_all if any(i["instance_id"] == x for x, _ in only)], key=lambda i: i["instance_id"])
    insts = insts[: a.limit]
    print(f"sample: {len(insts)} instances; buckets {collections.Counter(i['bucket'] for i in insts)}", flush=True)
    os.makedirs(a.out, exist_ok=True)
    out_path = os.path.join(a.out, "results.jsonl")
    done = set()
    if os.path.exists(out_path):
        done = {(r["instance_id"], r["arm"]) for r in map(json.loads, open(out_path))}
    arms = a.arms.split(",")
    E_cls = {"potion": PotionEmbedder, "st": STEmbedder, "qwen": Embedder}[a.embedder]
    embedder = (E_cls(a.embed_model if a.embedder != "potion" else "minishlab/potion-base-8M",
                      cache=a.emb_cache or os.path.join(a.out, "emb_cache.npz"))
                if {"E", "ET"} & set(arms) else None)
    jobs = [(i, [arm for arm in arms if (i["instance_id"], arm) not in done and (only is None or (i["instance_id"], arm) in only)], a, embedder)
            for i in insts]
    jobs = [j for j in jobs if j[1]]
    total = sum(len(j[1]) for j in jobs)
    print(f"episodes: {total} on {len(jobs)} instances ({len(done)} already done)", flush=True)
    lock, n = threading.Lock(), 0
    with ThreadPoolExecutor(a.workers) as ex, open(out_path, "a") as f, open(os.path.join(a.out, "traces.jsonl"), "a") as tf:
        for fut in as_completed([ex.submit(_safe, one, j) for j in jobs]):   # saved as each episode finishes: one slow episode no longer holds back the rest
            rs = fut.result()
            with lock:
                for r in rs:
                    msgs = r.pop("messages", None)
                    if msgs: tf.write(json.dumps({"instance_id": r["instance_id"], "arm": r["arm"], "messages": msgs}) + "\n")
                    f.write(json.dumps(r) + "\n"); n += 1
                    print(f"[{n}/{total}] {r['instance_id']} {r['arm']} {r['bucket']} file_acc5={r.get('file_acc5')} "
                          f"func_acc10={r.get('func_acc10')} steps={r.get('n_steps')} first_gold={r.get('first_gold_step')}", flush=True)
                f.flush(); tf.flush()
                if embedder and n % 40 < len(rs): embedder.save()
    if embedder: embedder.save()
    # integrity check (FINAL_PROTOCOL 6.1): every result row must have its trace row. In exploration, a network-mounted
    # traces file silently stopped accepting writes mid-run while results.jsonl kept growing.
    keys = lambda p, skip_err: [(r["instance_id"], r["arm"]) for r in map(json.loads, open(p)) if not (skip_err and r.get("error"))] \
        if os.path.exists(p) else []
    rk, tk = keys(out_path, True), keys(os.path.join(a.out, "traces.jsonl"), False)   # error rows (no episode) have no trace
    if len(rk) != len(tk) or set(rk) != set(tk):
        raise SystemExit(f"INTEGRITY FAIL: {len(rk)} results vs {len(tk)} traces in {a.out}")
    print(f"integrity OK: {len(rk)} results == {len(tk)} traces", flush=True)
    rows = [json.loads(l) for l in open(out_path)]
    df = pd.DataFrame(rows)
    ok = df[df["error"].isna()].copy() if "error" in df else df.copy()
    for c in ("file_acc5", "func_acc10", "func_recall10", "n_steps"): ok[c] = pd.to_numeric(ok[c], errors="coerce")
    summ = ok.groupby(["arm"])[["file_acc5", "func_acc10", "func_recall10", "n_steps"]].mean().round(3)
    by_b = ok.pivot_table(index="bucket", columns="arm", values="func_acc10", aggfunc="mean").round(3)
    print("\n== overall\n" + summ.to_string() + "\n\n== func_acc10 by bucket\n" + by_b.to_string())
    print(f"\nerrors: {len(df) - len(ok)}")
    json.dump({"overall": summ.to_dict(), "func_acc10_by_bucket": by_b.to_dict(), "n": len(df), "errors": len(df) - len(ok)},
              open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    if len(df) - len(ok) > 0.1 * len(df): sys.exit("more than 10% of episodes errored")


def _safe(fn, job):
    try:
        return fn(job)
    except Exception as e:  # graph build / load failure: one error row per arm
        return [{"instance_id": job[0]["instance_id"], "arm": arm, "bucket": job[0].get("bucket"),
                 "error": f"{type(e).__name__}: {e}"[:300]} for arm in job[1]]


if __name__ == "__main__":
    main()

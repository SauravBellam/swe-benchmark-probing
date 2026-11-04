"""Paper B additions (DESIGN_PAPER_B.md, Part 2b): why a shown answer is or is not used (U1), and the interface check of
the exposure-headroom account on Paper A's existing data (I1).
  recognition  U1: in episodes whose tools showed the gold, is a failure to submit it a recognition failure (the state
               at the response never registered it) or a selection failure (registered, not acted on)?
  interface    I1 (Paper A data, descriptive): the exposure / uptake split of SET - SG (shell harness, B9) next to
               ET - G (main harness), exposure in G vs SG, and ET - G on post-release tasks (B8): what the exposure-headroom
               account must also explain.
  selftest     planted recognition-failure and selection-failure worlds, and a synthetic headroom case (CPU, about a minute)
Reuses the tool-output probe of tooldag_probe (logistic, grouped CV by task, corrected resampled t-test) and the S1
decomposition of analysis_secondary, unchanged.
  python analysis_uptake.py recognition --npz P1_qwen3-4b.npz --graphs GRAPHS --out U1_qwen3-4b.json
  python analysis_uptake.py interface --results WORK/results --graphs WORK/graphs --out interface.json"""
import argparse, collections, glob, json, math, os, re, sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tooldag_probe as tp

FPR = 0.05        # "registered": the gold probe's out-of-fold score above the 95th percentile of non-gold responses of
                  # the same tool family, i.e. a 5% false-positive rate, fixed before the data


def _ns(H, rows):
    """namespace in the layout tooldag_probe.cv / estimate expect (one row per tool response)"""
    import numpy as np
    n = len(rows); c = list(zip(*rows)) if rows else [[] for _ in range(6)]
    return SimpleNamespace(H=np.array(H) if H else np.zeros((0, 1)), I=np.arange(n), J=np.arange(n), y=np.array(c[0], int),
                           P=np.array(c[1], float), g=np.array(c[2]), ti=np.array(c[3], int), i=np.array(c[4], int),
                           j=np.array(c[4], int), tool_i=np.array(c[5]), tool_j=np.array(c[5]), L=None)


def _load(npz):
    import numpy as np
    z = np.load(npz, allow_pickle=True)
    return z["XR"], json.loads(str(z["meta"]))["trajs"]


def _boot_diff(fn, groups, reps):
    """task-cluster percentile bootstrap CI and two-sided p of fn(selection)"""
    ci, p = tp.cluster_boot(lambda sel, cid: fn(sel), groups, reps, with_p=True)
    return ci, p


def _ok_fn(graphs):
    from analysis_behaviour import Graphs
    G = Graphs(graphs) if graphs else None
    return lambda t: t["ok"] if "ok" in t else tp.episode_correct(t, G)


# ------------------------------------------------------------------ U1 recognition vs selection
def recognition(npz, ok_fn, reps=2000):
    """Gold probe (state + surface, as H5a) fitted out of fold on every captured response; an exposed episode is
    'registered' if any of its gold-showing responses scores above the family threshold at FPR. Among exposed episodes:
    r_success = P(registered | correct), r_failure = P(registered | not correct). The same with the surface-only probe
    is the baseline. Estimands: r_failure (share of uptake failures that are selection failures), the gap
    r_success - r_failure (recognition explains failures if > 0), and the AUROC of the episode's best gold score for
    predicting success among exposed episodes."""
    import numpy as np
    XR, T = _load(npz); H, rows = [], []
    for ti, (x, t) in enumerate(zip(XR, T)):
        if t.get("gold_shown") is None: continue
        for q in range(t["n_calls"]):
            if not t["response_captured"][q]: continue
            H.append(x[q].astype("float32").mean(0))
            rows.append((int(t["gold_shown"][q]), tp.surface_features(t, q), t["instance_id"], ti, q, tp.TOOL_FAMILY.get(t["tools"][q], "G")))
    D = _ns(H, rows)
    if len(D.y) < 20 or len(set(D.y)) < 2 or len(set(D.g)) < 4: return {"error": "too few responses or one class", "n": int(len(D.y))}
    out = {"n_responses": int(len(D.y)), "n_gold_responses": int(D.y.sum())}
    for name, parts in (("state", "node+pos"), ("surface", "pos")):
        s = tp.cv(D, parts); reg = np.zeros(len(s), bool)
        for fam in set(D.tool_i):
            m = D.tool_i == fam; neg = s[m & (D.y == 0)]
            if len(neg) >= 10: reg[m] = s[m] > np.quantile(neg, 1 - FPR)
        ep = {}                                           # trajectory -> [any registered gold response, best gold score, task]
        for k in np.where(D.y == 1)[0]:
            e = ep.setdefault(int(D.ti[k]), [False, -np.inf, D.g[k]]); e[0] |= bool(reg[k]); e[1] = max(e[1], float(s[k]))
        tis = sorted(ep); ok = np.array([ok_fn(T[i]) for i in tis], dtype=object)
        keep = np.array([o is not None for o in ok]); tis = [i for i, k in zip(tis, keep) if k]; ok = ok[keep].astype(float)
        R = np.array([ep[i][0] for i in tis], float); S = np.array([ep[i][1] for i in tis]); grp = np.array([ep[i][2] for i in tis])
        rate = lambda sel, v: float(R[sel][ok[sel] == v].mean()) if (ok[sel] == v).any() else float("nan")
        r = {"n_exposed_episodes": len(tis), "n_correct": int(ok.sum()), "r_success": rate(slice(None), 1), "r_failure": rate(slice(None), 0)}
        r["gap"] = r["r_success"] - r["r_failure"]
        r["gap_ci"], r["gap_p"] = _boot_diff(lambda sel: rate(sel, 1) - rate(sel, 0), grp, reps)
        r["r_failure_ci"], _ = _boot_diff(lambda sel: rate(sel, 0), grp, reps)
        r["auroc_best_score_predicts_success"] = tp.auc(S, ok) if 0 < ok.sum() < len(ok) else None
        out[name] = r
    st, sf = out["state"], out["surface"]
    out["state_minus_surface_r_failure"] = st["r_failure"] - sf["r_failure"]
    out["reading"] = ("selection failures dominate (registered but not submitted)" if st["r_failure"] >= .5 and st["gap_ci"][0] <= 0 else
                      "recognition explains failures (not registered)" if st["gap_ci"][0] > 0 and st["r_failure"] < .5 else
                      "mixed: registration is lower in failures, but most failures were registered" if st["gap_ci"][0] > 0 else
                      "most failures were not registered, and success did not depend on registration")
    return out


# ------------------------------------------------------------------ uniform exposure re-detection (I1)
# The shell harness logs exposure only from 'path:LINE' references and printed entity ids, but the agents run `grep -r`
# without -n ('path:def name(...)'), so plain-shell exposure reads ~0. Re-detected here with ONE rule for both harnesses:
# a definition is shown when its def/class header line appears in a tool output whose file is known (a 'path:' or
# 'path:LINE:' prefix, grep context 'path-LINE-', the file the tool read, or a printed entity id). A header name that
# matches several definitions of the file with no line to decide is not counted (strict) and is counted as ambiguous.
HDR = re.compile(r"^\s*(?:async\s+)?(?:def|class)\s+([A-Za-z_]\w*)")
PFX = re.compile(r"^\s*(?:\./)?([\w./-]+?\.py)(?::(\d+):|-(\d+)-|:|-)(.*)$")
NUM = re.compile(r"^\s*(\d+)[\s:](.*)$")
EID = re.compile(r"([\w./-]+\.py:[A-Za-z_][\w.]*)")
READERS = {"cat", "head", "tail", "sed", "grep", "awk", "nl"}


def _norm(p):
    p = str(p or "").strip().strip("'\"")
    while p.startswith("./"): p = p[2:]
    return p.lstrip("/")


def defs_index(g):
    nodes = g[0]; by, files = collections.defaultdict(list), set()
    for nid, v in nodes.items():
        if v[0] == "file": files.add(nid)
        else: by[(v[2], v[1])].append((v[3], v[4], nid))
    return nodes, by, files


def _pick(by, path, name, line, amb):
    c = by.get((path, name), [])
    if line is not None: c = sorted((x for x in c if x[0] <= line <= x[1]), key=lambda x: x[1] - x[0])[:1]
    if len(c) == 1: return {c[0][2]}
    if len(c) > 1: amb[0] += 1
    return set()


def file_hint(name, args):
    """the single file a tool output comes from, when the output lines carry no path"""
    if name == "read_file": return _norm(args.get("path"))
    if name == "bash":
        first = str(args.get("command", "")).split("|")[0].split()
        if first and first[0] in READERS and not any(f in first for f in ("-r", "-R", "-rn", "-rl", "-Rn")):
            py = [_norm(x) for x in first[1:] if _norm(x).endswith(".py")]
            if len(py) == 1: return py[0]
    return None


def shown_headers(text, hint, idx, amb):
    nodes, by, files = idx; out = set()
    for ln in str(text or "").split("\n"):
        for m in EID.finditer(ln):
            n = _norm(m.group(1))
            if n in nodes and nodes[n][0] != "file": out.add(n)
        m = PFX.match(ln)
        if m and _norm(m.group(1)) in files:
            h = HDR.match(m.group(4)); line = m.group(2) or m.group(3)
            if h: out |= _pick(by, _norm(m.group(1)), h.group(1), int(line) if line else None, amb)
            continue
        if hint in files:
            n = NUM.match(ln); line, rest = (int(n.group(1)), n.group(2)) if n else (None, ln)
            h = HDR.match(rest)
            if h: out |= _pick(by, hint, h.group(1), line, amb)
    return out


def trajectory_shown(msgs, idx, amb):
    calls, shown = {}, set()
    for x in msgs:
        if x.get("role") == "assistant":
            for c in x.get("tool_calls") or []:
                f = c.get("function") or {}; a = f.get("arguments")
                try: a = json.loads(a) if isinstance(a, str) else (a or {})
                except ValueError: a = {}
                calls[c.get("id")] = (f.get("name"), a if isinstance(a, dict) else {})
        elif x.get("role") == "tool":
            name, args = calls.get(x.get("tool_call_id"), (None, {}))
            if name == "submit": continue
            c = x.get("content"); c = "\n".join(p.get("text", "") for p in c if isinstance(p, dict)) if isinstance(c, list) else c
            shown |= shown_headers(c, file_hint(name, args), idx, amb)
    return shown


def redetect(results, graphs, blocks=("B1", "B8", "B9"), models=None):
    """one row per scored episode of the main-variant, thinking-off, T=0.7 seed runs of the given blocks: canonical
    Acc@10, logged exposure (as S1) and re-detected header exposure"""
    import pandas as pd, analysis_behaviour as ab, models as MD
    G, rows, amb = ab.Graphs(graphs), [], [0]
    for rd in sorted(glob.glob(os.path.join(results, "*", "*", "t07_seed*"))):
        block, tag, dec = rd.split(os.sep)[-3:]
        if block not in blocks or (models and tag not in models) or "_p" in dec or dec.endswith("_think"): continue
        res = {(r["instance_id"], r["arm"]): r for r in map(json.loads, open(os.path.join(rd, "results.jsonl")))}
        for t in map(json.loads, open(os.path.join(rd, "traces.jsonl"))):
            r = res.get((t["instance_id"], t["arm"]))
            if not r or r.get("error"): continue
            gf = [g for g in (r.get("gold") or []) if ":" in g]; g = G(r["instance_id"])
            if not gf or g is None: continue
            e = ab.episode(r, G)
            if e["canonical"] is None: continue
            shown = trajectory_shown(t["messages"], defs_index(g), amb)
            rows.append({"block": block, "model": tag, "dec": dec, "variant": "main", "think": False, "arm": r["arm"], "task": r["instance_id"],
                         "canonical": e["canonical"], "exposed_logged": set(gf) <= set(r.get("gold_revealed") or []), "exposed": set(gf) <= shown})
    D = pd.DataFrame(rows); D.attrs["ambiguous_header_matches"] = amb[0]
    return D


# ------------------------------------------------------------------ I1 interface check on Paper A data
def interface(results, graphs, reps, models=("qwen3-4b", "qwen3-32b-fp8", "gemma-e4b")):
    """S1 exposure / uptake / unexposed splits with the re-detected (uniform) exposure: ET - G (B1), SET - SG (B9),
    ET - G (B8); base exposure per arm; and the agreement of re-detected with logged exposure (main harness, where the
    logging works: re-detected should be a subset, header lines lie inside the definition's span)"""
    import analysis_secondary as sec
    D = redetect(results, graphs, models=set(models))
    out = {"ambiguous_header_matches": D.attrs["ambiguous_header_matches"], "n_episodes": int(len(D))}
    for m in models:
        X = D[D.model == m]
        if not len(X): continue
        r = {}
        for nm, blk, x, y in (("main_ET_minus_G", "B1", "ET", "G"), ("shell_SET_minus_SG", "B9", "SET", "SG"), ("post_release_ET_minus_G", "B8", "ET", "G")):
            c = sec.s1_contrast(X[X.block == blk], m, x, y, reps)
            if c: r[nm] = c
        for blk, arm in (("B1", "G"), ("B1", "ET"), ("B9", "SG"), ("B9", "SET"), ("B8", "G"), ("B8", "ET")):
            A = X[(X.block == blk) & (X.arm == arm)]
            if len(A): r[f"exposure_{blk}_{arm}"] = {"redetected": float(A.exposed.mean()), "logged": float(A.exposed_logged.mean()), "n": int(len(A))}
        M = X[X.block == "B1"]
        if len(M): r["agreement_main"] = {"P(logged | redetected)": float(M[M.exposed].exposed_logged.mean()) if M.exposed.any() else None,
                                          "P(redetected | logged)": float(M[M.exposed_logged].exposed.mean()) if M.exposed_logged.any() else None}
        out[m] = r
    out["note"] = ("descriptive (Paper A test data). Exposure = the gold definition's header line shown with a known file, one rule for both "
                   "harnesses. Headroom predicts: base exposure lower in SG than in G at 32B and the shell gain carried by its exposure term.")
    return out


# ------------------------------------------------------------------ synthetic validation
def selftest():
    """Planted worlds through the real code path (npz files in the extraction layout): selection failure (the state
    registers gold in every exposed episode) and recognition failure (only in episodes that end correct); and the
    interface check on synthetic Paper A results."""
    import tempfile, numpy as np
    rng = np.random.default_rng(0); d = 32; tmp = tempfile.mkdtemp()
    def world(path, mode, arm="ET", n_traj=240):
        XR, T = [], []
        for k in range(n_traj):
            ok = bool(rng.random() < .5); n = 6; gold_q = int(rng.integers(0, n)); tools = list(rng.choice(["grep", "semantic_search", "graph_neighbors"], n))
            gold = [False] * n; gold[gold_q] = True
            v = rng.normal(0, 1, (n, 7, d)).astype("float32"); B = []
            for q in range(n):
                if mode == "selection" and gold[q]: v[q, :, 0] += 3
                if mode == "recognition" and gold[q] and ok: v[q, :, 0] += 3
                if q < n - 1 and rng.random() < .6: B.append([q, q + 1])
            XR.append(v.astype("float16"))
            T.append({"instance_id": f"r__t-{k % 60}", "arm": arm, "n_calls": n, "tools": tools, "issue": "fix the parser",
                      "outputs": ["pkg/a.py:12: def f(): pass"] * n, "response_captured": [True] * n, "gold_shown": gold,
                      "nodes_shown": [1] * n, "B": B, "ok": ok})
        np.savez_compressed(path, XR=np.array(XR, dtype=object), meta=json.dumps({"model": "synthetic", "trajs": T}))
        return path
    ok_fn = lambda t: t["ok"]
    sel = recognition(world(f"{tmp}/sel.npz", "selection"), ok_fn, 300)
    rec = recognition(world(f"{tmp}/rec.npz", "recognition"), ok_fn, 300)
    print("selection world:", json.dumps({k: sel["state"][k] for k in ("r_success", "r_failure", "gap_ci")}), sel["reading"])
    print("recognition world:", json.dumps({k: rec["state"][k] for k in ("r_success", "r_failure", "gap_ci")}), rec["reading"])
    assert sel["state"]["r_failure"] > .7 and sel["state"]["gap_ci"][0] <= 0 < sel["state"]["gap_ci"][1], sel["state"]
    assert rec["state"]["r_failure"] < .3 and rec["state"]["gap_ci"][0] > .4, rec["state"]
    assert sel["surface"]["r_failure"] < .3, "surface cues carry no gold signal in the synthetic worlds"
    # the uniform exposure detector on the real output formats
    nodes = {"pkg/a.py": ("file", "a", "pkg/a.py", 1, 10**9), "pkg/a.py:f": ("function", "f", "pkg/a.py", 10, 20),
             "pkg/a.py:C": ("class", "C", "pkg/a.py", 30, 60), "pkg/a.py:C.g": ("function", "g", "pkg/a.py", 32, 40),
             "pkg/a.py:C.f": ("function", "f", "pkg/a.py", 42, 50)}
    idx = defs_index((nodes, None, None, None)); amb = [0]
    S = lambda text, hint=None: shown_headers(text, hint, idx, amb)
    assert S("pkg/a.py:    def g(self):") == {"pkg/a.py:C.g"}                       # grep -r, no -n
    assert S("./pkg/a.py:32:    def g(self):") == {"pkg/a.py:C.g"}                   # grep -rn
    assert S("pkg/a.py:12: def f(x):") == {"pkg/a.py:f"} and S("pkg/a.py:43:    def f(self):") == {"pkg/a.py:C.f"}   # line decides
    n0 = amb[0]; assert S("pkg/a.py:def f(x):") == set() and amb[0] == n0 + 1           # ambiguous without a line: not counted
    assert S("   32     def g(self):", "pkg/a.py") == {"pkg/a.py:C.g"}               # read_file / nl output of a known file
    assert S("class C:", "pkg/a.py") == {"pkg/a.py:C"} and S("class C:") == set()   # cat of a known file; no file -> nothing
    assert S("pkg/a.py:C.g  def g(self)") == {"pkg/a.py:C.g"}                        # entity id (structural tools)
    assert S("pkg/a.py:    x = g(1)") == set()                                      # a call is not a header
    assert file_hint("bash", {"command": "cat pkg/a.py | head -40"}) == "pkg/a.py" and file_hint("bash", {"command": "grep -rn x ."}) is None
    msgs = [{"role": "assistant", "tool_calls": [{"id": "1", "function": {"name": "bash", "arguments": json.dumps({"command": "sed -n 30,45p pkg/a.py"})}}]},
            {"role": "tool", "tool_call_id": "1", "content": "class C:\n    def g(self):\n        pass"}]
    assert trajectory_shown(msgs, idx, amb) == {"pkg/a.py:C", "pkg/a.py:C.g"}
    print("exposure detector cases OK")
    # I1 end to end on synthetic Paper A results: a large model that already finds the gold with grep (exposure .8) but not
    # with the shell (.3); the tools raise exposure to .9 / .85 -> small main gain, large shell gain, both through exposure
    import random as _r, analysis_secondary as sec
    root = tempfile.mkdtemp(); rr = _r.Random(2)
    def write(block, arm, p_exp, p_up, tag="qwen3-32b-fp8"):
        dd = os.path.join(root, block, tag, sec.SEED1); os.makedirs(dd, exist_ok=True)
        with open(os.path.join(dd, "results.jsonl"), "a") as f:
            for k in range(200):
                ex = rr.random() < p_exp; ok = ex and rr.random() < p_up
                f.write(json.dumps({"instance_id": f"o__r-{k}", "arm": arm, "gold": ["a.py:f"], "gold_revealed": ["a.py:f"] if ex else [],
                                    "submitted": ["a.py:f"] if ok else ["a.py:z"], "steps": [{"tool": "grep"}], "func_acc10": float(ok), "n_steps": 1}) + "\n")
    write("B1", "G", .8, .5); write("B1", "ET", .9, .5); write("B9", "SG", .3, .5); write("B9", "SET", .85, .5); write("B8", "G", .5, .5); write("B8", "ET", .6, .5)
    D = sec.load(root, None); I = {}
    for nm, blk, x, y in (("main_ET_minus_G", "B1", "ET", "G"), ("shell_SET_minus_SG", "B9", "SET", "SG"), ("post_release_ET_minus_G", "B8", "ET", "G")):
        I[nm] = sec.s1_contrast(D[D.block == blk], "qwen3-32b-fp8", x, y, 300)
    for k, (blk, arm) in {"G": ("B1", "G"), "ET": ("B1", "ET"), "SG": ("B9", "SG"), "SET": ("B9", "SET")}.items():
        I[f"exposure_{k}"] = sec.pab(sec.arm_counts(D[D.block == blk], "qwen3-32b-fp8", arm))[0]
    print("interface:", json.dumps({k: round(I[k], 3) for k in ("exposure_G", "exposure_SG", "exposure_ET", "exposure_SET")}),
          "main exposure term", round(I["main_ET_minus_G"]["exposure"]["est"], 3), "shell exposure term", round(I["shell_SET_minus_SG"]["exposure"]["est"], 3))
    assert I["exposure_SG"] < I["exposure_G"] - .3 and I["shell_SET_minus_SG"]["exposure"]["est"] > I["main_ET_minus_G"]["exposure"]["est"] + .15, I
    assert abs(I["shell_SET_minus_SG"]["uptake"]["est"]) < .15 and "post_release_ET_minus_G" in I
    print("analysis_uptake selftest OK")


def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("recognition"); r.add_argument("--npz", required=True); r.add_argument("--graphs"); r.add_argument("--out", required=True)
    r.add_argument("--boot", type=int, default=2000)
    i = sp.add_parser("interface"); i.add_argument("--results", required=True); i.add_argument("--graphs", required=True); i.add_argument("--out", required=True)
    i.add_argument("--boot", type=int, default=2000)
    sp.add_parser("selftest")
    a = ap.parse_args()
    if a.cmd == "selftest": return selftest()
    res = recognition(a.npz, _ok_fn(a.graphs), a.boot) if a.cmd == "recognition" else interface(a.results, a.graphs, a.boot)
    json.dump(res, open(a.out, "w"), indent=1, default=float); print(json.dumps(res, default=float)[:3000])


if __name__ == "__main__":
    main()

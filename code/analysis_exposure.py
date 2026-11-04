"""Paper A, exploratory (not pre-registered): exposure re-detected from the trajectories with ONE rule for both harnesses,
because the shell harness logs exposure only from 'path:LINE' references and the agents run `grep -r` without -n
(REPORTING_CAVEATS.md). Gives the S1 exposure / uptake / unexposed split of ET - G (B1), SET - SG (B9) and ET - G (B8)
with the uniform exposure, base exposure per arm, and its agreement with the logged exposure in the main harness.
  python analysis_exposure.py interface --results WORK/results --graphs WORK/graphs --out exposure_check.json
  python analysis_exposure.py selftest"""
import argparse, collections, glob, json, math, os, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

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
    """the uniform exposure detector on the real output formats, and the split on synthetic Paper A results"""
    import tempfile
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
    print("analysis_exposure selftest OK")


def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    i = sp.add_parser("interface"); i.add_argument("--results", required=True); i.add_argument("--graphs", required=True); i.add_argument("--out", required=True)
    i.add_argument("--boot", type=int, default=2000)
    sp.add_parser("selftest")
    a = ap.parse_args()
    if a.cmd == "selftest": return selftest()
    res = interface(a.results, a.graphs, a.boot)
    json.dump(res, open(a.out, "w"), indent=1, default=float); print(json.dumps(res, default=float)[:3000])


if __name__ == "__main__":
    main()

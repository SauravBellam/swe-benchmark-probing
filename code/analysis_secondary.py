"""Paper A secondary analyses S1-S4 (DESIGN 6.6, amendment 2026-11-01). Outside the Holm families; H1-H4 are untouched.

main    S1 exposure / uptake / unexposed decomposition (ET-G, ET-PL, PL-G per model, main tasks; size trend),
        S2 post-release tasks (B8, B8N), S3 shell harness (B9 vs B1), S4 Tier 1 failure categories (every block)
sheets  S4 Tier 2: 50 failures per (model, arm) for Qwen3-4B / 32B, arms G, ET, PL, seed 1, Tier-1 categories T4 / T7,
        random.Random(0); one blinded sheet per coder (model and arm hidden, tool names replaced per episode) and a key
kappa   Cohen's kappa of the two coders, S codes and U codes separately (before discussion)
  python analysis_secondary.py main --results ROOT --graphs GRAPHS --out OUT_DIR [--reps 10000]
  python analysis_secondary.py sheets --results ROOT --graphs GRAPHS --out DIR
  python analysis_secondary.py kappa --key DIR/key.csv --a DIR/sheet_A.csv --b DIR/sheet_B.csv --out OUT.json
  python analysis_secondary.py selftest"""
import argparse, csv, glob, json, math, os, random, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analysis_behaviour as ab
import models as MD

SEED1 = "t07_seed1"
TIER1 = ["T1 error", "T2 no submission", "T3 no valid entry", "T4 not exposed", "T5 ranked out", "T6 partial", "T7 exposed, not submitted"]
S_CODES = ["S-VOCAB", "S-WRONG", "S-LOOP", "S-MISUSE", "S-EARLY", "S-ISSUE", "S-OTHER"]
U_CODES = ["U-NEIGH", "U-SKIM", "U-ROLE", "U-OTHER"]


# ------------------------------------------------------------------ per-episode fields beyond analysis_behaviour.episode
def match(s, g): return s == g or g.startswith(s + ".") or s.startswith(g + ".")


def tier1(r, rep, valid, nodes_known):
    """FAILURE_CODEBOOK Tier 1 for a failed episode (canonical Acc@10 = 0): the first rule that applies"""
    gf = [g for g in (r.get("gold") or []) if ":" in g]
    steps = r.get("steps") or []
    if any(s.get("error") for s in steps): return TIER1[0]
    if r.get("submitted") is None: return TIER1[1]
    if nodes_known and not any(valid): return TIER1[2]
    if not set(gf) <= set(r.get("gold_revealed") or []): return TIER1[3]
    funcs = [s for s in rep if ":" in s]; top = funcs[:10]
    if all(any(match(s, g) for s in funcs) for g in gf): return TIER1[4]
    if any(any(match(s, g) for s in top) for g in gf): return TIER1[5]
    return TIER1[6]


def load(root, graphs):
    """analysis_behaviour.load plus S1 exposure and the S4 Tier-1 category (rows in the same order and with the same filter)"""
    import pandas as pd
    G, rows = ab.Graphs(graphs), []
    for path in sorted(glob.glob(os.path.join(root, "*", "*", "*", "results.jsonl"))):
        block, tag, run = path.split(os.sep)[-4:-1]
        if tag not in MD.MODELS: continue
        think = run.endswith("_think"); run0 = run[:-6] if think else run
        dec, _, variant = run0.partition("_p") if "_p" in run0 else (run0, "", "")
        for r in map(json.loads, open(path)):
            if r.get("error"): continue
            gf = [g for g in (r.get("gold") or []) if ":" in g]
            if r.get("func_acc10") is None and not gf: continue
            e = ab.episode(r, G); g = G(r["instance_id"]); sub = [str(x) for x in (r.get("submitted") or [])]
            if g is not None: nodes, _, _, spans = g; rep = [ab.repair(s, nodes, spans) for s in sub]; valid = [s in nodes for s in rep]
            else: rep, valid = sub, [True] * len(sub)
            rows.append({"block": block, "model": tag, "family": MD.family(tag), "size": MD.label(tag), "params": MD.params(tag),
                         "dec": dec, "variant": f"p{variant}" if variant else "main", "think": think, "arm": r["arm"],
                         "task": r["instance_id"], "run_dir": os.path.dirname(path), "canonical": e["canonical"],
                         "exposed": bool(gf) and set(gf) <= set(r.get("gold_revealed") or []),
                         "tier1": None if e["canonical"] in (1.0, None) else tier1(r, rep, valid, g is not None)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ S1
def decompose(p, a, b, p0, a0, b0):
    """Acc = b + p(a - b). Exact: X - Y = dp (a_bar - b_bar) + p_bar da + (1 - p_bar) db (bars: mean of the two arms)"""
    pb, ab_, bb = (p + p0) / 2, (a + a0) / 2, (b + b0) / 2
    return {"exposure": (p - p0) * (ab_ - bb), "uptake": pb * (a - a0), "unexposed": (1 - pb) * (b - b0)}


def arm_counts(D, model, arm):
    """task -> [episodes, exposed, exposed and correct, not exposed and correct] (main tasks, T=0.7 seeds)"""
    X = D[(D.model == model) & (D.arm == arm) & D.dec.map(ab.SEEDS) & D.canonical.notna()]
    c = X.assign(n=1, e=X.exposed.astype(int), ec=(X.exposed & (X.canonical == 1)).astype(int),
                 uc=(~X.exposed & (X.canonical == 1)).astype(int)).groupby("task")[["n", "e", "ec", "uc"]].sum()
    return c


def pab(c):
    n, e, ec, uc = (float(c[k].sum()) for k in ("n", "e", "ec", "uc"))
    return e / n, (ec / e if e else float("nan")), (uc / (n - e) if n - e else float("nan"))


def s1_contrast(D, model, x, y, reps):
    import numpy as np
    cx, cy = arm_counts(D, model, x), arm_counts(D, model, y)
    tasks = sorted(set(cx.index) & set(cy.index))
    if not tasks: return None
    cx, cy = cx.loc[tasks], cy.loc[tasks]
    est = decompose(*pab(cx), *pab(cy))
    ax, ay = cx.values.astype(float), cy.values.astype(float); rng = np.random.default_rng(0); bs = {k: [] for k in est}
    for _ in range(reps):
        i = rng.integers(0, len(tasks), len(tasks))
        sx, sy = ax[i].sum(0), ay[i].sum(0)
        f = lambda s: (s[1] / s[0], s[2] / s[1] if s[1] else float("nan"), s[3] / (s[0] - s[1]) if s[0] - s[1] else float("nan"))
        for k, v in decompose(*f(sx), *f(sy)).items(): bs[k].append(v)
    out = {"n_tasks": len(tasks), "p_a_b": {x: pab(cx), y: pab(cy)}, "total": sum(est.values())}
    for k, v in est.items():
        arr = np.sort(np.array([z for z in bs[k] if not math.isnan(z)]))
        out[k] = {"est": v, "ci95": [float(arr[int(.025 * len(arr))]), float(arr[int(.975 * len(arr)) - 1])] if len(arr) > 20 else None,
                  "se": float(arr.std()) if len(arr) > 20 else None}
    return out


def s1(D, reps):
    from report import wls_slope
    M = D[D.block.isin(["B1", "B7"]) & (D.variant == "main") & ~D.think]
    out = {}
    for name, x, y in (("ET_minus_G", "ET", "G"), ("ET_minus_PL", "ET", "PL"), ("PL_minus_G", "PL", "G")):
        per = {m: s1_contrast(M, m, x, y, reps) for m in MD.STUDY if m in set(M.model)}
        per = {m: v for m, v in per.items() if v}
        trend = {}
        for fam in ("qwen", "gemma"):
            for term in ("exposure", "uptake", "unexposed"):
                pts = [(math.log(MD.params(m)), v[term]["est"], v[term]["se"]) for m, v in per.items()
                       if MD.family(m) == fam and v[term]["se"] and not math.isnan(v[term]["est"])]
                if len(pts) >= 3: trend[f"{fam}_{term}"] = wls_slope(*zip(*pts))
        out[name] = {"per_model": per, "wls_slope_on_log_total_params": trend}
    return out


# ------------------------------------------------------------------ S2, S3
def s2(D, reps):
    B8 = D[D.block.isin(["B8", "B8N"])]; B1 = D[D.block.isin(["B1", "B2", "B7"]) & (D.variant == "main") & ~D.think]
    out = {}
    for m in sorted(set(B8.model)):
        row = {"model": m, "size": MD.label(m)}
        for nm, arm, base in (("ET_minus_G", "ET", "G"), ("ET_minus_PL", "ET", "PL")):
            d, k = ab.per_task(B8, m, arm, base_arm=base)
            if len(d): row[nm] = {**ab.boot(d, reps), "n_seeds": k}
            d1, _ = ab.per_task(B1, m, arm, base_arm=base)
            if len(d1): row[nm + "_main_tasks"] = ab.boot(d1, reps)
        row["replicates_on_post_release_tasks"] = bool(row.get("ET_minus_G", {}).get("ci95", [0])[0] > 0)
        for nm, X in (("post_release", B8), ("main", B1)):
            n_ = X[(X.model == m) & (X.arm == "N")]; decs = set(n_.dec)
            g_ = X[(X.model == m) & (X.arm == "G") & X.dec.isin(decs)]
            if len(n_) and len(g_):
                G0 = float(g_.canonical.mean())
                row[f"arm_N_{nm}"] = {"N": float(n_.canonical.mean()), "G_same_decodings": G0,
                                      "memorisation_flag": (float(n_.canonical.mean()) > 0.5 * G0) if G0 >= ab.G_FLOOR else None}
        out[m] = row
    return out


def s3(D, reps):
    import pandas as pd
    B9 = D[D.block == "B9"]; B1 = D[(D.block == "B1") & (D.variant == "main") & ~D.think]; out = {}
    for m in sorted(set(B9.model)):
        sh_, k = ab.per_task(B9, m, "SET", base_arm="SG")
        if not len(sh_): continue
        decs = set(B9[B9.model == m].dec)
        main, _ = ab.per_task(B1, m, "ET", decs=lambda x: x in decs)
        both = pd.concat([sh_.rename("shell"), main.rename("main")], axis=1, join="inner")
        out[m] = {"SET_minus_SG": {**ab.boot(sh_, reps), "n_seeds": k}, "ET_minus_G_same_seeds": ab.boot(main, reps) if len(main) else None,
                  "shell_minus_main_gain": ab.boot(both.shell - both.main, reps) if len(both) else None}
        out[m]["robust_to_harness"] = out[m]["SET_minus_SG"]["ci95"][0] > 0
    return out


def s4_tier1(D):
    F = D[D.tier1.notna()]
    tab = F.groupby(["block", "model", "arm", "tier1"]).size().unstack(fill_value=0)
    share = tab.div(tab.sum(1), axis=0).round(4)
    J = lambda df: json.loads(df.reset_index().to_json(orient="records"))
    return {"counts": J(tab), "shares": J(share), "n_failures": int(len(F))}


def main_analysis(a):
    D = load(a.results, a.graphs); os.makedirs(a.out, exist_ok=True)
    R = {"note": "secondary analyses S1-S4 (DESIGN 6.6); not part of the H1-H4 claims", "n_episodes": int(len(D)),
         "S1_exposure_uptake": s1(D, a.reps), "S2_post_release": s2(D, a.reps), "S3_shell_harness": s3(D, a.reps), "S4_tier1": s4_tier1(D)}
    json.dump(R, open(os.path.join(a.out, "secondary_analysis.json"), "w"), indent=1, default=ab.jsonable)
    print("wrote", os.path.join(a.out, "secondary_analysis.json"))
    return R


# ------------------------------------------------------------------ S4 Tier 2 sheets
NEUTRAL = [f"tool_{c}" for c in "ABCDEFGHJK"]


def blind(messages, rng):
    """trace -> text with every tool name (and the shell's structural commands) replaced by a per-episode neutral label"""
    names = sorted({c["function"]["name"] for m in messages for c in (m.get("tool_calls") or []) if c["function"]["name"] != "submit"}
                   | {"semsearch", "semantic_search", "find_entity", "graph_neighbors", "grep", "read_file", "list_dir", "bash"})
    lab = dict(zip(names, rng.sample(NEUTRAL, len(names))))
    sub = lambda t: re.sub(r"\b(" + "|".join(map(re.escape, sorted(lab, key=len, reverse=True))) + r")\b", lambda m: lab[m.group(1)], t or "")
    out = []
    for m in messages[2:]:   # system prompt and issue are shown separately
        if m["role"] == "assistant":
            if m.get("content"): out.append("AGENT: " + sub(m["content"]))
            for c in m.get("tool_calls") or []: out.append(f"CALL {sub(c['function']['name'])} {sub(c['function'].get('arguments', ''))}")
        elif m["role"] == "tool": out.append("OUTPUT:\n" + sub(m["content"]))
        else: out.append("HARNESS: " + m["content"])
    return "\n".join(out)


SHEET = ["item", "issue", "gold_targets", "tier1", "trace", "code", "note"]


def sheets(a, models=("qwen3-4b", "qwen3-32b-fp8"), arms=("G", "ET", "PL"), per=50):
    D = load(a.results, a.graphs)
    P = D[D.block.isin(["B1", "B7"]) & (D.dec == SEED1) & (D.variant == "main") & ~D.think & D.tier1.isin([TIER1[3], TIER1[6]])]
    rng = random.Random(0); picked = []
    for m in models:
        for arm in arms:
            pool = sorted(P[(P.model == m) & (P.arm == arm)].task); picked += [(m, arm, t) for t in rng.sample(pool, min(per, len(pool)))]
    rng.shuffle(picked)
    traces, issues = {}, {}
    for m, arm, t in picked:
        rd = P[(P.model == m) & (P.arm == arm) & (P.task == t)].run_dir.iloc[0]
        if rd not in traces:
            traces[rd] = {(x["instance_id"], x["arm"]): x["messages"] for x in map(json.loads, open(os.path.join(rd, "traces.jsonl")))}
    os.makedirs(a.out, exist_ok=True); rows, key = [], []
    for n, (m, arm, t) in enumerate(picked):
        row = P[(P.model == m) & (P.arm == arm) & (P.task == t)].iloc[0]; msgs = traces[row.run_dir][(t, arm)]
        res = next(x for x in map(json.loads, open(os.path.join(row.run_dir, "results.jsonl"))) if x["instance_id"] == t and x["arm"] == arm)
        item = f"F{n + 1:03d}"
        rows.append({"item": item, "issue": msgs[1]["content"], "gold_targets": "; ".join(g for g in res["gold"] if ":" in g),
                     "tier1": row.tier1, "trace": blind(msgs, random.Random(f"{item}")), "code": "", "note": ""})
        key.append({"item": item, "model": m, "arm": arm, "task": t, "run_dir": row.run_dir})
    for who in ("A", "B"):
        with open(os.path.join(a.out, f"sheet_{who}.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, SHEET); w.writeheader(); w.writerows(rows)
    with open(os.path.join(a.out, "key.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(key[0]) if key else ["item"]); w.writeheader(); w.writerows(key)
    print(f"{len(rows)} items -> {a.out} (sheet_A.csv, sheet_B.csv, key.csv; codes: {S_CODES + U_CODES})")


def kappa_cmd(a):
    from label_audit import kappa
    key = {r["item"]: r for r in csv.DictReader(open(a.key))}
    A = {r["item"]: r["code"].strip() for r in csv.DictReader(open(a.a))}; B = {r["item"]: r["code"].strip() for r in csv.DictReader(open(a.b))}
    tier = {r["item"]: r["tier1"] for r in csv.DictReader(open(a.a))}
    bad = [i for i in key if A.get(i) not in S_CODES + U_CODES or B.get(i) not in S_CODES + U_CODES]
    if bad: raise SystemExit(f"{len(bad)} items without a valid code in both sheets, e.g. {bad[:5]}")
    out = {"n_items": len(key)}
    for fam, codes, t in (("S", S_CODES, TIER1[3]), ("U", U_CODES, TIER1[6])):
        it = [i for i in key if tier[i] == t]
        out[f"kappa_{fam}"] = kappa([A[i] for i in it], [B[i] for i in it]) if it else None
        out[f"n_{fam}"] = len(it); out[f"agreement_{fam}"] = sum(A[i] == B[i] for i in it) / len(it) if it else None
    json.dump(out, open(a.out, "w"), indent=1); print(json.dumps(out, indent=1))
    return out


# ------------------------------------------------------------------ selftest
def selftest():
    import tempfile, types
    # S1 identity is exact
    for p, a_, b, p0, a0, b0 in ((.6, .5, .1, .3, .4, .05), (.9, .2, 0, .1, .9, .3)):
        d = decompose(p, a_, b, p0, a0, b0)
        assert abs(sum(d.values()) - ((b + p * (a_ - b)) - (b0 + p0 * (a0 - b0)))) < 1e-12, d
    # Tier 1 rules, in order
    base = {"gold": ["a.py:f", "a.py:g"], "gold_revealed": ["a.py:f", "a.py:g"], "submitted": ["a.py:h"], "steps": []}
    def T(**k):
        r = {**base, **k}; rep = k.get("rep") if "rep" in k else [str(x) for x in r["submitted"] or []]
        return tier1(r, rep, k.get("valid", [True] * max(len(rep), 1)), True)
    assert T(steps=[{"error": "overflow"}]) == TIER1[0]
    assert T(submitted=None, rep=[]) == TIER1[1]
    assert T(valid=[False]) == TIER1[2]
    assert T(gold_revealed=["a.py:f"]) == TIER1[3]
    assert T(submitted=[f"a.py:x{i}" for i in range(10)] + ["a.py:f", "a.py:g"]) == TIER1[4]
    assert T(submitted=["a.py:f"]) == TIER1[5]
    assert T(submitted=["a.py:h"]) == TIER1[6]
    # end to end on synthetic results: B1/B7 rows with planted exposure effects; sheets and kappa
    root = tempfile.mkdtemp(); rng = random.Random(1)
    def write(block, tag, arm, p_exp, p_up):
        d = os.path.join(root, block, tag, SEED1); os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "results.jsonl"), "a") as f, open(os.path.join(d, "traces.jsonl"), "a") as tf:
            for k in range(60):
                ex = rng.random() < p_exp; ok = ex and rng.random() < p_up
                r = {"instance_id": f"o__r-{k}", "arm": arm, "gold": ["a.py:f"], "gold_revealed": ["a.py:f"] if ex else [],
                     "submitted": ["a.py:f"] if ok else ["a.py:z"], "steps": [{"tool": "grep"}], "func_acc10": float(ok), "n_steps": 1}
                f.write(json.dumps(r) + "\n")
                tf.write(json.dumps({"instance_id": r["instance_id"], "arm": arm, "messages": [
                    {"role": "system", "content": "s"}, {"role": "user", "content": "Issue:\nbug in f"},
                    {"role": "assistant", "content": "use find_entity", "tool_calls": [{"function": {"name": "find_entity", "arguments": "{\"name\": \"f\"}"}}]},
                    {"role": "tool", "content": "a.py:f  def f():"}]}) + "\n")
    for tag in ("qwen3-4b", "qwen3-32b-fp8"):
        write("B1", tag, "G", .3, .5); write("B1", tag, "ET", .8, .5); write("B7", tag, "PL", .3, .5)
    D = load(root, None)
    c = s1_contrast(D[D.model == "qwen3-4b"], "qwen3-4b", "ET", "G", 300)
    assert c["exposure"]["est"] > 0.1 and abs(c["uptake"]["est"]) < 0.2, c
    for tag in ("qwen3-4b",):   # B8 / B8N / B9 rows so that S2 and S3 run end to end
        write("B8", tag, "G", .3, .5); write("B8", tag, "ET", .8, .5); write("B8", tag, "PL", .3, .5); write("B8N", tag, "N", .0, .5)
        write("B9", tag, "SG", .3, .5); write("B9", tag, "SET", .8, .5); write("B2", tag, "N", .0, .5)
    out = tempfile.mkdtemp(); args = types.SimpleNamespace(results=root, graphs=None, out=out, reps=200)
    R = main_analysis(args)
    assert R["S1_exposure_uptake"]["ET_minus_G"]["per_model"]["qwen3-4b"]["exposure"]["est"] > 0.1
    assert R["S2_post_release"]["qwen3-4b"]["ET_minus_G"]["delta"] > 0 and "arm_N_post_release" in R["S2_post_release"]["qwen3-4b"]
    assert R["S3_shell_harness"]["qwen3-4b"]["SET_minus_SG"]["delta"] > 0 and R["S4_tier1"]["n_failures"] > 0
    sheets(args, per=5)
    A = list(csv.DictReader(open(os.path.join(out, "sheet_A.csv"))))
    assert A and all("find_entity" not in r["trace"] and "qwen" not in r["trace"] for r in A), A[0]["trace"]
    assert {r["tier1"] for r in A} <= {TIER1[3], TIER1[6]}
    for who in ("A", "B"):
        rows = list(csv.DictReader(open(os.path.join(out, f"sheet_{who}.csv"))))
        for r in rows: r["code"] = "S-VOCAB" if r["tier1"] == TIER1[3] else ("U-SKIM" if who == "A" or int(r["item"][1:]) % 2 else "U-ROLE")
        with open(os.path.join(out, f"sheet_{who}.csv"), "w", newline="") as f: w = csv.DictWriter(f, SHEET); w.writeheader(); w.writerows(rows)
    k = kappa_cmd(types.SimpleNamespace(key=os.path.join(out, "key.csv"), a=os.path.join(out, "sheet_A.csv"), b=os.path.join(out, "sheet_B.csv"),
                                       out=os.path.join(out, "kappa.json")))
    assert (k["kappa_S"] is None or k["kappa_S"] == 1.0) and (k["agreement_U"] is None or k["agreement_U"] < 1), k
    print("analysis_secondary selftest OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("main"); p.add_argument("--results", required=True); p.add_argument("--graphs"); p.add_argument("--out", required=True)
    p.add_argument("--reps", type=int, default=10000)
    p = sp.add_parser("sheets"); p.add_argument("--results", required=True); p.add_argument("--graphs"); p.add_argument("--out", required=True)
    p = sp.add_parser("kappa"); [p.add_argument(f"--{k}", required=True) for k in ("key", "a", "b", "out")]
    sp.add_parser("selftest")
    a = ap.parse_args()
    {"main": main_analysis, "sheets": sheets, "kappa": kappa_cmd, "selftest": lambda _: selftest()}[a.cmd](a)

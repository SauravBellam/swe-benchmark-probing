"""Revision analyses (CPU), from the compact episode tables in results/paperA (no raw traces needed).
All of these are outside the pre-specified Holm families: file Acc@5 is a pre-specified secondary metric (DESIGN 6.2); the
rest is exploratory and is labelled so in the paper.
  A  file      H1 (E/T/ET vs G), H2 (Qwen small - 32B, Gemma replication) and H4 (ET vs PL) on file Acc@5
  B  ete       ET - E (what the graph tools add on top of the embedding index), canonical Acc@10 and file Acc@5
  C  xvendor   block M's ET (MI350X, seeds 1-3) vs B1's ET (RTX PRO 6000, same seeds): equivalence within X2's +-0.03 margin
               (90% CI), strict Acc@10 and file Acc@5. Hardware and software stack differ together (ROCm vs CUDA builds).
  D  localize  activation patching: real restored fraction of single-layer residual patches by position group and depth
               quartile (no sums across layers); the clean preference for the gold token
  F  stepcap   per model and arm: no-submit rate and the share of no-submit episodes that hit the 30-step cap
  python analysis_revision.py all --part1 results/paperA/part1_B1-B7/behaviour/episodes.csv.gz \
      --part2 results/paperA/part2_mi350 --out results/paperA/revision [--reps 10000]
  python analysis_revision.py capsens --part1 EPISODES.csv.gz --f1 WORK --out capsens.json   (after block F1)
  python analysis_revision.py overflow --raw RESULTS_ROOT --blocks B1,B7 --out DIR       (episode endings, overflow relabelled)
  python analysis_revision.py --selftest"""
import argparse, glob, gzip, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import models as MD
from analysis_behaviour import per_task, boot, holm, jsonable

GROUPS = ["gold_line", "gold_in_call", "other_lines", "issue", "final", "other"]   # patching.py position groups
SMALL = {"qwen": (["qwen3-1.7b", "qwen3-4b"], "qwen3-32b-fp8"), "gemma": (["gemma-e2b", "gemma-e4b"], "gemma-12b")}
SEEDS13 = lambda d: d in ("t07_seed1", "t07_seed2", "t07_seed3")


def part1(path):
    import pandas as pd
    D = pd.read_csv(path)
    return D[(D.variant == "main") & ~D.think.astype(bool)]


def holm_flag(tests):
    for t, adj in zip(tests, holm([t["p_signflip"] for t in tests])):
        t["p_holm"] = adj; t["ci_above_0"] = t["ci95"][0] > 0
    return tests


def file_level(D, reps):
    """A: H1 / H2 / H4 on file Acc@5 (secondary metric; Holm within each family as in the pre-specified tests)"""
    B1, B17 = D[D.block == "B1"], D[D.block.isin(["B1", "B7"])]
    study = [m for m in MD.STUDY if m in set(B1.model)]
    h1 = holm_flag([{"model": m, "arm": arm, **boot(per_task(B1, m, arm, "file5")[0], reps)} for m in study for arm in ("E", "T", "ET")])
    h2 = {}
    for fam, (small, large) in SMALL.items():
        g = {m: per_task(B1, m, "ET", "file5")[0] for m in small + [large]}
        if all(len(v) for v in g.values()):
            h2[fam] = {"contrast": f"mean({', '.join(small)}) - {large}", **boot((sum(g[m] for m in small) / len(small) - g[large]).dropna(), reps, one_sided_lower=True),
                       "gain": {m: float(v.mean()) for m, v in g.items()}}
    h4 = holm_flag([{"model": m, **boot(per_task(B17, m, "ET", "file5", base_arm="PL")[0], reps)} for m in study])
    return {"metric": "file Acc@5 (pre-specified secondary)", "H1": h1, "H2": h2, "H4_ET_minus_PL": h4}


def ete(D, reps):
    """B: ET - E per model (what the graph tools add on top of embeddings); Holm over the 9 models within each metric"""
    B1 = D[D.block == "B1"]; study = [m for m in MD.STUDY if m in set(B1.model)]
    return {metric: holm_flag([{"model": m, **boot(per_task(B1, m, "ET", metric, base_arm="E")[0], reps)} for m in study])
            for metric in ("canonical", "file5")}


def xvendor(D, M, reps, margin=0.03):
    """C: per task, mean over seeds 1-3 of ET on the MI350X (block M) minus ET on the RTX PRO 6000 (B1); TOST via the 90% CI"""
    import pandas as pd
    B1 = D[(D.block == "B1") & (D.arm == "ET") & D.dec.map(SEEDS13)]
    out = {}
    for metric, mcol in (("strict", "func_acc10"), ("file5", "file_acc5")):
        rows = []
        for m in sorted(set(M.model)):
            a = M[(M.model == m) & (M.arm == "ET")].set_index(["instance_id", "seed"])[mcol].rename("a")
            b = B1[B1.model == m].set_index(["task", "dec"])[metric].rename("b"); b.index.names = ["instance_id", "seed"]
            j = pd.concat([a, b], axis=1, join="inner").dropna()
            if j.empty: continue
            r = {"model": m, "n_pairs": len(j), **boot((j.a - j.b).groupby(level=0).mean(), reps, ci90=True)}
            r["equivalent"] = -margin < r["ci90"][0] and r["ci90"][1] < margin
            rows.append(r)
        out[metric] = rows
    out["note"] = f"exploratory, not the pre-specified X2 check (A100, Qwen3-4B, G and ET, seeds 1-2); margin +-{margin} from DESIGN 12"
    return out


def localize(paths):
    """D: real patching only (each patch is one layer); median restored fraction by position group x depth quartile"""
    import numpy as np
    out = {}
    for p in paths:
        R = [json.loads(l) for l in gzip.open(p, "rt")]
        if not R: continue
        R = [r for r in R if r["m_clean"] - r["m_corr"] > 1]; nL = len(R[0]["atp_resid"])
        cells = {}
        for r in R:
            for x in r["real"]:
                if x["comp"][0] == "resid" and x["restored"] is not None:
                    q = min(int(4 * x["comp"][1] / nL), 3)
                    cells.setdefault(GROUPS[x["comp"][2]], {}).setdefault(q, []).append(x["restored"])
        allR = [json.loads(l) for l in gzip.open(p, "rt")]
        out[allR[0]["model"]] = {"n_tasks_gap_gt_1": len(R), "layers": nL,
                                 "clean_prefers_gold": float(np.mean([r["m_clean"] > 0 for r in allR])),
                                 "resid_restored_median": {g: {f"Q{q + 1}": {"median": float(np.median(v)), "n": len(v)} for q, v in sorted(d.items())}
                                                           for g, d in cells.items()}}
    return out


def stepcap(D):
    """F: no-submit and step-cap rates per model and arm (B1)"""
    B1 = D[D.block == "B1"]; out = {}
    for (m, arm), x in B1.groupby(["model", "arm"]):
        ns = x.no_submit.astype(bool)
        out.setdefault(m, {})[arm] = {"no_submit": float(ns.mean()), "step_cap_given_no_submit": float(x[ns].step_cap.astype(bool).mean()) if ns.any() else 0.0}
    return out


def capsens(D, f1_root, reps):
    """F (GPU part): Gemma 4 12B with a 60-step cap (block F1, seeds 1-2) vs B1's 30 steps (same seeds); no-submit rate and
    the ET - G gain on strict Acc@10 and file Acc@5. Different hardware from B1 if F1 runs elsewhere: the gain is
    compared within each platform."""
    import pandas as pd
    rows = []
    for p in glob.glob(os.path.join(f1_root, "F1", "gemma-12b", "*", "results.jsonl")):
        dec = p.split(os.sep)[-2]
        for r in map(json.loads, open(p)):
            if r.get("error"): continue
            rows.append({"block": "F1", "model": "gemma-12b", "dec": dec, "arm": r["arm"], "task": r["instance_id"],
                         "strict": r.get("func_acc10"), "file5": r.get("file_acc5"), "no_submit": r.get("submitted") is None,
                         "steps": r.get("n_steps")})
    F = pd.DataFrame(rows)
    if F.empty: return {"error": f"no F1 results under {f1_root}"}
    B = D[(D.block == "B1") & (D.model == "gemma-12b") & D.dec.isin(set(F.dec))]
    out = {}
    for name, X in (("cap30_B1", B), ("cap60_F1", F)):
        out[name] = {"no_submit": {arm: float(x.no_submit.astype(bool).mean()) for arm, x in X.groupby("arm")},
                     **{f"ET_minus_G_{m}": boot(per_task(X, "gemma-12b", "ET", m, decs=lambda d: True)[0], reps) for m in ("strict", "file5")}}
    return out


OVERFLOW_TOKENS = 28000   # the HTTP 400 endings are bimodal: 30,000+ tokens, or under 1,500 (nothing in between)


def ending(r):
    """one results row -> exactly one of submitted / overflow / other_400 / step_cap / other_no_submit. vLLM returns a bare
    HTTP 400 at the context limit, which the frozen detector's regex does not match, so overflow is read from the last error
    and the token count. An episode that overflows on its last allowed step is an overflow, not a step-cap hit."""
    if r.get("submitted") is not None: return "submitted"
    errs = [str(s.get("error")) for s in (r.get("steps") or []) if s.get("error")]
    tok = r.get("tokens"); tok = sum(tok.values()) if isinstance(tok, dict) else (tok or 0)
    if errs and "400" in errs[-1]: return "overflow" if tok >= OVERFLOW_TOKENS else "other_400"
    return "step_cap" if (r.get("n_steps") or 0) >= r.get("_cap", 30) else "other_no_submit"


def endings(root, blocks=("B1",)):
    """raw results.jsonl -> (block, model, arm) -> ending counts"""
    import collections
    out = collections.defaultdict(collections.Counter)
    for b in blocks:
        for p in glob.glob(os.path.join(root, b, "*", "*", "results.jsonl")):
            m = p.split(os.sep)[-3]
            for r in map(json.loads, open(p)):
                if b == "F1": r["_cap"] = 60
                out[(b, m, r["arm"])]["error_row" if r.get("error") else ending(r)] += 1
    return out


def overflow_cmd(a):
    """relabelled format-failure table (replaces the always-zero overflow column of behaviour_tables.md)"""
    os.makedirs(a.out, exist_ok=True); E = endings(a.raw, a.blocks.split(","))
    cols = ["submitted", "step_cap", "overflow", "other_400", "other_no_submit", "error_row"]
    rows = [{"block": k[0], "model": k[1], "arm": k[2], "n": sum(c.values()), **{x: c[x] for x in cols}} for k, c in sorted(E.items())]
    agg = {}
    for r in rows:
        d = agg.setdefault((r["block"], r["model"]), {"n": 0, **{x: 0 for x in cols}})
        for x in ["n"] + cols: d[x] += r[x]
    hdr = "| block | model | n | " + " | ".join(cols) + " |"; sep = "|---" * (len(cols) + 3) + "|"
    md = ["# Episode endings, relabelled (one ending per episode; from raw results.jsonl)", "",
          f"Overflow = last step failed with vLLM's bare HTTP 400 and the episode had used at least {OVERFLOW_TOKENS:,} tokens. Every such episode is a no-submit and is scored as a failure.", "",
          "## Per model", hdr, sep] + [f"| {k[0]} | {k[1]} | {d['n']} | " + " | ".join(str(d[x]) for x in cols) + " |" for k, d in sorted(agg.items())] + \
         ["", "## Per model and arm", hdr.replace("model |", "model / arm |"), sep] + [f"| {r['block']} | {r['model']} / {r['arm']} | {r['n']} | " + " | ".join(str(r[x]) for x in cols) + " |" for r in rows]
    open(os.path.join(a.out, "episode_endings.md"), "w").write("\n".join(md) + "\n")
    json.dump(rows, open(os.path.join(a.out, "episode_endings.json"), "w"), indent=1); print("\n".join(md[:len(agg) + 7]))


def table(tests, key="model"):
    return "\n".join([f"| {key} | delta | 95% CI | Holm p |", "|---|---|---|---|"] +
                     [f"| {t[key]}{' ' + t['arm'] if 'arm' in t else ''} | {t['delta']:+.3f} | [{t['ci95'][0]:+.3f}, {t['ci95'][1]:+.3f}] | {t['p_holm']:.3g} |" for t in tests])


def run_all(a):
    import pandas as pd
    os.makedirs(a.out, exist_ok=True)
    D = part1(a.part1); M = pd.read_csv(os.path.join(a.part2, "episodes_M.csv.gz"))
    R = {"A_file_level": file_level(D, a.reps), "B_ET_minus_E": ete(D, a.reps), "C_cross_vendor": xvendor(D, M, a.reps),
         "D_localize": localize(sorted(glob.glob(os.path.join(a.part2, "patching", "full_Qwen3-*.jsonl.gz")))), "F_stepcap": stepcap(D)}
    json.dump(R, open(os.path.join(a.out, "revision.json"), "w"), indent=1, default=jsonable)
    A = R["A_file_level"]; md = ["# Revision analyses (generated by code/analysis_revision.py)", "",
          "## A. File Acc@5 (pre-specified secondary metric)", "", "### H1 (tool arm − G)", table(A["H1"]), "",
          "### H2 (one-sided lower bound)"] + [f"- {f}: {h['contrast']} = {h['delta']:+.3f}, 95% CI [{h['ci95'][0]:+.3f}, {h['ci95'][1]:+.3f}], one-sided lower {h['lower95_one_sided']:+.3f}" for f, h in A["H2"].items()] + \
         ["", "### H4 (ET − PL)", table(A["H4_ET_minus_PL"]), "", "## B. ET − E (graph tools on top of embeddings)"] + \
         sum([["", f"### {k}", table(v)] for k, v in R["B_ET_minus_E"].items()], []) + \
         ["", "## C. Cross-vendor (MI350X block M ET − RTX PRO 6000 B1 ET, seeds 1–3; exploratory)", ""] + \
         sum([[f"### {k}", "| model | delta | 90% CI | within ±0.03 |", "|---|---|---|---|"] +
              [f"| {r['model']} | {r['delta']:+.4f} | [{r['ci90'][0]:+.4f}, {r['ci90'][1]:+.4f}] | {r['equivalent']} |" for r in v] + [""]
              for k, v in R["C_cross_vendor"].items() if k != "note"], []) + \
         ["## D. Patching, single-layer real patches (median restored fraction)", ""] + \
         [f"- {m}: clean prefers gold {d['clean_prefers_gold']:.3f}; " + "; ".join(f"{g} " + ", ".join(f"{q} {c['median']:.2f} (n={c['n']})" for q, c in qs.items())
                                                                              for g, qs in d["resid_restored_median"].items() if g in ("gold_line", "final")) for m, d in R["D_localize"].items()] + \
         ["", "## F. No-submit and step cap (B1)", "", "| model | arm | no-submit | step cap among no-submit |", "|---|---|---|---|"] + \
         [f"| {m} | {arm} | {v['no_submit']:.3f} | {v['step_cap_given_no_submit']:.3f} |" for m, d in R["F_stepcap"].items() for arm, v in d.items()]
    open(os.path.join(a.out, "revision.md"), "w").write("\n".join(md) + "\n"); print("\n".join(md))


def selftest():
    """synthetic episodes: a planted ET - E gain of +0.2 for one model and 0 for another; a cross-vendor copy is equivalent"""
    import numpy as np, pandas as pd, tempfile
    rng = np.random.default_rng(0); rows = []
    for m, gain in (("qwen3-4b", 0.2), ("qwen3-32b-fp8", 0.0)):
        for t in range(200):
            p = rng.uniform(0.2, 0.6)
            for s in range(1, 6):
                for arm, pa in (("G", p), ("E", p), ("ET", min(p + gain, 1)), ("T", p)):
                    rows.append({"block": "B1", "model": m, "dec": f"t07_seed{s}", "variant": "main", "think": False, "arm": arm, "task": f"t{t}",
                                 "canonical": float(rng.random() < pa), "strict": float(rng.random() < pa), "file5": float(rng.random() < pa),
                                 "no_submit": False, "step_cap": False})
    D = pd.DataFrame(rows)
    r = {x["model"]: x for x in ete(D, 2000)["canonical"]}
    assert r["qwen3-4b"]["ci95"][0] > 0.1 and r["qwen3-32b-fp8"]["ci95"][0] < 0 < r["qwen3-32b-fp8"]["ci95"][1], r
    E = D[(D.arm == "ET") & D.dec.map(SEEDS13)].rename(columns={"task": "instance_id", "dec": "seed", "strict": "func_acc10", "file5": "file_acc5"})
    x = xvendor(D, E, 2000)
    assert all(v["equivalent"] and abs(v["delta"]) < 1e-12 for v in x["strict"]), x["strict"]
    base = {"steps": [{"error": "HTTP Error 400: Bad Request"}], "n_steps": 30, "submitted": None}
    assert ending({**base, "tokens": 32000}) == "overflow" and ending({**base, "tokens": 1200}) == "other_400"   # the cap does not hide an overflow
    assert ending({"steps": [], "n_steps": 30, "submitted": None}) == "step_cap" and ending({"steps": [], "submitted": ["a"]}) == "submitted"
    print("revision selftest OK")


if __name__ == "__main__":
    if "--selftest" in sys.argv: selftest(); sys.exit()
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["all", "capsens", "overflow"]); ap.add_argument("--part1"); ap.add_argument("--raw", help="overflow: results root with raw results.jsonl"); ap.add_argument("--blocks", default="B1")
    ap.add_argument("--part2"); ap.add_argument("--f1", help="capsens: work dir holding results/F1"); ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=10000)
    a = ap.parse_args()
    if a.cmd == "all": run_all(a)
    elif a.cmd == "overflow": overflow_cmd(a)
    else:
        R = capsens(part1(a.part1), os.path.join(a.f1, "results"), a.reps); os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump(R, open(a.out, "w"), indent=1, default=jsonable); print(json.dumps(R, indent=1, default=jsonable))

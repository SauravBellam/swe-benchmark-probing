"""End-to-end CPU test of graphrep with a real model on real trajectories (the smoke run's, development tasks):
extract -> analyze (tiny: estimands may report 'too few') -> qa-build -> qa-run (DAS, heads) -> stats -> navigate -> stats.
Checks the mechanics, not effects: states are finite and aligned to entity mentions, every self-swap / no-op patch leaves
the answer unchanged, the full swap moves it, and every output file has its fields.
  python test/paperB_cpu.py WORK OUT_DIR [--model qwen3-0.6b]"""
import argparse, glob, json, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.join(HERE, "..")
sys.path.insert(0, CODE)
import models as MD


def run(*args):
    r = subprocess.run([sys.executable, "graphrep.py", *args], capture_output=True, text=True, cwd=CODE)
    tail = "\n".join(l for l in (r.stdout + r.stderr).splitlines() if "Warning" not in l)[-1200:]
    print(f"$ graphrep.py {args[0]} ...\n{tail}\n", flush=True)
    if r.returncode: raise SystemExit(f"FAILED: {args[0]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("work"); ap.add_argument("out"); ap.add_argument("--model", default="qwen3-0.6b")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); o = lambda x: os.path.join(a.out, x); hf = MD.hf_id(a.model)
    src = [p for b in ("B1", "B7") for p in glob.glob(os.path.join(a.work, "smoke", "results", b, a.model, "t07_seed1"))]
    if not src: raise SystemExit("no smoke trajectories for this model under WORK/smoke/results")
    with open(o("traces.jsonl"), "w") as ft, open(o("results.jsonl"), "w") as fr:
        for d in src: ft.write(open(os.path.join(d, "traces.jsonl")).read()); fr.write(open(os.path.join(d, "results.jsonl")).read())
    G = os.path.join(a.work, "graphs")
    run("extract", "--model", hf, "--traces", o("traces.jsonl"), "--results", o("results.jsonl"), "--graphs", G, "--n", "100",
        "--device", "cpu", "--max-tok", "16000", "--out", o("E.npz"))
    import numpy as np
    z = np.load(o("E.npz"), allow_pickle=True); M = json.loads(str(z["meta"]))
    assert M["trajs"], f"no trajectory kept: {M['check']}"
    for x, t in zip(z["XE"], M["trajs"]):
        assert x.shape[0] == len(t["ents"]) and x.shape[1] == 7 and np.isfinite(x.astype("float32")).all()
        assert len(t["co_msg"]) == len(t["ents"]) and all(p < t["n_tok"] for p in t["last_pos"])
    print("extract OK:", M["check"], "entities per trajectory", [len(t["ents"]) for t in M["trajs"]], "shown edges", [len(t["shown"]) for t in M["trajs"]])
    run("analyze", "--inputs", o("E.npz"), "--graphs", G, "--out", o("A.json"), "--subspaces", o("S.npz"), "--reps", "2", "--perms", "2", "--core", "--struct-epochs", "50")
    A = next(iter(json.load(open(o("A.json"))).values()))
    assert all(k in A for k in ("G1_true_unseen", "G2_shown_graph", "G3_placebo_shown_given_true", "G4_structural_distance", "G5_first_mention_true_unseen"))
    import pandas as pd
    df = pd.read_parquet(os.path.join(a.work, "data", "verified.parquet")); df = df[df.instance_id.isin({t["instance_id"] for t in M["trajs"]})]
    df.to_parquet(o("tasks.parquet"))
    run("qa-build", "--data", o("tasks.parquet"), "--repos", os.path.join(a.work, "repos"), "--graphs", G, "--out", o("qa.jsonl"), "--items", "16")
    run("qa-run", "--model", hf, "--items", o("qa.jsonl"), "--out", o("QR.json"), "--device", "cpu", "--das", "--das-ranks", "1", "--das-epochs", "1",
        "--heads", "--head-items", "1", "--head-k", "1", "--head-random-draws", "1", "--max-head-params", "1e9", "--eval-train")
    run("stats", "--qa", o("QR.json"), "--out", o("QS.json"), "--boot", "50")
    QR, QS = json.load(open(o("QR.json"))), json.load(open(o("QS.json")))
    assert QR["interchange"], f"no interchange rows: {QR['counts']}"
    assert QS["zero_check_max_abs"] is not None and QS["zero_check_max_abs"] < 1e-3, f"self-swap changed the answer: {QS['zero_check_max_abs']}"
    moved = max(abs(r["y"][c] - r["clean"]) for r in QR["interchange"] for c in r["y"] if c.startswith("full@"))
    assert moved > 1e-3, "the full swap never moved the answer: the patch is not applied"
    assert "heads" in QR and QR["heads"]["importance_top20"], "head scan missing"
    print("qa-run OK: clean", QR["clean"], "full-swap max movement", round(moved, 3), "das failures", {k: v for k, v in QR["counts"].items() if k.startswith("das")})
    if os.path.exists(o("S.npz")):
        run("navigate", "--model", hf, "--traces", o("traces.jsonl"), "--results", o("results.jsonl"), "--graphs", G, "--subspaces", o("S.npz"),
            "--units", "3", "--device", "cpu", "--max-tok", "16000", "--out", o("NAV.json"))
        run("stats", "--nav", o("NAV.json"), "--out", o("NS.json"), "--boot", "50")
        N, NS = json.load(open(o("NAV.json"))), json.load(open(o("NS.json")))
        if N["units"]: assert NS["zero_check_max_abs"] < 1e-3, f"no-op patch changed the log-probability: {NS['zero_check_max_abs']}"
        print("navigate OK:", len(N["units"]), "units of", N["n_candidates"], "candidates", N["counts"])
    else: print("navigate skipped: too few pairs in the smoke trajectories to fit a structural subspace")
    print("Paper B CPU end-to-end OK")

"""End-to-end CPU test of PR5 and PR6 with a real model on real trajectories: P1 extraction -> perturbations ->
perturbed extractions -> PR5 analysis; PR6 patching on a few source calls -> PR6 statistics. Code graphs are not
available locally, so stand-in graphs are built from the ids and paths printed in the trajectories' tool outputs (the
instance uses the real precomputed graphs).
  python test/causal_cpu.py MODEL TRACES RESULTS OUT_DIR [--n 12] [--units 3]"""
import argparse, collections, gzip, json, os, pickle, re, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.join(HERE, "..")
sys.path.insert(0, CODE)
import tooldag_probe as tp


def fake_graphs(traces, out):
    os.makedirs(out, exist_ok=True); nodes = collections.defaultdict(dict)
    for t in map(json.loads, open(traces)):
        for m in t["messages"]:
            if m["role"] != "tool": continue
            for x in re.findall(r"[\w./\-]+\.py(?::[\w.]+)?", m.get("content") or ""):
                p, _, q = x.partition(":"); nodes[t["instance_id"]][p] = ("file", p.split("/")[-1], p, 1, 9)
                if q: nodes[t["instance_id"]][x] = ("function", q.split(".")[-1], p, 1, 2)
    for iid, nd in nodes.items():
        with open(os.path.join(out, iid + ".pkl.gz"), "wb") as f: f.write(gzip.compress(pickle.dumps((nd, [], {}, {}))))


def run(*args):
    r = subprocess.run([sys.executable, *args], capture_output=True, text=True, cwd=CODE)
    tail = "\n".join(l for l in (r.stdout + r.stderr).splitlines() if "Warning" not in l and "Loading" not in l and "crop" not in l)[-1500:]
    print(f"$ {' '.join(os.path.basename(x) for x in args[:2])} ...\n{tail}\n", flush=True)
    if r.returncode: raise SystemExit("FAILED")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("model"); ap.add_argument("traces"); ap.add_argument("results"); ap.add_argument("out")
    ap.add_argument("--n", type=int, default=12); ap.add_argument("--units", type=int, default=3); ap.add_argument("--max-tok", type=int, default=7000)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); o = lambda x: os.path.join(a.out, x)
    small = o("traces_small.jsonl")              # trajectories short enough for CPU
    with open(small, "w") as f:
        k = 0
        for line in open(a.traces):
            t = json.loads(line); n = len(tp.calls_of(t["messages"])[1])
            if 3 <= n <= 8 and len(line) < 40000: f.write(line); k += 1
            if k >= 4 * a.n: break
    fake_graphs(small, o("graphs"))
    run("tooldag_probe.py", "extract", "--traces", small, "--results", a.results, "--model", a.model, "--n", str(a.n),
        "--device", "cpu", "--max-tok", str(a.max_tok), "--out", o("P1.npz"))
    run("tooldag_causal.py", "perturb", "--npz", o("P1.npz"), "--traces", small, "--graphs", o("graphs"), "--out", o("pr5"))
    for kind in ("value", "struct"):
        run("tooldag_probe.py", "extract", "--traces", o(f"pr5/{kind}.jsonl"), "--results", a.results, "--model", a.model, "--n", "1000",
            "--ids", o("pr5/ids.txt"), "--device", "cpu", "--max-tok", str(a.max_tok), "--out", o(f"P4_{kind}.npz"))
    run("tooldag_causal.py", "pr5", "--clean", o("P1.npz"), "--value", o("P4_value.npz"), "--struct", o("P4_struct.npz"),
        "--units", o("pr5/units.json"), "--out", o("pr5.json"), "--boot", "200")
    run("tooldag_causal.py", "pr6", "--model", a.model, "--npz", o("P1.npz"), "--traces", small, "--results", a.results,
        "--graphs", o("graphs"), "--units", str(a.units), "--device", "cpu", "--max-tok", str(a.max_tok), "--decode-tokens", "48", "--out", o("P5.npz"))
    run("tooldag_causal.py", "pr6stats", "--clean", o("P1.npz"), "--pr6", o("P5.npz"), "--out", o("pr6.json"), "--boot", "200")
    R = json.load(open(o("pr6.json")))
    z = R["Y2"].get("zero_check_depth0_max_abs")
    assert z is not None and z < 1e-3, f"depth-0 patch must be a no-op (same token), got {z}"
    assert "slope" in R["dose_response"], R["dose_response"]
    assert "treatment_effect_vs_clean@.64" in R["Y2"] and abs(R["Y2"]["treatment_effect_vs_clean@.64"]) > 0, R["Y2"]
    for f in (".44", ".64", ".78"):
        assert any(k.startswith(f"struct@{f}_vs_") for k in R["Y2"]), (f, list(R["Y2"]))
    print("causal CPU test OK; depth-0 zero check", z)

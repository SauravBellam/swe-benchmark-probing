"""Synthetic behavioural results with known effects, in the runner's layout, to test analysis_behaviour.py.
Planted: G accuracy rises with size; ET - G gain 0.20 at Qwen3-1.7B / 4B and 0.02 at 32B (H2 supported), Gemma E2B / E4B
0.15 vs 12B 0.02 (replication supported); Qwen3-4B-ET = Qwen3-32B-G (H3 non-inferior, under every prompt); arm N at
0.1 x G except Gemma E2B at 0.8 x G (flagged); B6 adds 200 H3 extension tasks; thinking removes the gain for 14B only; FP8 = BF16; the A100 copy of the
Qwen3-4B runs equals the RTX 5090 runs up to 3% flipped outcomes (equivalent), the shifted copy is 0.10 higher (not).
  python test/synth_behaviour.py OUT_DIR --check"""
import argparse, json, os, random, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
G = {"qwen3-0.6b": .02, "qwen3-1.7b": .05, "qwen3-4b": .30, "qwen3-8b": .25, "qwen3-14b": .32, "qwen3-32b-fp8": .50,
     "qwen3-14b-fp8": .32, "gemma-e2b": .10, "gemma-e4b": .15, "gemma-12b": .30}
GAIN = {"qwen3-0.6b": .05, "qwen3-1.7b": .20, "qwen3-4b": .20, "qwen3-8b": .16, "qwen3-14b": .10, "qwen3-32b-fp8": .02,
        "qwen3-14b-fp8": .10, "gemma-e2b": .15, "gemma-e4b": .15, "gemma-12b": .02}
PRESENCE = 0.02   # planted effect of merely having the tools (placebo arm PL)
N_TASKS, SEEDS, SEEDS2 = 300, [f"t07_seed{s}" for s in range(1, 6)], ["t07_seed1", "t07_seed2"]   # no greedy runs


def write(root, block, tag, run, rows):
    d = os.path.join(root, block, tag, run); os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "results.jsonl"), "w") as f: f.writelines(json.dumps(r) + "\n" for r in rows)


def ep(task, arm, y, bucket):
    return {"instance_id": task, "arm": arm, "bucket": bucket, "gold": ["a.py:f"], "submitted": ["a.py:f"] if y else ["a.py:g"],
            "func_acc10": float(y), "file_acc5": float(y), "func_recall10": float(y), "tokens": 1000, "seconds": 1.0, "n_steps": 5,
            "gold_revealed": ["a.py:f"] if y else [], "steps": [{"step": 0, "tool": "grep"}]}


def make(root, rnd):
    tasks = {f"django__django-{i}": rnd.gauss(0, 1) for i in range(N_TASKS)}
    bk = ["hop0", "hop1", "hop2", "hop3+"]
    p = lambda base, z: min(.97, max(.01, base * (1.5 if z < -.5 else 1.0 if z < .7 else .5)))
    out = {}
    for tag in G:
        block = "B3" if tag == "qwen3-14b-fp8" else "B1"
        for dec in (SEEDS2 if tag == "qwen3-14b-fp8" else SEEDS):
            rows = []
            for n, (t, z) in enumerate(tasks.items()):
                for arm, eff in (("G", 0), ("E", GAIN[tag] * .8), ("T", GAIN[tag] * .7), ("ET", GAIN[tag])):
                    y = rnd.random() < p(G[tag] + eff, z); rows.append(ep(t, arm, y, bk[n % 4])); out[(tag, dec, t, arm)] = y
            write(root, block, tag, dec, rows)
        if tag != "qwen3-14b-fp8":   # placebo tools (B7): G + 0.02 presence effect, no information
            for dec in SEEDS:
                write(root, "B7", tag, dec, [ep(t, "PL", rnd.random() < p(G[tag] + PRESENCE, z), bk[n % 4]) for n, (t, z) in enumerate(tasks.items())])
        if tag != "qwen3-14b-fp8":   # arm N
            for dec in SEEDS2:
                k = .8 if tag == "gemma-e2b" else .1
                write(root, "B2", tag, dec, [ep(t, "N", rnd.random() < p(k * G[tag], z), bk[n % 4]) for n, (t, z) in enumerate(tasks.items())])
    ext = {f"sympy__sympy-{i}": rnd.gauss(0, 1) for i in range(200)}   # H3 extension tasks (block B6)
    for tag in ("qwen3-4b", "qwen3-32b-fp8"):
        for dec in SEEDS:
            for v in ("p1", "p2"):   # prompt wording, same seeds as the main runs
                write(root, "B4", tag, f"{dec}_{v}", [ep(t, arm, rnd.random() < p(G[tag] + (GAIN[tag] if arm == "ET" else 0), z), bk[n % 4])
                                                       for n, (t, z) in enumerate(tasks.items()) for arm in ("G", "ET")])
            write(root, "B6", tag, dec, [ep(t, arm, rnd.random() < p(G[tag] + (GAIN[tag] if arm == "ET" else 0), z), bk[n % 4])
                                         for n, (t, z) in enumerate(ext.items()) for arm in ("G", "ET")])
    for tag, gain in (("qwen3-4b", GAIN["qwen3-4b"]), ("qwen3-14b", -0.10)):   # thinking on: 14B loses its gain
        for dec in SEEDS:
            write(root, "B5", tag, f"{dec}_think", [ep(t, arm, rnd.random() < p(G[tag] + (gain if arm == "ET" else 0), z), bk[n % 4])
                                                     for n, (t, z) in enumerate(tasks.items()) for arm in ("G", "ET")])
    return tasks, out, bk


def make_a100(root, tasks, out, bk, rnd, shift):
    for dec in ("t07_seed1", "t07_seed2"):
        rows = []
        for n, t in enumerate(tasks):
            for arm in ("G", "ET"):
                y = out[("qwen3-4b", dec, t, arm)]
                if rnd.random() < .03: y = not y
                if arm == "ET" and shift and not y and rnd.random() < shift / (1 - .45): y = True
                rows.append(ep(t, arm, y, bk[n % 4]))
        write(root, "X2", "qwen3-4b", dec, rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--check", action="store_true"); a = ap.parse_args()
    rnd = random.Random(1); tasks, out, bk = make(os.path.join(a.out, "r5090"), rnd)
    make_a100(os.path.join(a.out, "rA100_same"), tasks, out, bk, rnd, 0.0)
    make_a100(os.path.join(a.out, "rA100_shift"), tasks, out, bk, rnd, 0.10)
    print("wrote", a.out)
    if a.check:
        def run(*x):
            r = subprocess.run([sys.executable, os.path.join(HERE, "..", "analysis_behaviour.py"), *x, "--reps", "2000"], capture_output=True, text=True)
            if r.returncode: print(r.stdout[-3000:], r.stderr[-3000:]); raise SystemExit("analysis_behaviour failed")
        run("main", "--results", os.path.join(a.out, "r5090"), "--out", os.path.join(a.out, "analysis"))
        R = json.load(open(os.path.join(a.out, "analysis", "behaviour_analysis.json")))
        h1 = {(t["model"], t["arm"]): t for t in R["H1_canonical"]}
        assert h1[("qwen3-4b", "ET")]["supported"] and not h1[("qwen3-32b-fp8", "ET")]["supported"], "H1"
        assert R["H2"]["PRIMARY_directional"]["supported"], R["H2"]["PRIMARY_directional"]
        assert R["H2_gemma_replication"]["PRIMARY_directional"]["supported"], "gemma replication"
        assert "gee_omnibus" in R["H2"] and "gee_error" not in R["H2"], R["H2"].get("gee_error")
        assert R["H3"]["non_inferior"] and R["H3"]["holds_under_all_prompts"], R["H3"]
        assert R["H3"]["extension_tasks"] == 200 and R["H3"]["n_tasks"] == N_TASKS + 200, R["H3"]   # H3 pools main + extension tasks
        assert set(R["H3"]["wording"]) == {"main", "p1", "p2"} and "greedy" not in json.dumps(R["descriptive"])
        h4 = {t["model"]: t for t in R["H4_information_vs_placebo"]}
        assert h4["qwen3-4b"]["supported"] and not h4["qwen3-32b-fp8"]["supported"], {m: (t["delta"], t["p_holm"]) for m, t in h4.items()}
        assert 0.6 < h4["qwen3-4b"]["information_share_of_gain"]["est"] < 1.2, h4["qwen3-4b"]["information_share_of_gain"]
        assert [m for m, f in R["arm_N"].items() if f["memorisation_flag"]] == ["gemma-e2b"], R["arm_N"]
        assert R["thinking"]["qwen3-14b"]["depends_on_thinking"] and not R["thinking"]["qwen3-4b"]["depends_on_thinking"], R["thinking"]
        assert all(abs(v["delta"]) < 0.05 for v in R["fp8_control_14b"].values()), R["fp8_control_14b"]
        assert "H1_canonical_excl_hop0" in R and "H1_canonical_valid_only" in R and "H1_exact" in R
        for nm, eq in (("rA100_same", True), ("rA100_shift", False)):
            run("xhw", "--a", os.path.join(a.out, "r5090"), "--b", os.path.join(a.out, nm), "--out", os.path.join(a.out, f"xhw_{nm}.json"))
            X = json.load(open(os.path.join(a.out, f"xhw_{nm}.json")))
            assert X["ET_accuracy"]["equivalent"] == eq, (nm, X["ET_accuracy"])
        print("H2 primary", R["H2"]["PRIMARY_directional"]["delta"], R["H2"]["PRIMARY_directional"]["lower95_one_sided"],
              "| H3 lower", R["H3"]["lower95_one_sided"], "| thinking 14B", R["thinking"]["qwen3-14b"]["gain_thinking_on"]["delta"])
        print("synthetic behaviour check OK")

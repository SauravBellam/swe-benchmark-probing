"""Synthetic validation of analysis_mechanism.py with exposure headroom planted: every size converts an exposure into a
correct answer with the same probability (0.40, else 0.02); the models differ only in how often they find the gold by
themselves in arm G (Qwen3-1.7B 0.15, 4B 0.30, 32B 0.70); ET exposes what G does plus 40% of the remaining episodes; GI exposes always; GIP
and ETM equal G. Expected: M1 > 0 for every model and larger for small models; M1 among never-found tasks equal across
sizes (headroom check CI covers 0); tool-gain contrast > 0; M2 (ET - ETM) > 0 and about the whole tool gain.
  python test/synth_mechanism.py OUT_DIR"""
import json, os, random, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
OWN = {"qwen3-1.7b": .15, "qwen3-4b": .30, "qwen3-32b-fp8": .70}; N_TASKS, C, BASE = 400, .40, .02


def ep(task, arm, exposed, rnd, c=C):
    y = rnd.random() < (c if exposed else BASE)
    return {"instance_id": task, "arm": arm, "bucket": "hop1", "gold": ["a.py:f"], "submitted": ["a.py:f"] if y else ["a.py:g"],
            "func_acc10": float(y), "gold_revealed": ["a.py:f"] if exposed else [], "steps": [{"step": 0, "tool": "grep"}], "n_steps": 5}


def write(root, block, tag, run, rows):
    d = os.path.join(root, block, tag, run); os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "results.jsonl"), "w") as f: f.writelines(json.dumps(r) + "\n" for r in rows)


def simulate(out, conv):
    """conv: model -> conversion probability of an exposure"""
    root = os.path.join(out, "results"); rnd = random.Random(0)
    tasks = [f"django__django-{i}" for i in range(N_TASKS)]; ease = {t: rnd.random() for t in tasks}   # task-level findability
    for tag, own in OWN.items():
        # a task is found by the model itself with probability own, shifted by task ease (so strata exist)
        p_find = {t: min(.98, max(0, own + (ease[t] - .5) * .6)) for t in tasks}
        for s in range(1, 6):
            dec = f"t07_seed{s}"
            rows = []
            for t in tasks:
                eg = rnd.random() < p_find[t]; ee = eg or rnd.random() < .40   # ET finds what G found, plus 40% of the rest
                rows += [ep(t, "G", eg, rnd, conv[tag]), ep(t, "ET", ee, rnd, conv[tag])]
            write(root, "B1", tag, dec, rows)
            if s <= 3:
                fnd = lambda arm, t: True if arm == "GI" else (rnd.random() < p_find[t] or arm == "ET" and rnd.random() < .40)
                write(root, "M", tag, dec, [ep(t, arm, fnd(arm, t), rnd, conv[tag]) for t in tasks for arm in ("GI", "GIP", "ETM", "ET")])
            if s <= 2: write(root, "B2", tag, dec, [ep(t, "N", False, rnd) for t in tasks])
    r = subprocess.run([sys.executable, os.path.join(HERE, "..", "analysis_mechanism.py"), "--results", root, "--graphs", os.path.join(out, "nographs"),
                        "--out", os.path.join(out, "mech.json"), "--reps", "2000"], capture_output=True, text=True)
    if r.returncode: print(r.stdout[-2000:], r.stderr[-3000:]); raise SystemExit("analysis_mechanism failed")
    return json.load(open(os.path.join(out, "mech.json")))


if __name__ == "__main__":
    out = sys.argv[1]
    # scenario 2 first: the large model converts worse (0.15 vs 0.40) -> the headroom check must reject equal conversion
    R2 = simulate(os.path.join(out, "worse_conversion"), {"qwen3-1.7b": C, "qwen3-4b": C, "qwen3-32b-fp8": .15})
    h2 = R2["size_contrasts"]["qwen"]["M1h_conversion_headroom_check"]
    assert h2["ci95"][0] > 0, h2
    print("worse-conversion scenario: headroom contrast", round(h2["delta"], 3), [round(x, 3) for x in h2["ci95"]], "(rejected, as planted)")
    R = simulate(os.path.join(out, "headroom"), {m: C for m in OWN}); P = R["per_model"]; S = R["size_contrasts"]["qwen"]
    m1 = {m: P[m]["M1_exposure_effect"]["delta"] for m in OWN}
    assert all(P[m]["M1_exposure_effect"]["supported"] for m in OWN), m1
    assert m1["qwen3-1.7b"] > m1["qwen3-4b"] > m1["qwen3-32b-fp8"], m1
    h = S["M1h_conversion_headroom_check"]; nev = h["conversion"]
    assert h["ci95"][0] < 0 < h["ci95"][1], h                           # the same conversion at every size
    assert all(abs(c - (C - BASE)) < .08 for c in nev.values()), nev    # and it recovers the planted conversion 0.38
    assert S["tool_gain"]["ci95"][0] > 0 and S["M1_exposure_effect"]["ci95"][0] > 0, (S["tool_gain"], S["M1_exposure_effect"])
    for m in OWN:
        assert P[m]["M2_masking_ET_minus_ETM"]["ci95"][0] > 0 or m == "qwen3-32b-fp8", (m, P[m]["M2_masking_ET_minus_ETM"])
    assert "B1/ET" not in R["episodes"] and R["episodes"]["M/ET"] == 3 * N_TASKS * len(OWN), R["episodes"]   # ET from block M only
    print("M1", m1, "conversion", nev, "headroom contrast", h["delta"], h["ci95"])
    print("synthetic mechanism check OK")

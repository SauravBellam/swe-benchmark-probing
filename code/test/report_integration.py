"""Integration test of the claim report: planted synthetic probe files under real model names -> tooldag_probe.py analyze
-> report.py, with hand-made PR5 / PR6 outputs. Claims must fire exactly where they were planted.
  Qwen3-4B   relational vectors, PR5 criterion met, PR6 effect above every control with a dose-response
  Qwen3-8B   string-overlap vectors (passes D_rel and matching, fails D_lex / overlap-matched)
  Qwen3-1.7B null vectors, PR6 null
  python test/report_integration.py OUT_DIR"""
import argparse, json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.join(HERE, "..")
sys.path.insert(0, CODE); sys.path.insert(0, HERE)
import numpy as np
import synth_tooldag as st

PLANT = {"relational": ("Qwen/Qwen3-4B", "qwen3-4b"), "overlap": ("Qwen/Qwen3-8B", "qwen3-8b"), "null": ("Qwen/Qwen3-1.7B", "qwen3-1.7b")}


def pr6_json(effect):
    e = lambda: {"tau": .5, "ci": [.3, .7], "p_signflip": 1e-4} if effect else {"tau": .01, "ci": [-.2, .2], "p_signflip": .8}
    return {"Y2": {**{f"struct@{f}_vs_{c}@{f}": e() for f in (".44", ".64", ".78") for c in ("random", "value", "resample", "nonsource")},
                   "zero_check_depth0_max_abs": 0.0},
            "dose_response": {"slope": .4 if effect else -.01, "p_one_sided": 1e-4 if effect else .6}}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("out"); a = ap.parse_args()
    A = os.path.join(a.out, "analysis"); os.makedirs(A, exist_ok=True)
    for kind, (hf, tag) in PLANT.items():
        p = os.path.join(a.out, f"P1_{tag}.npz"); st.make(kind, p)
        z = np.load(p, allow_pickle=True); M = json.loads(str(z["meta"])); M["model"] = hf
        np.savez_compressed(p, X=z["X"], XA=z["XA"], meta=json.dumps(M))
        r = subprocess.run([sys.executable, "tooldag_probe.py", "analyze", "--inputs", p, "--out", os.path.join(A, f"probe_P1_{tag}.json"),
                            "--perms", "3", "--boot", "200", "--reps", "5"], cwd=CODE, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-2000:]
        json.dump({"criterion_half_struct_minus_value": {"est": .3 if kind == "relational" else -.1, "ci": [.1, .5] if kind == "relational" else [-.3, .1],
                                                         "met": kind == "relational"}}, open(os.path.join(A, f"pr5_{tag}.json"), "w"))
        json.dump(pr6_json(kind == "relational"), open(os.path.join(A, f"pr6_{tag}.json"), "w"))
    r = subprocess.run([sys.executable, "report.py", "--analysis", A, "--out", os.path.join(A, "report.json")], cwd=CODE, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    R = json.load(open(os.path.join(A, "report.json")))
    pr1 = {x["model"]: x["claim"] for x in R["PR1_decodable_beyond_order"]}
    pr2 = {t: v["claim_relational"] for t, v in R["PR2_relational"].items()}
    pr6 = {t: v["claim_causal"] for t, v in R["PR6_causal"].items()}
    print("PR1", pr1, "\nPR2", pr2, "\nPR6", pr6)
    assert pr1 == {"qwen3-1.7b": False, "qwen3-4b": True, "qwen3-8b": True}, pr1
    assert pr2 == {"qwen3-1.7b": False, "qwen3-4b": True, "qwen3-8b": False}, pr2
    assert pr6 == {"qwen3-1.7b": False, "qwen3-4b": True, "qwen3-8b": False}, pr6
    assert "wls_slope_D_rel_on_log_total_params" not in R["PR3_scale_descriptive"]   # no common-input files here
    print("report integration OK")

"""Synthetic scale-curve outputs with known effects, to test SC9's statistics: 120 tasks, 6 Qwen sizes + 14B-FP8, 4 arms,
greedy + 4 seeds. True accuracy: G rises with size; tool gain (ET-G) is 0.20 at 1.7B/4B and 0.02 at 32B; 4B-ET = 32B-G.
  python make_synthetic_sc9.py OUT_ROOT"""
import json, os, random, sys
out = sys.argv[1]; rnd = random.Random(1)
G = {"qwen3-0.6b": .02, "qwen3-1.7b": .05, "qwen3-4b": .12, "qwen3-8b": .18, "qwen3-14b": .30, "qwen3-32b-fp8": .32, "qwen3-14b-fp8": .29}
GAIN = {"qwen3-0.6b": .05, "qwen3-1.7b": .20, "qwen3-4b": .20, "qwen3-8b": .16, "qwen3-14b": .10, "qwen3-32b-fp8": .02, "qwen3-14b-fp8": .10}
NB = {"qwen3-0.6b": "SC1_qwen3_0.6b", "qwen3-1.7b": "SC2_qwen3_1.7b", "qwen3-4b": "SC3_qwen3_4b", "qwen3-8b": "SC4_qwen3_8b",
      "qwen3-14b": "SC5_qwen3_14b", "qwen3-32b-fp8": "SC6_qwen3_32b_fp8", "qwen3-14b-fp8": "SC7_qwen3_14b_fp8"}
diff = {f"t{i}": rnd.gauss(0, 1.2) for i in range(120)}       # task difficulty shared across models (makes pairing matter)
bk = ["hop0", "hop1", "hop2", "hop3+"]
for m, nb in NB.items():
    for dec in ["greedy"] + [f"t07_seed{s}" for s in (1, 2, 3, 4)]:
        d = f"{out}/scale_curve/{nb}/{m}_{dec}/core"; os.makedirs(d, exist_ok=True)
        with open(f"{d}/results.jsonl", "w") as f:
            for t, z in diff.items():
                for arm, eff in (("G", 0), ("E", GAIN[m] * .8), ("T", GAIN[m] * .7), ("ET", GAIN[m])):
                    p = min(.98, max(.01, (G[m] + eff) * (1.6 if z < -0.5 else 1.0 if z < 0.7 else 0.4)))
                    y = float(rnd.random() < p)
                    f.write(json.dumps({"instance_id": t, "arm": arm, "bucket": bk[int(t[1:]) % 4], "func_acc10": y, "file_acc5": max(y, float(rnd.random() < .5)),
                                        "gold": ["a.py:f"], "submitted": ["a.py:f"] if y else ["a.py:g"], "tokens": 3000, "seconds": 5.0,
                                        "n_steps": 6, "gold_revealed": ["a.py:f"] if rnd.random() < .6 else [], "error": None}) + "\n")
print("wrote", out)

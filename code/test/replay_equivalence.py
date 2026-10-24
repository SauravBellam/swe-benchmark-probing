"""The shared-history KV cache (with rollback to the longest common prefix) must give the same call vectors as a fresh
forward pass per turn, for every architecture (Gemma 4 has sliding-window layers and, in E2B/E4B, KV-shared layers).
Also checks the render bookkeeping and that both capture positions are filled.
  python test/replay_equivalence.py MODEL_DIR TRACES RESULTS [N]"""
import argparse, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import tooldag_probe as tp

model, traces, results = sys.argv[1:4]; n = int(sys.argv[4]) if len(sys.argv) > 4 else 3
out = {}
for mode in ("cache", "nocache"):
    p = f"/tmp/replay_eq_{os.path.basename(model)}_{mode}.npz"
    tp.extract(argparse.Namespace(model=model, traces=traces, results=results, ids=None, n=n, max_tok=24000, device="cpu",
                                  random_init=False, foreign=False, think=False, no_cache=mode == "nocache", out=p))
    z = np.load(p, allow_pickle=True); out[mode] = (z["X"], z["XA"], json.loads(str(z["meta"])))
(Xc, XAc, Mc), (Xn, XAn, Mn) = out["cache"], out["nocache"]
assert len(Xc) == len(Xn) > 0, (len(Xc), len(Xn))
diff = max(float(np.abs(a.astype("float32") - b.astype("float32")).max() / (np.abs(b.astype("float32")).max() + 1e-6))
           for a, b in list(zip(Xc, Xn)) + list(zip(XAc, XAn)))
ck = Mc["check"]
print(os.path.basename(model), "trajectories", len(Xc), "calls", sum(len(x) for x in Xc), "check", ck,
      "max relative |cache - fresh|", f"{diff:.2e}", "token agreement", [round(t["token_agreement"], 3) for t in Mc["trajs"]])
assert diff < 2e-3, "cache replay differs from fresh forward passes"
assert ck.get("prompt_mismatch", 0) == 0 and ck.get("dropped_render", 0) == 0, ck
assert all(np.abs(x.astype("float32")).sum() > 0 for x in XAc), "alternative position not captured"
print("replay equivalence OK")

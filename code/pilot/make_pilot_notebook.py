"""Build the development pilot notebook (Colab, one A100): the probe and PR6 pipelines at full confirmatory size on
development data (SWE-bench Verified exploration trajectories, seed 1), to measure the quantities the power analysis
could not know in advance (within-trajectory score correlation, real standard errors) before the sizes are frozen.
No test-set data is touched. The study code is embedded verbatim from code/, so Colab runs exactly the repository's code.
  python code/pilot/make_pilot_notebook.py OUT.ipynb"""
import base64, json, os, sys

CODE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
FILES = ["hop_depth.py", "loc_agent.py", "models.py", "analysis_behaviour.py", "tooldag_probe.py", "tooldag_causal.py"]

MD_INTRO = """# Development pilot: probe and PR6 at full size (Swe_Graphs_Prob)

**What it does.** It runs the confirmatory probe pipeline at full size on **development data only**: the exploration trajectories on SWE-bench Verified, seed 1, from Drive `graphcomp_paper2/scale_curve`. It measures what the power analysis could not know in advance:
- the within-trajectory correlation of probe scores (ρ);
- the real standard errors of D_pos, D_rel, D_lex, the matching AUC and the overlap-matched AUROC at n = 1,000 trajectories;
- the per-task spread of the PR6 treatment-versus-control differences.

These set the final sample sizes before the freeze (DESIGN §10, `results/power_analysis/exploration_based.md`).

**Rules.**
- Development data only; no test task is touched.
- Every number here is exploration and is reported only in `EXPLORATION.md`, never as a finding.
- It is fine to look at the effects and pivot.

**Runtime.** Choose Runtime → Change runtime type, then Run all.
- **A100:** needed only while the extractions (model forward passes over 1,000 trajectories) are missing on Drive; the 32B needs at least 70 GB.
- **L4 (about 1.7 CU/h):** enough for everything else: the probe analysis (much of it CPU work: lexical features, matching tests, bootstrap) and PR6 on Qwen3-4B.
- The first run (2026-10-27) saved all three extractions, so **use an L4 now**: expect about 3–4 h, about 6 CU.
- **Resumable:** each step skips work whose output is already on Drive, so after a disconnect just Run all again.
- Outputs are written locally, then copied to Drive with an md5 check: `graphcomp_paper2/swe_graphs_prob_pilot/`.
- Canonical replay is used: the exploration harness did not log token ids. That is fine for estimating variances."""

CONFIG = '''# ---- configuration -------------------------------------------------------------------------------------------
PILOT = [   # (tag, HF id used for replay, exploration notebook folder)
    ("qwen3-0.6b", "Qwen/Qwen3-0.6B", "SC1_qwen3_0.6b"),
    ("qwen3-4b", "Qwen/Qwen3-4B", "SC3_qwen3_4b"),
    ("qwen3-32b-fp8", "Qwen/Qwen3-32B-FP8", "SC6_qwen3_32b_fp8"),   # ~25 CU; remove this row to save compute
]
FALLBACK_32B = "Qwen/Qwen3-32B"   # BF16 (65 GB) if this transformers build cannot run the FP8 checkpoint on an A100
N_TRAJ = 1000          # confirmatory size per model (DESIGN 7.1)
REPS, PERMS, BOOT = 10, 20, 1000   # repeated-CV repetitions (as confirmatory), permutations and bootstrap draws (reduced: pilot)
PR6_MODEL, PR6_UNITS = "qwen3-4b", 100
DRIVE = "/content/drive/MyDrive/graphcomp_paper2"
OUT = f"{DRIVE}/swe_graphs_prob_pilot"'''

SETUP = '''# ---- setup: Drive, GPU, packages, the study code, code graphs ---------------------------------------------------
import base64, glob, gzip, hashlib, json, os, shutil, subprocess, sys, tarfile, time
from google.colab import drive
drive.mount("/content/drive")
os.makedirs(OUT, exist_ok=True); os.makedirs("/content/work", exist_ok=True); os.makedirs("/content/code", exist_ok=True)
gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
print("GPU:", gpu)
GPU_GB = float(gpu.split(",")[1].split()[0]) / 1024
import torch
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported() and GPU_GB >= 22, \
    "choose an L4 or A100 runtime (BF16 and >= 22 GB; a T4 is not enough)"
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.19.0", "scikit-learn", "scipy", "statsmodels", "pandas", "jinja2"], check=True)
for name, b64 in FILES.items():
    open(f"/content/code/{name}", "wb").write(base64.b64decode(b64))
sys.path.insert(0, "/content/code")
if not os.path.isdir("/content/graphs"):   # precomputed code graphs (PR6 value-swap donors)
    tarfile.open(f"{DRIVE}/precomputed/graphs.tar").extractall("/content")
print("graphs:", len(os.listdir("/content/graphs")), "| code:", sorted(os.listdir("/content/code")))
LOG = f"{OUT}/pilot_log.txt"'''

HELPERS = '''# ---- helpers ---------------------------------------------------------------------------------------------------
def md5(p):
    with open(p, "rb") as f: return hashlib.file_digest(f, "md5").hexdigest()

def to_drive(local):
    """copy to Drive and verify by md5 (a Drive mount once stopped writing silently)"""
    dst = f"{OUT}/{os.path.basename(local)}"; shutil.copy(local, dst)
    assert md5(local) == md5(dst), f"Drive copy differs: {dst}"
    return dst

def on_drive(name): return os.path.exists(f"{OUT}/{name}")

def sh(cmd, tag):
    t0 = time.time(); print("$", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd="/content/code", capture_output=True, text=True)
    open(f"/content/work/{tag}.log", "a").write(r.stdout + r.stderr)
    with open(LOG, "a") as f: f.write(f"{time.strftime('%F %T')} {tag} exit={r.returncode} {time.time() - t0:.0f}s\\n")
    print("\\n".join(l for l in (r.stdout + r.stderr).splitlines() if "Warning" not in l and "Loading weights" not in l)[-1500:])
    return r.returncode

def local_inputs(tag, sc):
    """seed-1 traces and results of an exploration run, copied (and un-gzipped) to local disk"""
    d = f"/content/work/{tag}"; os.makedirs(d, exist_ok=True)
    for name in ("traces.jsonl", "results.jsonl"):
        dst = f"{d}/{name}"
        if os.path.exists(dst): continue
        src = glob.glob(f"{DRIVE}/scale_curve/{sc}/{tag}_t07_seed1/core/{name}*")[0]
        if src.endswith(".gz"):
            with gzip.open(src, "rb") as a, open(dst, "wb") as b: shutil.copyfileobj(a, b)
        else: shutil.copy(src, dst)
    return f"{d}/traces.jsonl", f"{d}/results.jsonl"

USED = {}   # tag -> HF id actually used (32B may fall back to BF16)'''

STEP1 = '''# ---- step 1: replay 1,000 trajectories per model (probe extraction) ----------------------------------------------
for tag, hf, sc in PILOT:
    name = f"P1dev_{tag}.npz"; USED[tag] = hf
    if on_drive(name): print("done:", name); continue
    if "32b" in tag and GPU_GB < 70: print(f"!! {tag} extraction needs an A100 80 GB; skipped on this GPU"); continue
    tr, rs = local_inputs(tag, sc); out = f"/content/work/{name}"
    code = sh([sys.executable, "tooldag_probe.py", "extract", "--traces", tr, "--results", rs, "--model", hf, "--n", str(N_TRAJ), "--out", out], f"extract_{tag}")
    if code and hf.endswith("-FP8") and GPU_GB > 70:   # FP8 kernels unavailable on this GPU: the BF16 checkpoint (same model, BF16 weights)
        print("FP8 checkpoint failed; retrying with", FALLBACK_32B); USED[tag] = FALLBACK_32B
        code = sh([sys.executable, "tooldag_probe.py", "extract", "--traces", tr, "--results", rs, "--model", FALLBACK_32B, "--n", str(N_TRAJ), "--out", out], f"extract_{tag}_bf16")
    if code: print(f"!! extraction failed for {tag}; see /content/work/extract_{tag}.log"); continue
    to_drive(out)
json.dump(USED, open(f"{OUT}/models_used.json", "w"))'''

STEP2 = '''# ---- step 2: probe estimands with the confirmatory inference (repeated CV, corrected t-test) ----------------------
for tag, _, _ in PILOT:
    name = f"probe_dev_{tag}.json"
    if on_drive(name): print("done:", name); continue
    if not on_drive(f"P1dev_{tag}.npz"): print("no extraction for", tag); continue
    out = f"/content/work/{name}"
    code = sh([sys.executable, "tooldag_probe.py", "analyze", "--inputs", f"{OUT}/P1dev_{tag}.npz", "--out", out, "--core",
               "--reps", str(REPS), "--perms", str(PERMS), "--boot", str(BOOT)], f"analyze_{tag}")
    if os.path.exists(out): to_drive(out)   # the results JSON is written first: keep it even if a later save fails
    if code: print(f"!! analyze exited {code} for {tag}; see /content/work/analyze_{tag}.log")'''

STEP3 = '''# ---- step 3: PR6 patching on one model (per-task spread of treatment vs control) ----------------------------------
tag = PR6_MODEL; hf = dict((t, h) for t, h, _ in PILOT)[tag]; sc = dict((t, s) for t, _, s in PILOT)[tag]
if not on_drive(f"pr6dev_{tag}.json") and on_drive(f"P1dev_{tag}.npz"):
    tr, rs = local_inputs(tag, sc); npz = f"/content/work/P5dev_{tag}.npz"
    if not on_drive(os.path.basename(npz)):
        if sh([sys.executable, "tooldag_causal.py", "pr6", "--model", hf, "--npz", f"{OUT}/P1dev_{tag}.npz", "--traces", tr, "--results", rs,
               "--graphs", "/content/graphs", "--units", str(PR6_UNITS), "--out", npz], f"pr6_{tag}") == 0: to_drive(npz)
    if on_drive(os.path.basename(npz)) and sh([sys.executable, "tooldag_causal.py", "pr6stats", "--clean", f"{OUT}/P1dev_{tag}.npz",
                                               "--pr6", f"{OUT}/P5dev_{tag}.npz", "--out", f"/content/work/pr6dev_{tag}.json", "--boot", str(BOOT)], f"pr6stats_{tag}") == 0:
        to_drive(f"/content/work/pr6dev_{tag}.json")
else: print("done or no extraction:", tag)'''

STEP4 = '''# ---- step 4: summary -> sample sizes (pilot_summary.json) ----------------------------------------------------------
import numpy as np
from scipy.stats import norm, t as tdist
zH9 = norm.ppf(1 - .05 / 9 / 2) + norm.ppf(.8)          # Holm-worst over 9 models, 80% power
S = {"n_traj": N_TRAJ, "models_used": json.load(open(f"{OUT}/models_used.json")) if on_drive("models_used.json") else USED, "probe": {}, "pr6": {}}
for tag, _, _ in PILOT:
    if not on_drive(f"probe_dev_{tag}.json"): continue
    R = next(iter(json.load(open(f"{OUT}/probe_dev_{tag}.json")).values())); B = R["B"]
    row = {"n_traj": B.get("n_traj"), "n_pairs": B.get("n_pairs"), "positives": B.get("pos"),
           "rho_score_icc": B.get("score_icc_within_trajectory"), "replay": R.get("replay"), "auroc": B.get("auroc")}
    for k in ("D_pos", "D_rel", "D_lex", "matching_auc", "matching_auc_same_tool", "overlap_matched_auroc"):
        e = B.get(k)
        if not e or any(np.isnan(e["ci"])): continue
        se = (e["ci"][1] - e["ci"][0]) / (2 * tdist.ppf(.975, e["n_folds"] - 1))
        row[k] = {"estimate_dev": round(e["est"], 4), "ci": [round(c, 4) for c in e["ci"]], "SE_at_n": round(se, 4),
                  "MDE_holm9_80pct": round(zH9 * se, 4)}
    S["probe"][tag] = row
if on_drive(f"pr6dev_{PR6_MODEL}.json"):
    P = json.load(open(f"{OUT}/pr6dev_{PR6_MODEL}.json")); zJ = norm.ppf(1 - .05 / 27 / 2) + norm.ppf(.93)
    for k, e in P.get("Y2", {}).items():
        if not isinstance(e, dict) or "tau" not in e: continue
        se = (e["ci"][1] - e["ci"][0]) / (2 * 1.96); sd = se * np.sqrt(e["n_tasks"])
        S["pr6"][k] = {"tau_dev": round(e["tau"], 4), "sd_per_task": round(sd, 4), "n_tasks": e["n_tasks"],
                       "standardised_effect_dev": round(e["tau"] / sd, 3) if sd else None,
                       **{f"MDE_raw_at_{u}_units": round(zJ * sd / np.sqrt(u), 4) for u in (150, 300, 600, 1000)}}
    S["pr6"]["dose_response"] = P.get("dose_response"); S["pr6"]["zero_check"] = P.get("Y2", {}).get("zero_check_depth0_max_abs")
json.dump(S, open("/content/work/pilot_summary.json", "w"), indent=1); to_drive("/content/work/pilot_summary.json")
for tag, r in S["probe"].items():
    print(f"\\n{tag}: n={r['n_traj']} pairs={r['n_pairs']} positives={r['positives']} rho={r['rho_score_icc']}")
    for k in ("D_pos", "D_rel", "D_lex", "matching_auc", "overlap_matched_auroc"):
        if k in r: print(f"  {k:24s} dev estimate {r[k]['estimate_dev']:+.4f}  SE {r[k]['SE_at_n']:.4f}  MDE(Holm, 80%) {r[k]['MDE_holm9_80pct']:.4f}")
for k, r in S["pr6"].items():
    if isinstance(r, dict) and "sd_per_task" in r: print(f"PR6 {k:36s} tau {r['tau_dev']:+.4f} sd {r['sd_per_task']:.4f} d {r['standardised_effect_dev']}  MDE@600 {r['MDE_raw_at_600_units']:.4f}")
print("\\nwrote", f"{OUT}/pilot_summary.json", "-> send this file back to update the sample sizes before the freeze")'''


END = '''# ---- end: confirm outputs are on Drive, flush Drive, release the GPU runtime (stops compute-unit use) --------------
import os, time
expected = ["pilot_summary.json", "models_used.json"] + [f"probe_dev_{t}.json" for t, _, _ in PILOT] + [f"pr6dev_{PR6_MODEL}.json"]
for name in expected:
    print(("ok      " if os.path.exists(f"{OUT}/{name}") else "MISSING ") + name)
with open(LOG, "a") as f: f.write(f"{time.strftime('%F %T')} runtime released\\n")
from google.colab import drive, runtime
drive.flush_and_unmount()   # push every pending write to Drive before the VM goes away
time.sleep(30)
runtime.unassign()          # disconnects and deletes the runtime; local /content files are lost, Drive copies stay'''


def cell(src, kind="code"):
    c = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
    if kind == "code": c.update(outputs=[], execution_count=None)
    return c


def build(out):
    files = {f: base64.b64encode(open(os.path.join(CODE, f), "rb").read()).decode() for f in FILES}
    embed = "# ---- the study code, embedded verbatim from code/ (base64) --------------------------------------------\nFILES = " + json.dumps(files)
    nb = {"nbformat": 4, "nbformat_minor": 5, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "A100", "machine_shape": "hm"},
                                                           "kernelspec": {"name": "python3", "display_name": "Python 3"}},
          "cells": [cell(MD_INTRO, "markdown"), cell(CONFIG), cell(embed), cell(SETUP), cell(HELPERS), cell(STEP1), cell(STEP2), cell(STEP3), cell(STEP4), cell(END)]}
    json.dump(nb, open(out, "w"), indent=1)
    print("wrote", out, "with", ", ".join(FILES))


if __name__ == "__main__":
    build(sys.argv[1])

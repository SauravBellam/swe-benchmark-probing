"""Copy the development pilot's results from Drive into the repository (results/power_analysis/pilot/) and write a
readable summary of the measured power. Only the small result files are copied (JSON, log); the trajectory feature files
(*.npz) stay on Drive. Every copy is md5-verified and listed in MANIFEST.md5.
  python code/pilot/collect_pilot.py --drive "<Drive>/graphcomp_paper2/swe_graphs_prob_pilot" [--out results/power_analysis/pilot]"""
import argparse, glob, hashlib, json, os, shutil

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")


def md5(p):
    with open(p, "rb") as f: return hashlib.file_digest(f, "md5").hexdigest()


def summary_md(S):
    L = ["# Development pilot: measured power", "",
         "Development data only (SWE-bench Verified exploration trajectories, seed 1, canonical replay). The effect estimates are "
         "exploration and are not findings. They set the confirmatory sample sizes before the freeze (DESIGN §10, §15).", "",
         f"Trajectories per model: {S.get('n_traj')}. Checkpoints used: {json.dumps(S.get('models_used'))}.", "",
         "## Probe (rule-B labels; inference: repeated grouped CV, corrected resampled t-test)", "",
         "| Model | Pairs | Positives | ρ (score ICC) | Estimand | Dev estimate | SE | MDE (Holm over 9, 80%) |", "|---|---|---|---|---|---|---|---|"]
    for tag, r in S.get("probe", {}).items():
        first = True
        for k in ("D_pos", "D_rel", "D_lex", "matching_auc", "matching_auc_same_tool", "overlap_matched_auroc"):
            if k not in r: continue
            e = r[k]; head = f"| {tag} | {r['n_pairs']} | {r['positives']} | {r['rho_score_icc']:.3f} |" if first else "| | | | |"
            L.append(f"{head} {k} | {e['estimate_dev']:+.4f} | {e['SE_at_n']:.4f} | {e['MDE_holm9_80pct']:.4f} |"); first = False
    P = S.get("pr6", {})
    if P:
        L += ["", "## PR6 (one model; Y2 = log-probability of the dependent value)", "",
              "| Comparison | Dev τ | SD per task | Standardised | MDE at 150 / 300 / 600 / 1,000 units (joint, Holm over 27) |", "|---|---|---|---|---|"]
        for k, r in P.items():
            if isinstance(r, dict) and "sd_per_task" in r:
                L.append(f"| {k} | {r['tau_dev']:+.4f} | {r['sd_per_task']:.4f} | {r['standardised_effect_dev']} | "
                         + " / ".join(f"{r[f'MDE_raw_at_{u}_units']:.4f}" for u in (150, 300, 600, 1000)) + " |")
        L += ["", f"Dose-response: {json.dumps(P.get('dose_response'))}. Depth-0 zero check: {P.get('zero_check')}."]
    L += ["", "## Decision", "", "_To fill in after reading the tables: the sizes kept or changed in DESIGN §7.1 and §8, and why._", ""]
    return "\n".join(L)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--drive", required=True)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "power_analysis", "pilot")); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); man = []
    for src in sorted(glob.glob(os.path.join(a.drive, "*.json")) + glob.glob(os.path.join(a.drive, "*.txt"))):
        dst = os.path.join(a.out, os.path.basename(src)); shutil.copy(src, dst)
        assert md5(src) == md5(dst), f"copy differs: {src}"; man.append(f"{md5(dst)}  {os.path.basename(dst)}")
    big = [os.path.basename(p) for p in glob.glob(os.path.join(a.drive, "*.npz"))]
    open(os.path.join(a.out, "MANIFEST.md5"), "w").write("\n".join(man) + "\n")
    S = json.load(open(os.path.join(a.out, "pilot_summary.json")))
    md = summary_md(S) + f"\nFeature files kept on Drive (not in the repository): {', '.join(big) or 'none'}.\n"
    open(os.path.join(a.out, "README.md"), "w").write(md)
    print(md); print(f"copied {len(man)} files -> {a.out}")

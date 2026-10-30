"""Claim table (DESIGN 9) across models from the analysis outputs: Holm within each pre-registered family (H1-H4 are done in
analysis_behaviour.py; Paper A H5, the tool-output probe, and H6, its causal test; Paper B PR1, PR2 components and PR6 here), PR3 descriptive summaries, PR4 power flags, the seed
replicate, the untrained network, replay-serving agreement, cross-hardware equivalence and the label audit.
  python report.py --analysis ANALYSIS_DIR --out report.json"""
import argparse, glob, json, math, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import models as MD
from analysis_behaviour import holm, jsonable

DEPTHS6 = (".44", ".64", ".78")


def J(path):
    return json.load(open(path)) if path and os.path.exists(path) else None


def by_model(rep):
    """analysis JSON keyed by file name -> keyed by model tag"""
    out = {}
    for name, r in (rep or {}).items():
        try: out[MD.tag_of(r["model"])] = r
        except (StopIteration, KeyError): out[name] = r   # unknown model, or an error entry without one
    return out


def wls_slope(x, y, se):
    """weighted least squares slope of y on x with weights 1/se^2; its SE covers the per-point (task-resampling) error only"""
    w = [1 / max(s, 1e-9) ** 2 for s in se]; W = sum(w)
    mx, my = sum(wi * xi for wi, xi in zip(w, x)) / W, sum(wi * yi for wi, yi in zip(w, y)) / W
    sxx = sum(wi * (xi - mx) ** 2 for wi, xi in zip(w, x))
    if sxx == 0: return {"slope": None, "note": "all points have the same size; no slope"}
    b = sum(wi * (xi - mx) * (yi - my) for wi, xi, yi in zip(w, x, y)) / sxx
    return {"slope": b, "se": math.sqrt(1 / sxx), "ci95": [b - 1.96 * math.sqrt(1 / sxx), b + 1.96 * math.sqrt(1 / sxx)],
            "note": "CI covers task resampling of each point only, not between-model variation; descriptive"}


def se_of(e):
    return (e["ci"][1] - e["ci"][0]) / (2 * 1.98) if e and e.get("ci") and not any(math.isnan(c) for c in e["ci"]) else float("nan")


def main(a):
    A = a.analysis; R = {}
    merged = lambda st: {k: v for p in sorted(glob.glob(f"{A}/probe_{st}_*.json")) for k, v in J(p).items()}
    own, com, seed2, rand = (by_model(merged(st)) for st in ("P1", "P2", "P3seed2", "P3rand"))
    beh = J(f"{A}/behaviour/behaviour_analysis.json") or {}
    R["behaviour"] = {k: beh.get(k) for k in ("H1_canonical", "H2", "H2_gemma_replication", "H3", "H4_information_vs_placebo", "arm_N", "thinking", "fp8_control_14b")}
    # Paper A H5 (tool-output probe): R per model, Holm over the models within each label
    resp = by_model({k: v for p in sorted(glob.glob(f"{A}/probe_resp_*.json")) for k, v in J(p).items()})
    h5 = {}
    for label in ("gold", "uptake"):
        rows = [(t, resp[t][label]) for t in MD.STUDY if t in resp and (resp[t].get(label) or {}).get("R")]
        h5[label] = [{"model": t, "n_responses": e["n_responses"], "positive_rate": e["positive_rate"], **e["R"], "p_holm": adj,
                      "supported": adj < 0.05 and e["R"]["ci"][0] > 0,
                      "by_family": {f: (v.get("R") or {}).get("est") for f, v in (e.get("by_family") or {}).items()}}
                     for (t, e), adj in zip(rows, holm([e["R"]["p"] for _, e in rows]))]
        h5[label + "_not_estimable"] = {t: (resp[t].get(label) or {}).get("error") for t in MD.STUDY
                                        if t in resp and not (resp[t].get(label) or {}).get("R")}
    R["H5_tool_output_probe"] = h5
    # Paper A H6 (causal test of the probe): erase - random at the primary depth set, Holm over the models
    h6r = by_model({p: J(p) for p in sorted(glob.glob(f"{A}/h6_*.json"))})   # an unknown model stays keyed by path
    rows = [(t, h6r[t]) for t in MD.STUDY if t in h6r and "tau" in h6r[t].get("erase_minus_random", {}).get(h6r[t].get("primary") or "all", {})]
    R["H6_probe_causal"] = [{"model": t, **r["erase_minus_random"][r.get("primary") or "all"], "p_holm": adj,
                             "supported": adj < 0.05 and r["erase_minus_random"][r.get("primary") or "all"]["ci"][0] > 0,
                             "content_gold_minus_nongold": r.get("content_gold_minus_nongold"), "erase_share_of_content_effect": r.get("erase_share_of_content_effect@all"),
                             "zero_check_max_abs": r.get("zero_check_max_abs")}
                            for (t, r), adj in zip(rows, holm([r["erase_minus_random"][r.get("primary") or "all"]["p_signflip"] for _, r in rows]))]
    tags = [t for t in MD.STUDY if t in own and "B" in own[t] and "error" not in own[t]["B"]]

    # PR1: D_pos per model, Holm across models
    pr1 = [{"model": t, **own[t]["B"]["D_pos"]} for t in tags]
    for r, adj in zip(pr1, holm([r["p"] for r in pr1])): r["p_holm"] = adj; r["claim"] = adj < 0.05 and r["ci"][0] > 0
    R["PR1_decodable_beyond_order"] = pr1

    # PR2: every component must hold (each p Holm-adjusted across models)
    comps = {"matching_auc_gain": 0, "matching_auc_same_tool": .5, "D_rel": 0, "D_lex": 0, "overlap_matched_auroc": .5}
    pr2 = {t: {} for t in tags}
    for c, null in comps.items():
        rows = [(t, own[t]["B"].get(c)) for t in tags]; rows = [(t, e) for t, e in rows if e]
        for (t, e), adj in zip(rows, holm([e["p"] for _, e in rows])):
            pr2[t][c] = {"est": e["est"], "ci": e["ci"], "p_holm": adj, "holds": adj < 0.05 and e["ci"][0] > null}
    for t in tags:
        p5 = J(f"{A}/pr5_{t}.json")
        crit = (p5 or {}).get("criterion_half_struct_minus_value")
        pr2[t]["pr5_value_vs_structural"] = crit
        pr2[t]["claim_relational"] = all(pr2[t].get(c, {}).get("holds") for c in comps) and bool(crit and crit["met"])
    R["PR2_relational"] = pr2

    # PR3 (descriptive): per-size estimates on the common-input set, WLS summary slope; own-trajectory re-weighting
    qwen = [t for t in tags if MD.family(t) == "qwen" and t in com and "error" not in com[t].get("B", {"error": 1})]
    pr3 = {"common_input": {MD.label(t): {k: com[t]["B"].get(k) for k in ("D_pos", "D_rel", "matching_auc")} for t in qwen}}
    for k in ("D_pos", "D_rel", "matching_auc"):
        pts = [(math.log(MD.params(t)), com[t]["B"][k]["est"], se_of(com[t]["B"][k])) for t in qwen if com[t]["B"].get(k)]
        if len(pts) >= 3 and not any(math.isnan(p[2]) for p in pts): pr3[f"wls_slope_{k}_on_log_total_params"] = wls_slope(*zip(*pts))
    strata = {}
    for t in tags:
        for nm, st in (own[t]["B"].get("pr3_strata") or {}).items():
            for k, v in st.items(): strata.setdefault(nm, {}).setdefault(k, 0); strata[nm][k] += v["n_pairs"]
    rew = {}
    for t in tags:
        for nm, st in (own[t]["B"].get("pr3_strata") or {}).items():
            got = [(strata[nm][k], v["D_rel"]) for k, v in st.items() if v["D_rel"] is not None]
            if got: rew.setdefault(nm, {})[MD.label(t)] = sum(w * d for w, d in got) / sum(w for w, _ in got)
    pr3["own_trajectory_D_rel_reweighted_to_pooled_strata"] = rew
    R["PR3_scale_descriptive"] = pr3

    # PR4: transitive-only labels, with the power flag
    R["PR4_multi_hop"] = {t: {k: own[t].get("TR", {}).get(k) for k in ("pos", "D_pos", "D_rel", "underpowered", "error")} for t in tags}

    # PR6: Y2, treatment vs controls 2-4 at each depth; Holm over 3 depths x models for each control
    p6 = {t: J(f"{A}/pr6_{t}.json") for t in tags}; p6 = {t: v for t, v in p6.items() if v}
    pr6 = {t: {"dose_response": v.get("dose_response"), "zero_check": v.get("Y2", {}).get("zero_check_depth0_max_abs")} for t, v in p6.items()}
    for c in ("random", "value", "resample"):
        rows = [(t, f, p6[t]["Y2"].get(f"struct@{f}_vs_{c}@{f}")) for t in p6 for f in DEPTHS6]; rows = [r for r in rows if r[2]]
        for (t, f, e), adj in zip(rows, holm([e["p_signflip"] for _, _, e in rows])):
            pr6[t].setdefault(f, {})[c] = {"tau": e["tau"], "ci": e["ci"], "p_holm": adj, "exceeds": adj < 0.05 and e["tau"] > 0}
    for t in pr6:
        dr = pr6[t]["dose_response"] or {}
        pr6[t]["claim_causal"] = any(all(pr6[t].get(f, {}).get(c, {}).get("exceeds") for c in ("random", "value", "resample")) for f in DEPTHS6) \
            and dr.get("slope", 0) > 0 and dr.get("p_one_sided", 1) < 0.05
    R["PR6_causal"] = pr6

    # sensitivity and controls
    R["seed_replicate_sign_agreement"] = {t: {k: (own[t]["B"][k]["est"] > 0) == (seed2[t]["B"][k]["est"] > 0) for k in ("D_pos", "D_rel")}
                                          for t in tags if t in seed2 and "error" not in seed2[t].get("B", {"error": 1})}
    R["untrained_network"] = {t: {k: rand[t]["B"].get(k) for k in ("D_pos", "D_rel", "matching_auc")} for t in tags if t in rand and "B" in rand[t]}
    R["rule_A_sensitivity"] = {t: {k: own[t].get("A", {}).get(k) for k in ("D_pos", "D_rel")} for t in tags}
    R["replay_serving_agreement"] = {t: own[t].get("replay") for t in tags}
    R["cross_hardware"] = {"probe": {os.path.basename(p)[4:-5]: J(p) for p in glob.glob(f"{A}/xhw_*.json") if "behaviour" not in p},
                           "behaviour": J(f"{A}/xhw_behaviour.json")}
    R["label_audit"] = J(f"{A}/label_audit/audit.json")
    json.dump(R, open(a.out, "w"), indent=1, default=jsonable)
    print(json.dumps({"H5": {k: [(r["model"], r["supported"]) for r in h5[k]] for k in ("gold", "uptake")},
                      "H6": [(r["model"], r["supported"]) for r in R["H6_probe_causal"]], "PR1": [(r["model"], r["claim"]) for r in pr1], "PR2": {t: v["claim_relational"] for t, v in pr2.items()},
                      "PR6": {t: v["claim_causal"] for t, v in pr6.items()}}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--analysis", required=True); ap.add_argument("--out", required=True)
    main(ap.parse_args())

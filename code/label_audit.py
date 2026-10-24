"""Human audit of the rule-B dependency labels (DESIGN 7.4).

sample  300 call pairs from the P1 extractions, stratified by model and rule-B label (150 positive, 150 negative overall,
        split evenly over models), random.Random(0). Writes a blinded sheet (shuffled; no model, label or rule shown) for
        each annotator and a separate key.
score   Cohen's kappa (yes / no / unclear, and yes / no only), the human label (the two annotators' agreed answer;
        disagreements go to an optional 'adjudicated' column, otherwise they are excluded and counted), precision and
        recall of rule B against it (unclear excluded), and, with --scores, the probe's AUROC against human labels.
  python label_audit.py sample --inputs P1_*.npz --out DIR [--n 300]
  python label_audit.py score --key DIR/key.csv --a DIR/sheet_A.csv --b DIR/sheet_B.csv [--scores analysis.json.scores.npz] --out OUT.json
  python label_audit.py selftest"""
import argparse, collections, csv, json, os, random, sys

QUESTION = "Does call j use information produced by call i (i.e. something in call i's output)? Answer yes, no or unclear."
COLS = ["item", "call_i_tool", "call_i_arguments", "call_i_output", "call_j_tool", "call_j_arguments", "answer", "note"]


def sample(a):
    import numpy as np
    pools = {}
    for path in a.inputs:
        M = json.loads(str(np.load(path, allow_pickle=True)["meta"]))
        pos, neg = [], []
        for t in M["trajs"]:
            B = {tuple(e) for e in t["B"]}
            for j in range(t["n_calls"]):
                for i in range(j):
                    (pos if (i, j) in B else neg).append((M["model"], t, i, j))
        pools[M["model"]] = (pos, neg)
    rng = random.Random(0); models = sorted(pools); half = a.n // 2; picked = []
    for lab, k in ((1, 0), (0, 1)):
        quota = [half // len(models) + (n < half % len(models)) for n in range(len(models))]
        for mdl, q in zip(models, quota):
            pool = pools[mdl][k]; picked += [(lab, x) for x in rng.sample(pool, min(q, len(pool)))]
    rng.shuffle(picked)
    os.makedirs(a.out, exist_ok=True)
    rows, key = [], []
    for n, (lab, (mdl, t, i, j)) in enumerate(picked):
        item = f"P{n + 1:03d}"
        rows.append({"item": item, "call_i_tool": t["tools"][i], "call_i_arguments": t["args"][i], "call_i_output": t["outputs"][i],
                     "call_j_tool": t["tools"][j], "call_j_arguments": t["args"][j], "answer": "", "note": ""})
        key.append({"item": item, "model": mdl, "instance_id": t["instance_id"], "arm": t["arm"], "i": i, "j": j, "rule_B": lab})
    for who in ("A", "B"):
        with open(os.path.join(a.out, f"sheet_{who}.csv"), "w", newline="") as f:
            f.write(f"# {QUESTION}\n"); w = csv.DictWriter(f, COLS); w.writeheader(); w.writerows(rows)
    with open(os.path.join(a.out, "key.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(key[0])); w.writeheader(); w.writerows(key)
    print(f"{len(rows)} items ({sum(k['rule_B'] for k in key)} rule-B positive) from {len(models)} models -> {a.out}")


def read_answers(path):
    with open(path) as f:
        lines = [l for l in f if not l.startswith("#")]
    return {r["item"]: r for r in csv.DictReader(lines)}


def kappa(x, y):
    cats = sorted(set(x) | set(y)); n = len(x)
    po = sum(a_ == b_ for a_, b_ in zip(x, y)) / n
    pe = sum((x.count(c) / n) * (y.count(c) / n) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def score(a):
    key = {r["item"]: r for r in csv.DictReader(open(a.key))}
    A, Bn = read_answers(a.a), read_answers(a.b)
    norm = lambda s: (s or "").strip().lower()
    items = sorted(i for i in key if norm(A[i]["answer"]) in ("yes", "no", "unclear") and norm(Bn[i]["answer"]) in ("yes", "no", "unclear"))
    xa, xb = [norm(A[i]["answer"]) for i in items], [norm(Bn[i]["answer"]) for i in items]
    yn = [(p, q) for p, q in zip(xa, xb) if p != "unclear" and q != "unclear"]
    human, cnt = {}, collections.Counter()
    for i, p, q in zip(items, xa, xb):
        if p == q: lab = p
        else:
            adj = norm(A[i].get("adjudicated") or Bn[i].get("adjudicated")); lab = adj if adj in ("yes", "no", "unclear") else None
            cnt["disagreement_" + ("adjudicated" if lab else "excluded")] += 1
        if lab: human[i] = lab
    tp_ = sum(1 for i, l in human.items() if l == "yes" and int(key[i]["rule_B"]))
    fp = sum(1 for i, l in human.items() if l == "no" and int(key[i]["rule_B"]))
    fn = sum(1 for i, l in human.items() if l == "yes" and not int(key[i]["rule_B"]))
    out = {"n_items": len(key), "n_answered_both": len(items), "kappa_3way": kappa(xa, xb),
           "kappa_yes_no": kappa([p for p, _ in yn], [q for _, q in yn]) if yn else None, "counts": dict(cnt),
           "human_label_counts": dict(collections.Counter(human.values())),
           "rule_B_precision": tp_ / max(tp_ + fp, 1), "rule_B_recall": tp_ / max(tp_ + fn, 1)}
    out["precision_below_0.8_major_limitation"] = out["rule_B_precision"] < 0.8
    if a.scores:   # probe AUROC against human labels on the audited pairs, per model
        import numpy as np
        from sklearn.metrics import roc_auc_score
        z = np.load(a.scores, allow_pickle=True); S = {}
        for mdl, iid, arm, i, j, s in zip(z["model"], z["instance_id"], z["arm"], z["i"], z["j"], z["score"]):
            S[(str(mdl), str(iid), str(arm), int(i), int(j))] = float(s)
        per = collections.defaultdict(lambda: ([], []))
        for it, l in human.items():
            k = key[it]; s_ = S.get((k["model"], k["instance_id"], k["arm"], int(k["i"]), int(k["j"])))
            if l != "unclear" and s_ is not None: per[k["model"]][0].append(s_); per[k["model"]][1].append(int(l == "yes"))
        out["probe_auroc_vs_human"] = {m: (roc_auc_score(y, s) if len(set(y)) == 2 else None, len(y)) for m, (s, y) in per.items()}
    json.dump(out, open(a.out, "w"), indent=1); print(json.dumps(out, indent=1))


def selftest():
    import tempfile, numpy as np
    d = tempfile.mkdtemp()
    for mdl in ("m1", "m2"):
        trajs = [{"instance_id": f"t{k}", "arm": "G", "n_calls": 4, "tools": ["grep"] * 4, "args": [f'{{"q": "a{k}{c}"}}' for c in range(4)],
                  "outputs": [f"out {k}{c}" for c in range(4)], "B": [[0, 1], [1, 3]]} for k in range(20)]
        np.savez(os.path.join(d, f"{mdl}.npz"), meta=json.dumps({"model": mdl, "trajs": trajs}))
    sample(argparse.Namespace(inputs=[os.path.join(d, "m1.npz"), os.path.join(d, "m2.npz")], out=d, n=20))
    key = list(csv.DictReader(open(os.path.join(d, "key.csv"))))
    assert len(key) == 20 and sum(int(k["rule_B"]) for k in key) == 10 and {k["model"] for k in key} == {"m1", "m2"}
    sheet = read_answers(os.path.join(d, "sheet_A.csv")); assert "rule_B" not in next(iter(sheet.values()))
    for who, flip in (("A", set()), ("B", {key[0]["item"]})):   # annotator B disagrees on one item
        rows = list(read_answers(os.path.join(d, "sheet_A.csv")).values())
        for r in rows:
            k = next(x for x in key if x["item"] == r["item"]); yes = bool(int(k["rule_B"])) != (r["item"] in flip)
            r["answer"] = "yes" if yes else "no"
        with open(os.path.join(d, f"sheet_{who}.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, COLS); w.writeheader(); w.writerows(rows)
    score(argparse.Namespace(key=os.path.join(d, "key.csv"), a=os.path.join(d, "sheet_A.csv"), b=os.path.join(d, "sheet_B.csv"),
                             scores=None, out=os.path.join(d, "audit.json")))
    r = json.load(open(os.path.join(d, "audit.json")))
    assert r["rule_B_precision"] == 1.0 and r["rule_B_recall"] == 1.0 and r["counts"] == {"disagreement_excluded": 1}, r
    assert 0.85 < r["kappa_yes_no"] < 0.95, r["kappa_yes_no"]   # 19/20 agreement on balanced labels -> kappa 0.9
    assert abs(kappa(["yes", "no"] * 5, ["yes", "no"] * 5) - 1) < 1e-9
    print("label audit selftest OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("sample"); p.add_argument("--inputs", nargs="+", required=True); p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=300)
    p = sp.add_parser("score"); [p.add_argument(f"--{k}", required=True) for k in ("key", "a", "b", "out")]; p.add_argument("--scores")
    sp.add_parser("selftest")
    a = ap.parse_args()
    {"sample": sample, "score": score, "selftest": lambda _: selftest()}[a.cmd](a)

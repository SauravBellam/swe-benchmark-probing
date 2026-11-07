"""Revision G (exploratory): does better localisation turn into more resolved issues?
One fixed repairer model is given the issue and the files a localiser submitted, under four conditions per task:
  G / ET   the first 3 distinct files the localiser submitted in that B1 arm (seed 1)
  oracle   the gold files (upper bound)        none   no files (lower bound; the repairer sees only the issue)
It writes SEARCH/REPLACE edits; they are applied to the base commit and turned into a patch, which the SWE-bench harness
(docker) runs against the task's tests. Outcome: resolved rate per condition; ET - G paired over tasks.
  python repair_check.py prepare --results B1_DIR/<localiser>/t07_seed1/results.jsonl --data test.parquet --n 100 --out tasks.json
  python repair_check.py gen --tasks tasks.json --data test.parquet --repos REPOS --url http://localhost:8000/v1 --model Qwen/Qwen3-32B-FP8 --out preds/
  python repair_check.py eval --preds preds/ --workers 8          (SWE-bench harness; docker; writes <cond>.report.json)
  python repair_check.py summary --preds preds/ --tasks tasks.json --out repair_summary.json
  python repair_check.py --selftest"""
import argparse, difflib, json, os, random, re, subprocess, sys, urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
CONDS = ("none", "G", "ET", "oracle")
FILE_CHARS, MAX_FILES = 24000, 3
PROMPT = """You are fixing a bug in a Python repository. Issue:
{issue}

Relevant files:
{files}

Write the fix as one or more edits in exactly this format (SEARCH must match the file text exactly, including indentation):
path/to/file.py
<<<<<<< SEARCH
old lines
=======
new lines
>>>>>>> REPLACE
Output only the edits."""
BLOCK = re.compile(r"^(\S+\.py)\s*\n<<<<<<< SEARCH\n(.*?)\n=======\n(.*?)\n>>>>>>> REPLACE", re.S | re.M)


def files_of(entries):
    """submitted entries 'path:Name' / 'path:line' -> first MAX_FILES distinct paths, in order"""
    out = []
    for e in entries or []:
        p = str(e).split(":", 1)[0].lstrip("./")
        if p.endswith(".py") and p not in out: out.append(p)
    return out[:MAX_FILES]


def apply_edits(files, text):
    """apply SEARCH/REPLACE blocks to {path: source}; -> (new files, n applied, n failed)"""
    new, ok, bad = dict(files), 0, 0
    for path, old, rep in BLOCK.findall(text):
        src = new.get(path)
        if src is not None and old in src: new[path] = src.replace(old, rep, 1); ok += 1
        else: bad += 1
    return new, ok, bad


def unified(old, new):
    """git-style patch of every changed file"""
    out = []
    for p in sorted(new):
        if old.get(p) == new[p]: continue
        a, b = old.get(p, "").splitlines(True), new[p].splitlines(True)
        if a and not a[-1].endswith("\n"): a[-1] += "\n"
        if b and not b[-1].endswith("\n"): b[-1] += "\n"
        out.append(f"diff --git a/{p} b/{p}\n" + "".join(difflib.unified_diff(a, b, f"a/{p}", f"b/{p}")))
    return "".join(out)


def prepare(a):
    import pandas as pd
    import hop_depth as hd
    data = {r["instance_id"]: r for r in pd.read_parquet(a.data).to_dict("records")}
    sub = {}
    for r in map(json.loads, open(a.results)):
        if r["arm"] in ("G", "ET") and r["instance_id"] in data: sub.setdefault(r["instance_id"], {})[r["arm"]] = files_of(r.get("submitted"))
    ids = sorted(t for t, v in sub.items() if "G" in v and "ET" in v); random.Random(0).shuffle(ids)
    tasks = []
    for t in ids[: a.n]:
        gold = sorted({f for f in re.findall(r"^diff --git a/(\S+) b/", data[t]["patch"], re.M) if f.endswith(".py")})
        tasks.append({"instance_id": t, "files": {"none": [], "G": sub[t]["G"], "ET": sub[t]["ET"], "oracle": gold[:MAX_FILES]}})
    json.dump({"localiser_results": a.results, "tasks": tasks}, open(a.out, "w"), indent=1); print(len(tasks), "tasks ->", a.out)


def chat(url, model, prompt):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0.0, "max_tokens": 4096,
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(url + "/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r: return json.load(r)["choices"][0]["message"]["content"] or ""


def gen(a):
    import pandas as pd
    import hop_depth as hd
    from concurrent.futures import ThreadPoolExecutor
    data = {r["instance_id"]: r for r in pd.read_parquet(a.data).to_dict("records")}
    T = json.load(open(a.tasks))["tasks"]; os.makedirs(a.out, exist_ok=True)
    done = {c: {json.loads(l)["instance_id"] for l in open(os.path.join(a.out, f"{c}.jsonl"))} if os.path.exists(os.path.join(a.out, f"{c}.jsonl")) else set() for c in CONDS}
    def one(t):
        inst = data[t["instance_id"]]; src = hd.load_files(os.path.join(a.repos, inst["repo"].replace("/", "__")), inst["base_commit"])
        recs = []
        for c in CONDS:
            if t["instance_id"] in done[c]: continue
            fs = {p: src[p] for p in t["files"][c] if p in src}
            shown = "\n\n".join(f"{p}\n```python\n{s[:FILE_CHARS]}\n```" for p, s in fs.items()) or "(none)"
            text = chat(a.url, a.model, PROMPT.format(issue=inst["problem_statement"][:6000], files=shown))
            new, ok, bad = apply_edits(fs, text)
            recs.append((c, {"instance_id": t["instance_id"], "model_name_or_path": f"repair-{c}", "model_patch": unified(fs, new),
                             "edits_applied": ok, "edits_failed": bad, "files_shown": list(fs)}))
        return recs
    with ThreadPoolExecutor(a.workers) as ex:
        for i, recs in enumerate(ex.map(one, T), 1):
            for c, r in recs:
                with open(os.path.join(a.out, f"{c}.jsonl"), "a") as f: f.write(json.dumps(r) + "\n")
            print(f"[{i}/{len(T)}]", flush=True)


def evaluate(a):
    """SWE-bench harness, one run per condition (needs docker and `pip install swebench`)"""
    for c in CONDS:
        p = os.path.abspath(os.path.join(a.preds, f"{c}.jsonl"))
        subprocess.run([sys.executable, "-m", "swebench.harness.run_evaluation", "--dataset_name", "princeton-nlp/SWE-bench",
                        "--split", "test", "--predictions_path", p, "--max_workers", str(a.workers), "--run_id", f"repair_{c}",
                        "--report_dir", os.path.abspath(a.preds)], check=True, cwd=a.preds)


def summary(a):
    import glob, numpy as np
    from analysis_behaviour import boot
    T = [t["instance_id"] for t in json.load(open(a.tasks))["tasks"]]; res = {}
    for c in CONDS:
        rep = sorted(glob.glob(os.path.join(a.preds, f"repair-{c}.repair_{c}.json")))
        res[c] = set(json.load(open(rep[-1])).get("resolved_ids", [])) if rep else None
    out = {"n_tasks": len(T), "resolved_rate": {c: (len(v & set(T)) / len(T) if v is not None else None) for c, v in res.items()}}
    if res["G"] is not None and res["ET"] is not None:
        d = np.array([float(t in res["ET"]) - float(t in res["G"]) for t in T]); out["ET_minus_G"] = boot(d, 10000)
    json.dump(out, open(a.out, "w"), indent=1); print(json.dumps(out, indent=1))


def selftest():
    files = {"pkg/a.py": "def f(x):\n    return x + 1\n", "pkg/b.py": "y = 2\n"}
    text = "pkg/a.py\n<<<<<<< SEARCH\n    return x + 1\n=======\n    return x + 2\n>>>>>>> REPLACE\n" \
           "pkg/b.py\n<<<<<<< SEARCH\nz = 3\n=======\nz = 4\n>>>>>>> REPLACE"
    new, ok, bad = apply_edits(files, text)
    assert (ok, bad) == (1, 1) and new["pkg/a.py"].endswith("x + 2\n") and new["pkg/b.py"] == files["pkg/b.py"]
    p = unified(files, new)
    assert p.startswith("diff --git a/pkg/a.py b/pkg/a.py\n--- a/pkg/a.py\n+++ b/pkg/a.py") and "-    return x + 1" in p and "pkg/b.py" not in p
    assert files_of(["./pkg/a.py:f", "pkg/a.py:12", "pkg/c.py:g", "README.md", "pkg/d.py", "pkg/e.py"]) == ["pkg/a.py", "pkg/c.py", "pkg/d.py"]
    print("repair_check selftest OK")


if __name__ == "__main__":
    if "--selftest" in sys.argv: selftest(); sys.exit()
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["prepare", "gen", "eval", "summary"])
    for x in ("--results", "--data", "--tasks", "--repos", "--url", "--model", "--preds", "--out"): ap.add_argument(x)
    ap.add_argument("--n", type=int, default=100); ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    {"prepare": prepare, "gen": gen, "eval": evaluate, "summary": summary}[a.cmd](a)

"""How often do agents chain graph expansions? Exploratory runs on SWE-bench Verified (development data; EXPLORATION.md).

An episode "chains" if it contains a graph_neighbors call whose entity was returned by the previous graph_neighbors
call of the same episode and is not simply the entity that call expanded. Episodes are the greedy T and ET runs of
Qwen3-4B-Instruct-2507, Qwen3-8B and Qwen3-32B (FP8) on all 500 Verified tasks.

  python chaining.py                       reads graph_neighbors_calls.jsonl.gz, prints and writes chaining.json
  python chaining.py --extract TRACES_DIR  rebuilds graph_neighbors_calls.jsonl.gz from the exploration's trace files
  python chaining.py --selftest
"""
import argparse, collections, gzip, json, os, re

HERE = os.path.dirname(os.path.abspath(__file__))
CALLS = os.path.join(HERE, "graph_neighbors_calls.jsonl.gz")
RUNS = {   # exploration trace files, in order; a corrected rerun of an episode replaces the earlier row
    "Qwen3-4B": ["tool_ablation_2b_fixed_traces.jsonl", "b1_qwen3-4b_340/traces.jsonl"],
    "Qwen3-8B": ["step2c_qwen3-8b_traces.jsonl", "b1_qwen3-8b_340/traces.jsonl"],
    "Qwen3-32B": ["a4_qwen3-32b_fixed/traces.jsonl"],
}
SUBSET_FILES = {"tool_ablation_2b_fixed_traces.jsonl", "step2c_qwen3-8b_traces.jsonl"}   # the 160-task depth-balanced subset
EDGE = re.compile(r"^\[hop \d+\]\s+(\S+)\s+--[^>]*-->\s+(\S+)")


def gn_calls(messages):
    """[entity, hops, output] of every graph_neighbors call of one episode, in order."""
    out, pending = [], {}
    for m in messages:
        if m.get("role") == "assistant":
            for tc in m.get("tool_calls") or []:
                f = tc.get("function", {})
                if f.get("name") == "graph_neighbors":
                    try: a = json.loads(f.get("arguments") or "{}")
                    except Exception: a = {}
                    if not isinstance(a, dict): a = {}
                    pending[tc.get("id")] = (str(a.get("entity", "")), a.get("hops"))
        elif m.get("role") == "tool" and m.get("tool_call_id") in pending:
            ent, hops = pending.pop(m["tool_call_id"])
            out.append([ent, hops, m.get("content") or ""])
    return out


def extract(traces_dir):
    n = 0
    with gzip.open(CALLS, "wt") as fh:
        for model, files in RUNS.items():
            rows = {}
            for f in files:
                for line in open(os.path.join(traces_dir, f)):
                    d = json.loads(line)
                    if d["arm"] in ("T", "ET"):
                        rows[(d["instance_id"], d["arm"])] = {"model": model, "instance_id": d["instance_id"], "arm": d["arm"],
                                                              "source": f, "calls": gn_calls(d["messages"])}
            for k in sorted(rows):
                fh.write(json.dumps(rows[k]) + "\n"); n += 1
    print(f"wrote {n} episodes to {CALLS}")


def same(a, b):   # the tool accepts a node id or a unique suffix of one
    return bool(a) and bool(b) and (a == b or a.endswith(b) or b.endswith(a))


def printed_ids(output):
    ids = set()
    for line in output.splitlines():
        g = EDGE.match(line.strip())
        if g: ids.update(g.groups())
    return ids


def episode(calls):
    """(chained, later calls, later calls that re-expand the entity just expanded)"""
    chained, later, reexp = False, 0, 0
    for (pe, _, pout), (e, _, _) in zip(calls, calls[1:]):
        later += 1
        if same(e, pe): reexp += 1
        elif any(same(e, i) for i in printed_ids(pout)): chained = True
    return chained, later, reexp


def summarise(rows):
    n = len(rows); c = collections.Counter(); later = reexp = ncalls = hops2 = 0
    for r in rows:
        ch, l, x = episode(r["calls"]); c[r["arm"], "n"] += 1; c[r["arm"], "chained"] += ch
        later += l; reexp += x; ncalls += len(r["calls"]); hops2 += sum(str(h) == "2" for _, h, _ in r["calls"])
    tot = c["T", "chained"] + c["ET", "chained"]
    return {"episodes_T_ET": n, "tasks": len({r["instance_id"] for r in rows}),
            "episodes_with_a_graph_neighbors_call": round(sum(bool(r["calls"]) for r in rows) / n, 3),
            "chained_episodes": tot, "chained_share_T_ET": round(tot / n, 3),
            "chained_share_T": round(c["T", "chained"] / c["T", "n"], 3), "chained_share_ET": round(c["ET", "chained"] / c["ET", "n"], 3),
            "graph_neighbors_calls": ncalls, "share_of_calls_with_hops_2": round(hops2 / max(ncalls, 1), 3),
            "share_of_later_calls_re_expanding_the_same_entity": round(reexp / max(later, 1), 3)}


def selftest():
    o1 = "[hop 1] a.py:A --contains--> a.py:A.f  def f(self)\n[hop 1] a.py:A --contained by--> a.py"
    assert printed_ids(o1) == {"a.py:A", "a.py:A.f", "a.py"}
    assert episode([["A", 1, o1], ["a.py:A.f", 1, ""]])[0] is True          # follows a returned node
    assert episode([["A", 1, o1], ["A.f", 1, ""]])[0] is True               # unique suffix of a returned node
    assert episode([["a.py:A", 1, o1], ["a.py:A", 2, ""]]) == (False, 1, 1)   # re-expansion is not a chain
    assert episode([["A", 1, o1], ["b.py:B", 1, ""]])[0] is False           # unrelated entity
    assert episode([["A", 1, o1]]) == (False, 0, 0)
    print("chaining selftest OK")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--extract"); ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest: return selftest()
    if a.extract: extract(a.extract)
    rows = [json.loads(l) for l in gzip.open(CALLS, "rt")]
    res = {"definition": "share of T/ET episodes with a graph_neighbors call whose entity was returned by the previous "
                         "graph_neighbors call (re-expanding the same entity does not count)",
           "all_500_tasks": {}, "subset_160_tasks": {}}
    for model in RUNS:
        mr = [r for r in rows if r["model"] == model]
        res["all_500_tasks"][model] = summarise(mr)
        sub = [r for r in mr if r["source"] in SUBSET_FILES]
        if sub: res["subset_160_tasks"][model] = summarise(sub)
    json.dump(res, open(os.path.join(HERE, "chaining.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

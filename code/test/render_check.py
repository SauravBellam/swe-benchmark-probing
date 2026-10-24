"""Replay render check on real trajectories (tokenizer only, CPU): for every assistant turn, the generation-time prompt
size must equal the harness's logged prompt_tokens, the views must be prefix-consistent, and the replayed turn must hold
one call boundary per logged tool call.
  python test/render_check.py MODEL TRACES RESULTS [N]"""
import collections, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from transformers import AutoTokenizer
import tooldag_probe as tp

model, traces, results = sys.argv[1:4]; N = int(sys.argv[4]) if len(sys.argv) > 4 else 200
fam = tp.family_of(model); tok = AutoTokenizer.from_pretrained(model)
end_id = tok.convert_tokens_to_ids(tp.FAMILY[fam]["call_end"])
res = {(r["instance_id"], r["arm"]): r for r in map(json.loads, open(results))}
check, turns = collections.Counter(), collections.Counter()
for n, line in enumerate(open(traces)):
    if n >= N: break
    t = json.loads(line)
    prep = tp.prepare(tok, t, res.get((t["instance_id"], t["arm"])), fam, False, False, end_id, check)
    if prep is None: continue
    for k, Hk, turn, nG, ng in prep[0]:
        names = [c["function"]["name"] for c in t["messages"][k].get("tool_calls") or []]
        ends = [i for i, x in enumerate(turn) if x == end_id and i + 1 < len(turn)] if names else []
        turns["boundaries_ok" if len(ends) == len(names) else "boundaries_bad"] += 1
print(model, dict(check), dict(turns))
assert check["prompt_mismatch"] == 0 and check["dropped_render"] == 0 and turns["boundaries_bad"] == 0, "render check FAILED"
print("render check OK")

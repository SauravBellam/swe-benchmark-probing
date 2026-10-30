"""Edge-case tests for every component (CPU, seconds; no model weights). Each test names the edge case it pins down.
The replay logic is tested with a miniature tokenizer that reproduces the two template behaviours found in the build:
Qwen3 keeps the empty think block on the LAST assistant turn; Gemma 4 closes a model turn holding text + tool calls with
an extra token only while it is the last message (the history is not append-only).
  python test/edge_cases.py"""
import json, math, os, random, sys, tempfile, traceback
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))
import numpy as np
import tooldag_probe as tp
import tooldag_causal as tc
import analysis_behaviour as ab
import loc_agent as la
import label_audit as lau
import models as MD
import report as rp
import runner as rn
import testset as ts

TESTS = []
def test(f): TESTS.append(f); return f
nan = lambda x: isinstance(x, float) and math.isnan(x)


class FakeTok:
    """miniature chat template. qwen: generation prompt <assistant><think/>, the LAST assistant message keeps <think/>;
    gemma: no generation prompt after a tool response, and `rewrite` <close> tokens end the history only while the last
    non-tool message is an assistant turn with text + calls. Arguments must arrive as objects (as vLLM sends them)."""
    def __init__(self, mode, rewrite=0): self.mode, self.rewrite, self.vocab = mode, rewrite, {}
    def tid(self, s): return self.vocab.setdefault(s, 100 + len(self.vocab))
    def convert_tokens_to_ids(self, s): return self.tid(s)
    def decode(self, ids): inv = {v: k for k, v in self.vocab.items()}; return " ".join(inv.get(i, "?") for i in ids)
    def words(self, c):
        if isinstance(c, list): c = " ".join(p.get("text", "") for p in c)
        return [self.tid(w) for w in str(c or "").split()]
    def apply_chat_template(self, msgs, tools=None, enable_thinking=False, tokenize=True, add_generation_prompt=False):
        ids = [self.tid("<bos>")]; nontool = [m for m in msgs if m["role"] != "tool"]
        for i, m in enumerate(msgs):
            if m["role"] == "tool":
                ids += [self.tid("<resp>")] + self.words(m.get("content")) + [self.tid("</resp>")]; continue
            ids.append(self.tid("<" + m["role"] + ">"))
            if m["role"] == "assistant" and self.mode == "qwen" and i == len(msgs) - 1: ids.append(self.tid("<think/>"))
            ids += self.words(m.get("content"))
            for c in m.get("tool_calls") or []:
                a = c["function"]["arguments"]; assert isinstance(a, dict), "arguments must be objects"
                ids += [self.tid("<call>"), self.tid(c["function"]["name"])] + [self.tid(f"{k}={v}") for k, v in sorted(a.items())] + [self.tid("</call>")]
            if m["role"] == "assistant": ids.append(self.tid("<eot>"))
        last = nontool[-1] if nontool else {}
        if self.rewrite and last.get("role") == "assistant" and last.get("content") and last.get("tool_calls"):
            ids += [self.tid(f"<close{k}>") for k in range(self.rewrite)]
        if add_generation_prompt:
            if self.mode == "qwen": ids += [self.tid("<assistant>"), self.tid("<think/>")]
            elif msgs[-1]["role"] != "tool": ids.append(self.tid("<assistant>"))
        return {"input_ids": ids}


def call(cid, name, **args): return {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def traj(content_first=None):
    return [{"role": "system", "content": "sys"}, {"role": "user", "content": "Issue: parse_duration fails"},
            {"role": "assistant", "content": content_first, "tool_calls": [call("1", "grep", pattern="parse_duration")]},
            {"role": "tool", "tool_call_id": "1", "content": "django/utils/dateparse.py:124: def parse_duration"},
            {"role": "assistant", "tool_calls": [call("2", "read_file", path="django/utils/dateparse.py"), call("3", "grep", pattern="standard_duration_re")]},
            {"role": "tool", "tool_call_id": "2", "content": "124 def parse_duration(value): standard_duration_re"},
            {"role": "tool", "tool_call_id": "3", "content": "django/utils/dateparse.py:29: standard_duration_re"},
            {"role": "assistant", "tool_calls": [call("4", "submit", locations=["django/utils/dateparse.py:parse_duration"])]},
            {"role": "tool", "tool_call_id": "4", "content": "submitted"}]


# ------------------------------------------------------------------ replay
@test
def server_msgs_argument_forms():
    m = [{"role": "assistant", "content": None, "tool_calls": [
        {"id": "a", "function": {"name": "grep", "arguments": '{"pattern": "x"}'}}, {"id": "b", "function": {"name": "grep", "arguments": ""}},
        {"id": "c", "function": {"name": "grep", "arguments": "{not json"}}, {"id": "d", "function": {"name": "grep", "arguments": None}},
        {"id": "e", "function": {"name": "grep", "arguments": {"pattern": "y"}}}]}, {"role": "tool", "tool_call_id": "a", "content": "out"}]
    q = tp.server_msgs(m, "qwen"); args = [c["function"]["arguments"] for c in q[0]["tool_calls"]]
    assert args == [{"pattern": "x"}, {}, {}, {}, {"pattern": "y"}], args
    assert q[1]["content"] == "out" and q[0]["content"] is None            # qwen: string content untouched; None stays None
    g = tp.server_msgs(m, "gemma"); assert g[1]["content"] == [{"type": "text", "text": "out"}] and g[0]["content"] is None
    assert m[0]["tool_calls"][0]["function"]["arguments"] == '{"pattern": "x"}', "input must not be mutated"


@test
def logged_steps_one_entry_per_request():
    row = {"steps": [{"step": 1, "prompt_tokens": 50, "tool": "a"}, {"step": 0, "prompt_tokens": 10}, {"step": 1, "prompt_tokens": 50, "tool": "b"},
                     {"step": 2, "scripted": True, "tool": "graph_neighbors"}, {"step": 3, "error": "boom"}]}
    assert [s["step"] for s in tp.logged_steps(row)] == [0, 1]             # duplicates, scripted and error steps dropped; sorted
    assert tp.logged_steps(None) == [] and tp.logged_steps({}) == []


@test
def views_qwen_single_think_block():
    tok = FakeTok("qwen"); V = tp.views(tok, traj(), [], "qwen")
    think = tok.tid("<think/>")
    assert len(V) == 3 and all(turn.count(think) == 1 for _, _, turn, _, _ in V), "exactly one think block per replayed turn"
    for k, Hk, turn, nG, ng in V:
        assert ng == 2 and turn[:2] == [tok.tid("<assistant>"), think] and nG == len(Hk) + 2


@test
def views_gemma_history_rewrite():
    tok = FakeTok("gemma", rewrite=1); V = tp.views(tok, traj("Let me search."), [], "gemma")
    k, Hk, turn, nG, ng = V[1]                                            # turn after the text + call turn: history rewritten
    assert Hk[-1] == tok.tid("<close0>") and turn[0] == tok.tid("<assistant>") and ng == 0
    try:
        tp.views(FakeTok("gemma", rewrite=tp.REWRITE_MAX + 2), traj("Let me search."), [], "gemma"); raise AssertionError("must raise")
    except tp.RenderError: pass                                           # a larger rewrite is not accepted


@test
def prepare_exact_and_canonical_and_foreign():
    tok = FakeTok("qwen"); msgs = traj(); end = tok.tid("</call>"); eot = tok.tid("<eot>")
    V = tp.views(tok, msgs, [], "qwen")
    steps = []
    for n, (k, Hk, turn, nG, ng) in enumerate(V):                        # one step entry per call, as the harness logs them
        gen = turn[ng:-1]                                                 # stop token not returned: ids end at the call end marker
        for c in msgs[k]["tool_calls"]:
            steps.append({"step": n, "prompt_tokens": nG, "completion_token_ids": gen, "completion_logprobs": [-.1] * len(gen), "tool": c["function"]["name"]})
    t = {"instance_id": "x", "arm": "G", "messages": msgs}
    import collections
    ck = collections.Counter(); W, mode, lps = tp.prepare(tok, t, {"steps": steps}, "qwen", False, False, end, ck)
    assert mode == "exact" and ck["prompt_match"] == 3 and ck["prompt_mismatch"] == 0, ck
    assert [w[2] for w in W] == [v[2] for v in V], "exact turn (+ appended stop) must equal the canonical turn here"
    assert all(w[2][-1] == eot for w in W)
    steps2 = [dict(s, completion_token_ids=None) for s in steps]; ck = collections.Counter()
    assert tp.prepare(tok, t, {"steps": steps2}, "qwen", False, False, end, ck)[1] == "canonical"
    steps3 = [dict(s, prompt_tokens=s["prompt_tokens"] + 1) for s in steps]; ck = collections.Counter()
    tp.prepare(tok, t, {"steps": steps3}, "qwen", False, False, end, ck); assert ck["prompt_mismatch"] == 3
    ck = collections.Counter(); assert tp.prepare(tok, t, None, "qwen", False, True, end, ck)[1] == "foreign" and not ck["prompt_match"]


@test
def exact_turn_stop_token_cases():
    turn = [1, 2, 9, 7, 8]; end = 9                                       # gtail [1, 2], call ... 9 (end), 7 8 (template tail)
    assert tp.exact_turn(turn, 2, [5, 9], end) == [1, 2, 5, 9, 7, 8]      # stop token missing: template tail appended
    assert tp.exact_turn(turn, 2, [5, 9, 7], end) == [1, 2, 5, 9, 7]      # stop token present: unchanged
    assert tp.exact_turn([1, 2, 6], 2, [6], end) == [1, 2, 6]             # no call in the turn: unchanged


@test
def lcp_and_crop():
    assert tp.lcp([1, 2, 3], [1, 2, 4, 5]) == 2 and tp.lcp([], [1]) == 0 and tp.lcp([1, 2], [1, 2]) == 2
    class C:
        def __init__(self, n): self.n = n
        def get_seq_length(self): return self.n
        def crop(self, k): assert k < 0; self.n += k
    c = C(5); tp.crop_to(c, 9); assert c.n == 5; tp.crop_to(c, 3); assert c.n == 3; tp.crop_to(c, 0); assert c.n == 0


@test
def alt_position_skips_closers():
    tok = FakeTok("qwen"); E = tok.tid("</call>")
    turn = [tok.tid("x"), tok.tid("value"), tok.tid("}"), tok.tid('"'), E, tok.tid("<eot>")]
    assert tp.alt_positions(tok, turn, [4]) == [1]


@test
def family_and_keys():
    assert tp.family_of("google/gemma-4-E2B-it") == "gemma" and tp.family_of("/x/gemma-4-12b-tiny") == "gemma" and tp.family_of("Qwen/Qwen3-4B") == "qwen"
    assert tp.traj_key({"instance_id": "a", "arm": "G"}) == ("a", "G") and tp.traj_key({"instance_id": "a", "arm": "G", "source": "m"}) == ("a", "G", "m")
    assert tp.traj_key({"instance_id": "a", "arm": "G", "source": None}) == ("a", "G")


# ------------------------------------------------------------------ labels
@test
def calls_and_sites_align():
    m = traj(); m.insert(4, {"role": "user", "content": "Use a tool."})            # nudge
    m[5]["tool_calls"].append(call("5", "list_dir", path=""))                        # an unanswered call
    issue, ans, nudged = tp.calls_of(m); _, allc, _ = tp.calls_of(m, keep_unanswered=True)
    assert nudged and [c[0] for c in ans] == ["grep", "read_file", "grep"] and [c[0] for c in allc] == ["grep", "read_file", "grep", "list_dir"]
    s = tc.call_sites(m); assert len(s) == len(ans) and [x[3] for x in s] == ["grep", "read_file", "grep"] and [x[1] for x in s] == [0, 0, 1]


@test
def oracle_rules():
    assert tp.str_values("{not json") == [] and tp.str_values('{"a": "abc"}') == []           # short values ignored
    assert tp.str_values('{"a": ["path/x.py", {"b": " sym_name "}]}') == ["path/x.py", "sym_name"]  # nested, stripped
    assert not tp.edge_B("found foo_bar here", '{"q": "foo_bar"}', "issue mentions foo_bar")    # value also in the issue
    assert tp.edge_B("found foo_bar: here", '{"q": "foo_bar"}', "")                            # followed by ':' is a token end
    assert not tp.edge_B("xfoo_bar", '{"q": "foo_bar"}', "")                                   # not token-bounded
    A, B, TR = tp.oracle("", [("g", '{"q": "aaaa"}', "bbbb"), ("g", '{"q": "bbbb"}', "cccc"), ("g", '{"q": "cccc"}', "")])
    assert B == {(0, 1), (1, 2)} and TR == {(0, 2)}


@test
def lexical_and_witness_empty():
    assert tp.lex_features("", '{"a": "b"}') == [0.0, 0.0, 0.0]
    assert tp.witness("x path/a.py y", '{"p": "path/a.py"}', "") == (9, 0) and tp.witness("x path/a.py y", '{"p": "path/a.py"}', "path/a.py") == (0, 9)


# ------------------------------------------------------------------ probe statistics
def D_(y, ti, i, other, tool_j, g=None):
    n = len(y)
    return SimpleNamespace(y=np.array(y), ti=np.array(ti), i=np.array(i), other=np.array(other), tool_j=np.array(tool_j),
                           tool_i=np.array(["g"] * n), g=np.array(g or ["t"] * n), I=np.arange(n), J=np.arange(n))


@test
def matching_auc_cases():
    D = D_([1, 0, 1, 0], [0, 0, 1, 1], [0, 0, 0, 0], [False, True, False, True], ["grep", "grep", "grep", "read_file"])
    s = np.array([.9, .1, .2, .8])
    assert tp.matching_auc(s, D) == 0.5                                   # group 0: 1/1, group 1: 0/1
    assert tp.matching_auc(s, D, same_tool=True) == 1.0                   # group 1's only negative is another tool type
    assert tp.matching_auc(s, D, np.array([0, 1, 0, 1]), np.array([0, 0, 1, 1])) == 1.0   # drawn copies form their own groups
    assert nan(tp.matching_auc(s, D_([1, 0], [0, 0], [0, 0], [False, False], ["g", "g"]))) # no eligible negatives -> nan


@test
def corrected_t_cases():
    m, ci, p = tp.corrected_t([0.1]); assert nan(m) and nan(p)            # fewer than 2 values
    m, ci, p = tp.corrected_t([.2, .2, .2]); assert abs(m - .2) < 1e-12 and ci == [m, m] and p == 0.0   # zero variance (up to rounding)
    assert tp.corrected_t([0.0, 0.0])[2] == 1.0                              # zero variance at zero
    m, ci, p = tp.corrected_t([-.1, .1] * 10); assert abs(m) < 1e-12 and p > .9
    m, ci, p = tp.corrected_t([.1, float("nan"), .3]); assert abs(m - .2) < 1e-12   # NaN folds ignored
    m1, ci1, _ = tp.corrected_t([0.0, .1, .2, .3] * 5, k=10)               # the correction widens the naive interval
    se_naive = np.std([0.0, .1, .2, .3] * 5, ddof=1) / math.sqrt(20)
    assert (ci1[1] - ci1[0]) / 2 > 1.9 * se_naive * math.sqrt(1 + 20 / 9) * .95


@test
def bootstrap_and_strata_degenerate():
    g = np.array(["a", "a", "b"])
    assert all(nan(x) for x in tp.cluster_boot(lambda sel, cid: float("nan"), g, reps=20))
    ci, p = tp.cluster_boot(lambda sel, cid: float("nan"), g, reps=20, with_p=True); assert nan(p)
    ci, p = tp.cluster_boot(lambda sel, cid: 1.0, g, reps=50, with_p=True); assert ci == [1.0, 1.0] and p == 0.02   # floored at 1/reps
    y = np.array([1, 0, 1, 0]); s = np.array([.9, .1, .8, .2]); st = np.array(["x", "x", "y", "y"])
    assert nan(tp.pooled_within(s, y, st, [])) and tp.pooled_within(s, y, st, ["x", "y"]) == 1.0
    assert nan(tp.pooled_within(s, np.array([1, 1, 0, 0]), st, ["x"]))     # a stratum with one class only is skipped


@test
def within_traj_perm_preserves_cells():
    rng = np.random.default_rng(0); n = 40
    D = SimpleNamespace(y=rng.integers(0, 2, n), ti=np.repeat(np.arange(4), 10), tool_i=np.array(["g", "r"] * 20), tool_j=np.array(["g"] * 20 + ["r"] * 20))
    y2 = tp.within_traj_perm(D, rng)
    for key in {(a, b, c) for a, b, c in zip(D.ti, D.tool_i, D.tool_j)}:
        m = (D.ti == key[0]) & (D.tool_i == key[1]) & (D.tool_j == key[2]); assert y2[m].sum() == D.y[m].sum()


@test
def folds_partition_tasks():
    D = SimpleNamespace(g=np.array(["a", "a", "b", "c", "c", "c"]), I=np.arange(6), y=np.zeros(6))
    F = tp.folds(D, k=10)                                                 # fewer tasks than folds
    assert len(F) == 3 and sorted(np.concatenate([te for _, te in F]).tolist()) == list(range(6))
    for tr, te in F: assert not set(D.g[tr]) & set(D.g[te])
    assert all(sorted(np.concatenate([te for _, te in tp.folds(D, seed=r)]).tolist()) == list(range(6)) for r in range(5))   # every repetition partitions


# ------------------------------------------------------------------ PR5 / PR6
@test
def perturbation_cases():
    assert tc.replace_bounded("xa/b.py a/b.py:3 a/b.pyc", "a/b.py", "c/d.py") == "xa/b.py c/d.py:3 a/b.pyc"
    nodes = {"a/b.py": ("file", "b", "a/b.py", 1, 9)}
    assert tc.swap_value("a/b.py", nodes, "a/b.py", random.Random(0)) is None   # no other file: no swap
    m = traj(); s = tc.call_sites(m)
    assert tc.perturbed(m, s[1], "struct")[5]["content"] == "no such file: django/utils/dateparse.py"
    s0 = (s[0][0], s[0][1], s[0][2], "read_file", {}); assert tc.perturbed(m, s0, "struct")[3]["content"] == "no such file: "   # no path argument
    s1 = (s[0][0], s[0][1], s[0][2], "unknown_tool", {}); assert tc.perturbed(m, s1, "struct")[3]["content"] == "no matches"
    assert tc.witness_value("nothing shared", '{"q": "abcd"}', "") is None


@test
def value_span_and_signflip():
    tok = FakeTok("qwen"); turn = [tok.tid(w) for w in "call grep path/x.py end".split()]
    assert tc.value_span(tok, turn, 0, 4, "path/x.py") == (2, 3) and tc.value_span(tok, turn, 0, 4, "zzz") is None
    assert tc.signflip_p([0.0, 0.0, 0.0]) == 1.0 and tc.signflip_p([1.0] * 12, reps=2000) < 0.01
    assert tc.find_nth([], 5, 0) is None


# ------------------------------------------------------------------ behaviour
NODES = {"a/b.py": ("file", "b", "a/b.py", 1, 99), "a/b.py:C": ("class", "C", "a/b.py", 1, 10), "a/b.py:C.m": ("function", "m", "a/b.py", 3, 5),
         "a/b.py:f": ("function", "f", "a/b.py", 12, 20)}
SPANS = {"a/b.py": [(1, 10, "a/b.py:C"), (3, 5, "a/b.py:C.m"), (12, 20, "a/b.py:f")]}


@test
def canonical_repair_cases():
    R = lambda s, n=NODES: ab.repair(s, n, SPANS)
    assert R("./a/b.py:4") == "a/b.py:C.m" and R("/a/b.py:15") == "a/b.py:f"          # line numbers, path normalisation
    assert R("a/b.py:C::m") == "a/b.py:C.m" and R("a/b.py:f(x, y)") == "a/b.py:f"       # '::' and argument lists
    assert R("a/b.py:m") == "a/b.py:C.m"                                                  # unique short name
    amb = dict(NODES, **{"a/b.py:D.m": ("function", "m", "a/b.py", 30, 31)}); assert R("a/b.py:m", amb) == "a/b.py:m"   # ambiguous: unchanged
    assert R("x/y.py:foo") == "x/y.py:foo" and R("a/b.py") == "a/b.py" and R("a/b.py:999") == "a/b.py"   # unknown file; file only; no enclosing def


@test
def fscore_cases():
    assert ab.fscore(["a/b.py:C"], ["a/b.py:C.m"]) == 1.0 and ab.fscore(["a/b.py:C"], ["a/b.py:C.m"], exact=True) == 0.0
    assert ab.fscore(["a/b.py"], ["a/b.py"]) is None                                       # no function-level gold
    assert ab.fscore([f"a/b.py:g{k}" for k in range(10)] + ["a/b.py:f"], ["a/b.py:f"]) == 0.0   # beyond the top 10
    assert ab.fscore(["a/b.py"] * 20 + ["a/b.py:f"], ["a/b.py:f"]) == 1.0                  # file-only entries do not use up the 10
    assert ab.fscore(None, ["a/b.py:f"]) == 0.0


@test
def episode_flags():
    G = lambda iid: None
    r = {"instance_id": "x", "submitted": None, "gold": ["a.py:f"], "n_steps": 30, "func_acc10": 0.0,
         "steps": [{"step": 29, "error": "This model's maximum context length is 32768 tokens"}]}
    e = ab.episode(r, G); assert e["no_submit"] and e["step_cap"] and e["overflow"] and e["graph_missing"] and e["invalid_share"] is None
    e = ab.episode({**r, "submitted": ["a.py:f"], "n_steps": 3, "steps": []}, G); assert not e["no_submit"] and not e["step_cap"] and e["canonical"] == 1.0


@test
def run_name_parsing_roundtrip():
    d = tempfile.mkdtemp()
    for block, run in (("B4", rn.run_name("t07_seed5", "p1", False)), ("B5", rn.run_name("t07_seed2", "main", True)), ("B1", rn.run_name("t07_seed3", "main", False))):
        p = os.path.join(d, block, "qwen3-4b", run); os.makedirs(p)
        open(os.path.join(p, "results.jsonl"), "w").write(json.dumps({"instance_id": "django__django-1", "arm": "G", "gold": ["a.py:f"],
                                                                      "submitted": ["a.py:f"], "func_acc10": 1.0, "steps": []}) + "\n")
    D = ab.load(d, None); got = {(r.block, r.dec, r.variant, r.think) for r in D.itertuples()}
    assert got == {("B4", "t07_seed5", "p1", False), ("B5", "t07_seed2", "main", True), ("B1", "t07_seed3", "main", False)}, got


@test
def no_greedy_runs_anywhere():
    for b, (_, _, decs, _, _) in rn.BLOCKS.items():
        assert all(d.startswith("t07_seed") for d in decs), (b, decs)   # batched greedy decoding is not reproducible
    assert rn.BLOCKS["B1"][2] == [f"t07_seed{s}" for s in range(1, 6)] and ts.N_EXT == 750


@test
def json_types_are_real():   # Holm results and flags must be Python values, not numpy scalars written as strings
    adj = ab.holm([0.01, 0.2]); assert all(type(x) is float for x in adj)
    assert json.loads(json.dumps({"s": np.bool_(False), "f": np.float64(.5)}, default=ab.jsonable)) == {"s": False, "f": 0.5}


@test
def placebo_arm():
    assert la.ARMS["PL"] == la.ARMS["ET"] and rn.BLOCKS["B7"][1] == "PL" and len(rn.BLOCKS["B7"][0]) == 9


@test
def stats_small_cases():
    b = ab.boot([0.5], reps=200); assert b["delta"] == 0.5 and b["ci95"] == [0.5, 0.5]
    assert np.allclose(ab.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06]) and ab.holm([]) == []   # step-down, monotone
    assert ab.G_FLOOR == 0.05


# ------------------------------------------------------------------ data, audit, runner, registry, harness, report
@test
def quotas_and_draw():
    q = ts.quotas({"a": 1, "b": 1, "c": 1}, 2); assert q == {"a": 1, "b": 1, "c": 0}       # equal remainders: alphabetical
    assert sum(ts.quotas({"x": 619, "y": 3}, 500).values()) == 500
    assert ts.candidates({"r": ["b", "a"]}) == ts.candidates({"r": ["a", "b"]})


@test
def kappa_cases():
    assert lau.kappa(["yes"] * 4, ["yes"] * 4) == 1.0 and lau.kappa(["yes", "no"] * 2, ["no", "yes"] * 2) == -1.0


@test
def scheduler_cases():
    log = os.path.join(tempfile.mkdtemp(), "jobs.jsonl"); ran = []
    J = [("big", 3, [], lambda g, p: ran.append("big")), ("after_big", 1, ["big"], lambda g, p: ran.append("after_big")),
         ("cpu", 0, [], lambda g, p: ran.append("cpu")), ("two", 2, ["cpu"], lambda g, p: ran.append(("two", tuple(sorted(g)))))]
    done, failed = rn.schedule(J, [0, 1], log)
    assert failed == {"big", "after_big"} and done == {"cpu", "two"} and ("two", (0, 1)) in ran and "big" not in ran
    assert "needs 3 GPUs" in open(log).read()


@test
def registry_cases():
    assert all(MD.MODELS[t][4] == 1 for t in MD.MODELS)   # one RTX PRO 6000: no model is split across GPUs
    a = MD.vllm_args("qwen3-32b-fp8", 8000, .85); assert "--tensor-parallel-size" not in a and "hermes" in a
    g = MD.vllm_args("gemma-e2b", 8000, .85); assert "gemma4" in g and "--tensor-parallel-size" not in g
    assert len(MD.STUDY) == 9 and "qwen3-14b-fp8" not in MD.STUDY and MD.tag_of("Qwen/Qwen3-4B") == "qwen3-4b"


@test
def harness_cases():
    assert la._token_ids({"logprobs": None}) == (None, None) and la._token_ids({}) == (None, None)
    assert la._token_ids({"logprobs": {"content": [{"token": "abc", "logprob": -1}]}}) == (None, None)
    assert la._token_ids({"logprobs": {"content": [{"token": "token_id:5", "logprob": -0.123456}]}}) == ([5], [-0.12346])
    s = la.score([], {"a.py:f"}, ["a.py"]); assert s["func_acc10"] == 0.0 and s["file_acc5"] == 0.0
    assert la.score(["a.py"], {"a.py"}, ["a.py"])["func_acc10"] is None


@test
def report_slope_cases():
    assert rp.wls_slope([1, 1, 1], [.1, .2, .3], [.1] * 3)["slope"] is None
    assert abs(rp.wls_slope([0, 1, 2], [0, 1, 2], [1, 1, 1])["slope"] - 1) < 1e-12
    assert nan(rp.se_of({"ci": [float("nan"), 1]})) and nan(rp.se_of(None))



def resp_npz(trajs, d=4, L=2, XR=None):
    """tool-response extraction file with the given trajectory metadata (default state of response q = q + 1 everywhere)"""
    path = os.path.join(tempfile.mkdtemp(), "P1_x.npz")
    XR = XR if XR is not None else [np.full((t["n_calls"], L, d), 1.0) * np.arange(1, t["n_calls"] + 1)[:, None, None] for t in trajs]
    base = {"issue": "fix f", "B": [], "A": [], "TR": [], "nodes_shown": None}
    np.savez_compressed(path, X=np.array(XR, dtype=object), XA=np.array(XR, dtype=object), XR=np.array(XR, dtype=object), XRS=np.array(XR, dtype=object),
                        meta=json.dumps({"model": "Qwen/Qwen3-4B", "trajs": [{**base, "tools": ["grep"] * t["n_calls"], "outputs": [""] * t["n_calls"], **t} for t in trajs]}))
    return path


@test
def uptake_label_cases():
    T = lambda iid, n, shown, cap, sub, gold: {"instance_id": iid, "n_calls": n, "gold_shown": shown, "response_captured": cap, "submitted": sub, "gold": gold}
    p = resp_npz([T("t1", 3, [1, 0, 1], [1, 1, 0], ["a.py:f"], ["a.py:f"]),          # correct; q2 shown but not captured
                  T("t2", 2, [0, 1], [1, 1], ["a.py:g"], ["a.py:f"]),                 # wrong
                  T("t3", 1, None, [1], ["a.py:f"], ["a.py:f"]),                      # labels did not line up: skipped
                  T("t4", 1, [1], [1], ["a.py"], ["a.py"]),                           # file-level gold only: no canonical score, skipped
                  T("t5", 1, [1], [1], None, ["a.py:f"]),                             # no submit: incorrect
                  T("t6", 1, [1], [1], ["a.py:C"], ["a.py:C.m"])])                    # nesting rule (no graphs: no repair): correct
    D = tp.response_data(p, "uptake")
    assert list(D.y) == [1, 0, 0, 1] and list(D.g) == ["t1", "t2", "t5", "t6"] and list(D.i) == [0, 1, 0, 0], (D.y, D.g, D.i)
    assert D.H[0][0] == 1.0 and D.H[1][0] == 2.0                                     # the state of the response that showed the gold
    G = tp.response_data(p, "gold")
    assert list(G.g) == ["t1", "t1", "t2", "t2", "t4", "t5", "t6"] and list(G.y) == [1, 0, 0, 1, 1, 1, 1]
    a = SimpleNamespace(reps=2, boot=50, perms=2, graphs=None)
    assert "error" in tp.analyze_responses_label(p, "uptake", a)                     # 4 responses: too few, reported not crashed
    e = resp_npz([T("t1", 1, [0], [1], ["a.py:f"], ["a.py:f"])])
    assert len(tp.response_data(e, "uptake").y) == 0 and "error" in tp.analyze_responses_label(e, "uptake", a)   # gold never shown


@test
def paper_a_jobs_gate_paper_b():
    d = tempfile.mkdtemp(); P = {k: os.path.join(d, k) for k in ("probe", "logs", "results", "analysis", "graphs")}; os.makedirs(P["probe"])
    a = lambda only: SimpleNamespace(models="qwen3-4b", only=only, platform="rtxpro6000", smoke=False)
    names = lambda only: [j[0] for j in rn.jobs_for(d, P, a(only))]
    n = names("B1,P1,A")
    assert "AR_qwen3-4b" in n and "REPORT" in n and not any(x.startswith(("AP1", "AP2", "AP3", "AP4", "AP5")) for x in n), n
    assert names("B1,A") == ["B1_qwen3-4b", "REPORT"]                               # no P1 planned or on disk: no probe job
    open(os.path.join(P["probe"], "P1_qwen3-4b.npz"), "w").close()
    assert "AR_qwen3-4b" in names("A") and "AP1_qwen3-4b" in names("AB") and "AR_qwen3-4b" not in names("AB")
    assert "AP1_qwen3-4b" in names(None) and "AR_qwen3-4b" in names(None)          # no --only: everything


@test
def report_h5_cases():
    d = tempfile.mkdtemp(); R = lambda est, lo, p: {"est": est, "ci": [lo, est + .05], "p": p}
    ok = lambda est, lo, p: {"n_responses": 300, "pos": 90, "positive_rate": .3, "R": R(est, lo, p), "by_family": {"G": {"R": R(est, lo, p)}, "T": {"error": "x"}}}
    json.dump({"P1_qwen3-4b": {"model": "Qwen/Qwen3-4B", "gold": ok(.10, .05, .001), "uptake": ok(.02, -.01, .2)}}, open(os.path.join(d, "probe_resp_qwen3-4b.json"), "w"))
    json.dump({"P1_qwen3-0.6b": {"model": "Qwen/Qwen3-0.6B", "gold": ok(.01, -.02, .5), "uptake": {"error": "too few responses or one class", "n": 3}}},
              open(os.path.join(d, "probe_resp_qwen3-0.6b.json"), "w"))
    json.dump({"P1_bad": {"error": "no tool-response states in this file"}}, open(os.path.join(d, "probe_resp_bad.json"), "w"))
    out = os.path.join(d, "report.json"); rp.main(SimpleNamespace(analysis=d, out=out)); H = json.load(open(out))["H5_tool_output_probe"]
    g = {r["model"]: r for r in H["gold"]}
    assert g["qwen3-4b"]["supported"] is True and g["qwen3-0.6b"]["supported"] is False and abs(g["qwen3-4b"]["p_holm"] - .002) < 1e-12
    assert g["qwen3-4b"]["by_family"] == {"G": .10, "T": None}
    assert [r["model"] for r in H["uptake"]] == ["qwen3-4b"] and H["uptake"][0]["supported"] is False
    assert H["uptake_not_estimable"] == {"qwen3-0.6b": "too few responses or one class"}


@test
def h6_direction_recovers_planted_axis():
    rng = np.random.default_rng(0); trajs, XR = [], []
    for k in range(40):
        y = [int(x) for x in rng.random(4) < .4]
        trajs.append({"instance_id": f"t{k}", "n_calls": 4, "gold_shown": y, "response_captured": [1] * 4, "submitted": None, "gold": None})
        XR.append(rng.standard_normal((4, 7, 8)) + 3.0 * np.array(y)[:, None, None] * np.eye(8)[0])
    fold_of, dirs = tc.h6_directions(resp_npz(trajs, XR=XR))
    assert set(fold_of.values()) == set(range(5)) and len(fold_of) == 40
    for f in range(5):
        for i in tc.H6_ALL:
            v, m0, m1, au = dirs[f][i]
            assert abs(v[0]) > .9 and v[0] * (m1 - m0) > 0 and abs(np.linalg.norm(v) - 1) < 1e-5 and au > .9, (f, i, v[0], m0, m1, au)
    one = [{"instance_id": "t0", "n_calls": 2, "gold_shown": [0, 0], "response_captured": [1, 1], "submitted": None, "gold": None}]
    assert all(x is None for d in tc.h6_directions(resp_npz(one, L=7))[1].values() for x in d.values())   # one class: no direction


def h6_file(path, eff, n=30, seed=0):
    """synthetic h6 output: drop of the erase conditions = eff + noise, random = noise; content_gold drop 2, nongold 0"""
    rng = np.random.default_rng(seed); U = []
    for k in range(n):
        Y = {"clean": 0.0}
        for c in tc.h6_conds()[1:]:
            base = eff if c.startswith(("erase", "dose2")) else eff / 2 if c.startswith("dose0.5") else 2.0 if c == "content_gold" else 0.0
            Y[c] = 0.0 if c == "dose0@all" else -(base + .3 * rng.standard_normal())
        U.append({"instance_id": f"t{k // 2}", "arm": "ET" if k % 2 else "T", "n_gold_shown": 1 + k % 3, "family": "GET"[k % 3], "Y": Y,
                  "readout": {c: {"0.44": 1.0, "0.64": .5} for c in Y}})
    json.dump({"model": "Qwen/Qwen3-4B", "conds": tc.h6_conds(), "primary": "all", "counts": {}, "n_candidates": n, "fresh_check_abs": 0.0,
               "direction_heldout_auroc_mean": {}, "units": U}, open(path, "w"))


@test
def h6stats_cases():
    d = tempfile.mkdtemp()
    for eff, sig in ((1.0, True), (0.0, False)):
        h6_file(os.path.join(d, "h6.json"), eff); out = os.path.join(d, f"s{eff}.json")
        tc.h6stats(SimpleNamespace(h6=os.path.join(d, "h6.json"), out=out, boot=200)); R = json.load(open(out))
        e = R["erase_minus_random"]["all"]
        assert (e["p_signflip"] < .01 and e["ci"][0] > 0) == sig and abs(e["tau"] - eff) < .25 and e["n_tasks"] == 15, e
        assert R["zero_check_max_abs"] == 0.0 and abs(R["content_gold_minus_nongold"]["tau"] - 2) < .2
        assert R["primary_single_exposure"]["n_units"] == 10 and set(R["primary_by_family"]) == {"G", "E", "T"}
        assert (R["erase_minus_random"]["all"]["tasks_for_80pct_power_holm9"] or 0) < 50 if sig else True
        assert R["readout_mean"]["clean"] == {"0.44": 1.0, "0.64": .5}
    json.dump({"model": "m", "conds": ["clean"], "units": []}, open(os.path.join(d, "e.json"), "w"))
    tc.h6stats(SimpleNamespace(h6=os.path.join(d, "e.json"), out=os.path.join(d, "e_out.json"), boot=50))   # no units: no crash
    assert json.load(open(os.path.join(d, "e_out.json")))["erase_minus_random"]["all"]["error"] == "too few units"


@test
def report_h6_and_jobs():
    d = tempfile.mkdtemp(); h6_file(os.path.join(d, "raw.json"), 1.0)
    tc.h6stats(SimpleNamespace(h6=os.path.join(d, "raw.json"), out=os.path.join(d, "h6_qwen3-4b.json"), boot=200))
    out = os.path.join(d, "report.json"); rp.main(SimpleNamespace(analysis=d, out=out)); H = json.load(open(out))["H6_probe_causal"]
    assert [r["model"] for r in H] == ["qwen3-4b"] and H[0]["supported"] is True and H[0]["zero_check_max_abs"] == 0.0
    w = tempfile.mkdtemp(); P = {k: os.path.join(w, k) for k in ("probe", "logs", "results", "analysis", "graphs")}; os.makedirs(P["probe"])
    n = [j[0] for j in rn.jobs_for(w, P, SimpleNamespace(models="qwen3-4b", only="B1,P1,H6,A", platform="rtxpro6000", smoke=False))]
    assert {"H6_qwen3-4b", "AH6_qwen3-4b", "AR_qwen3-4b"} <= set(n) and n.index("H6_qwen3-4b") > n.index("P1_qwen3-4b"), n
    assert "H6_qwen3-4b" not in [j[0] for j in rn.jobs_for(w, P, SimpleNamespace(models="qwen3-4b", only="B1,P1,A", platform="rtxpro6000", smoke=False))]

if __name__ == "__main__":
    bad = 0
    for f in TESTS:
        try: f(); print("ok  ", f.__name__)
        except Exception: bad += 1; print("FAIL", f.__name__); traceback.print_exc()
    print(f"{len(TESTS) - bad}/{len(TESTS)} edge-case tests passed"); sys.exit(1 if bad else 0)

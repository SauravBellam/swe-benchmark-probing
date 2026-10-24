"""A stand-in for the vLLM chat endpoint, backed by a Hugging Face model on CPU, for end-to-end tests of the harness ->
trajectory -> exact replay path without a GPU. It renders the request exactly as the server would (tooldag_probe.server_msgs
+ the chat template), decodes greedily, parses Qwen3 (hermes) tool calls, and returns an OpenAI-style response with
usage and per-token log-probabilities as 'token_id:N' (vLLM's return_tokens_as_token_ids). The stop token is NOT
returned, which exercises the replay's handling of that case.
  python test/hf_server_sim.py MODEL OUT_DIR    -> OUT_DIR/{results,traces}.jsonl from a small synthetic repository"""
import json, os, re, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import loc_agent as la
import tooldag_probe as tp

FILES = {"shop/__init__.py": "",
         "shop/cart.py": "from shop.pricing import apply_discount\n\nclass Cart:\n    def __init__(self):\n        self.items = []\n\n"
                         "    def add(self, item, price):\n        self.items.append((item, price))\n\n    def total(self):\n"
                         "        subtotal = sum(p for _, p in self.items)\n        return apply_discount(subtotal)\n",
         "shop/pricing.py": "DISCOUNT_RATE = 0.1\n\ndef apply_discount(amount):\n    return amount - amount * DISCOUNT_RATE * 2\n\n"
                            "def format_price(amount):\n    return f'${amount:.2f}'\n"}
ISSUE = ("Cart.total() returns the wrong amount: a cart with one item priced 100 totals 80, but the discount is 10%, "
         "so it should be 90. The discount seems to be applied twice somewhere.")


class Sim:
    def __init__(self, model):
        self.tok = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForCausalLM.from_pretrained(model, dtype=torch.float32).eval()
        self.fam = tp.family_of(model)

    def chat(self, url, model, messages, tools, tool_choice="auto", max_tokens=2048):
        think = not la.NO_THINK
        ids = tp.ids_of(self.tok.apply_chat_template(tp.server_msgs(messages, self.fam), tools=tools, enable_thinking=think,
                                                     tokenize=True, add_generation_prompt=True))
        stop = {self.tok.convert_tokens_to_ids("<|im_end|>"), self.tok.eos_token_id}
        x, gen, lps, past = torch.tensor([ids]), [], [], None
        with torch.no_grad():
            for _ in range(min(max_tokens, 200)):
                o = self.model(x, past_key_values=past, use_cache=True); past = o.past_key_values
                lp = torch.log_softmax(o.logits[0, -1].float(), -1); t = int(lp.argmax())
                if t in stop: break
                gen.append(t); lps.append(float(lp[t])); x = torch.tensor([[t]])
        text = self.tok.decode(gen, skip_special_tokens=False)
        calls = []
        for n, m in enumerate(re.finditer(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", text, re.S)):
            try:
                c = json.loads(m.group(1)); calls.append({"id": f"call_{len(messages)}_{n}", "type": "function",
                                                          "function": {"name": c["name"], "arguments": json.dumps(c.get("arguments", {}))}})
            except (json.JSONDecodeError, KeyError):
                pass
        content = re.sub(r"<tool_call>.*?</tool_call>", "", text, flags=re.S).replace("<think>\n\n</think>\n\n", "").strip() if calls else text
        msg = {"role": "assistant", "content": content or None, **({"tool_calls": calls} if calls else {})}
        return {"choices": [{"message": msg, "finish_reason": "tool_calls" if calls else ("length" if len(gen) >= 200 else "stop"),
                             "logprobs": {"content": [{"token": f"token_id:{t}", "logprob": l} for t, l in zip(gen, lps)]}}],
                "usage": {"prompt_tokens": len(ids), "completion_tokens": len(gen), "total_tokens": len(ids) + len(gen)}}


def main(model, out, arms=("G", "T", "N")):
    os.makedirs(out, exist_ok=True)
    sim = Sim(model); la.chat = sim.chat; la.NO_THINK = True; la.MAX_STEPS = 6
    repo = la.Repo(FILES); gold = {"shop/pricing.py:apply_discount"}
    with open(os.path.join(out, "results.jsonl"), "w") as f, open(os.path.join(out, "traces.jsonl"), "w") as tf:
        for arm in arms:
            t0 = time.time()
            res = la.run_agent(repo, ISSUE, arm, gold, "", model)
            msgs = res.pop("messages")
            row = {"instance_id": "sim__shop-1", "arm": arm, "bucket": "hop1", "gold": sorted(gold), "seconds": round(time.time() - t0, 1),
                   **la.score(res["submitted"], gold, ["shop/pricing.py"]), **res}
            f.write(json.dumps(row) + "\n"); tf.write(json.dumps({"instance_id": "sim__shop-1", "arm": arm, "messages": msgs}) + "\n")
            print(arm, "steps", res["n_steps"], "submitted", res["submitted"], "tools", [s.get("tool") for s in res["steps"]], flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

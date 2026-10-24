"""Tiny random-weight copies of the real architectures (Qwen3; Gemma 4 E2B with per-layer inputs and KV sharing; Gemma 4
12B, a different architecture class), with the real tokenizers and chat templates, for CPU tests of the probe pipeline.
Sliding windows are shrunk to 8 tokens so every replay crosses them.
  python test/tiny_models.py OUT_DIR   -> OUT_DIR/{qwen3-tiny, gemma-4-e2b-tiny, gemma-4-12b-tiny}"""
import os, sys
import torch, transformers as T

SRC = {"qwen3-tiny": "Qwen/Qwen3-0.6B", "gemma-4-e2b-tiny": "google/gemma-4-E2B-it", "gemma-4-12b-tiny": "google/gemma-4-12B-it"}
TEXT = dict(hidden_size=64, intermediate_size=128, num_attention_heads=4, num_key_value_heads=2, head_dim=16)


def shrink_text(c, n_layers):
    """c: the text config as a dict (edited in place)"""
    for k, v in TEXT.items():
        if k in c: c[k] = v
    for k, v in (("global_head_dim", 16), ("num_global_key_value_heads", 1), ("hidden_size_per_layer_input", 16),
                 ("sliding_window", 8), ("num_kv_shared_layers", 2), ("expert_intermediate_size", 32)):
        if c.get(k): c[k] = v
    if c.get("layer_types"):   # keep the first n layers, making sure one full-attention layer survives
        lt = list(c["layer_types"]); full = [i for i, x in enumerate(lt) if x == "full_attention"]
        keep = list(range(n_layers - 1)) + [full[-1]]   # Gemma 4: the last layer must be full attention
        c["layer_types"] = [lt[i] for i in keep]
        if c.get("per_layer_config"):   # per-layer overrides (global layers' head_dim / kv heads), re-indexed and shrunk
            plc = {int(k): v for k, v in c["per_layer_config"].items()}
            c["per_layer_config"] = {f"{n:02d}": {kk: (32 if kk == "head_dim" else 1 if kk == "num_key_value_heads" else vv)
                                                  for kk, vv in plc[i].items()} for n, i in enumerate(keep) if i in plc}
    c["num_hidden_layers"] = n_layers


def shrink_tower(c):
    if not c: return
    for k, v in (("num_hidden_layers", 1), ("num_layers", 1), ("hidden_size", 32), ("intermediate_size", 64),
                 ("num_attention_heads", 2), ("num_key_value_heads", 2), ("head_dim", 16)):
        if k in c: c[k] = v


def build(out):
    torch.manual_seed(0)
    for name, src in SRC.items():
        d = os.path.join(out, name)
        base = T.AutoConfig.from_pretrained(src); d0 = base.to_dict()
        if name.startswith("qwen"):
            shrink_text(d0, 4); model = T.AutoModelForCausalLM.from_config(type(base).from_dict(d0))
        else:
            shrink_text(d0["text_config"], 8)   # 8: KV-shared final layers still have an earlier layer of each type
            for tower in ("vision_config", "audio_config"): shrink_tower(d0.get(tower))
            cls = getattr(T, "AutoModelForMultimodalLM", None) or T.AutoModelForImageTextToText
            model = cls.from_config(type(base).from_dict(d0))
        model.save_pretrained(d); T.AutoTokenizer.from_pretrained(src).save_pretrained(d)
        print(name, type(model).__name__, sum(p.numel() for p in model.parameters()) / 1e6, "M params ->", d)


if __name__ == "__main__":
    build(sys.argv[1])

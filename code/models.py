"""The study's models: one registry used by the runner and every analysis (DESIGN 5).
params = total parameter count from each checkpoint's safetensors metadata (huggingface_hub.get_safetensors_metadata,
fetched 2026-10-24), embeddings included; for the multimodal Gemma 4 checkpoints this includes the vision/audio towers.
HF revisions are pinned at the freeze (REVISIONS; empty = not yet pinned)."""
import os

#        tag               HF id                     family    label     params           GPUs  max_num_seqs
MODELS = {
    "qwen3-0.6b":     ("Qwen/Qwen3-0.6B",         "qwen",    "0.6B",   751_632_384,     1,    32),
    "qwen3-1.7b":     ("Qwen/Qwen3-1.7B",         "qwen",    "1.7B",   2_031_739_904,   1,    32),
    "qwen3-4b":       ("Qwen/Qwen3-4B",           "qwen",    "4B",     4_022_468_096,   1,    32),
    "qwen3-8b":       ("Qwen/Qwen3-8B",           "qwen",    "8B",     8_190_735_360,   1,    32),
    "qwen3-14b":      ("Qwen/Qwen3-14B",          "qwen",    "14B",    14_768_307_200,  1,    32),
    "qwen3-32b-fp8":  ("Qwen/Qwen3-32B-FP8",      "qwen",    "32B",    32_764_027_904,  1,    16),
    "qwen3-14b-fp8":  ("Qwen/Qwen3-14B-FP8",      "control", "14B-FP8", 14_769_113_600, 1,    32),
    "gemma-e2b":      ("google/gemma-4-E2B-it",   "gemma",   "E2B",    5_123_178_979,   1,    32),
    "gemma-e4b":      ("google/gemma-4-E4B-it",   "gemma",   "E4B",    7_996_157_418,   1,    32),
    "gemma-12b":      ("google/gemma-4-12B-it",   "gemma",   "12B",    11_959_730_224,  1,    32),
    # amendment 3 (replication in a third family; not in STUDY, so the registered H1-H4 families are unchanged)
    "olmo-7b":        ("allenai/Olmo-3-7B-Instruct", "olmo", "7B",   7_298_011_136,   1,    32),
    "olmo-32b-fp8":   ("kaitchup/Olmo-3.1-32B-Instruct-fp8-dynamic", "olmo", "32B", 32_233_522_176, 1, 8),
}
REVISIONS = {"olmo-7b": "6e5971d9eba42665f5bd5a0fcf047f299ce1dccc", "olmo-32b-fp8": "bba668333ddd09060c185e2530b0e0e28fa11750"}   # tag -> HF commit
GPU_MEM_OVERRIDE = {"olmo-32b-fp8": 0.92}   # one L40S (46 GB): at 0.85 the 32B weights leave less KV cache than one 32,768-token context needs
STUDY = [t for t, m in MODELS.items() if m[1] in ("qwen", "gemma")]   # the 9 study models (14B-FP8 is the precision control)


def hf_id(tag): return MODELS[tag][0]
def family(tag): return MODELS[tag][1]
def label(tag): return MODELS[tag][2]
def params(tag): return MODELS[tag][3]
def tag_of(hf): return next(t for t, m in MODELS.items() if m[0] == hf)


def vllm_args(tag, port, gpu_mem):
    """the exact `vllm serve` arguments (DESIGN 5.2)"""
    m, fam, _, _, gpus, seqs = MODELS[tag]; gpu_mem = GPU_MEM_OVERRIDE.get(tag, gpu_mem)
    a = ["serve", m, "--served-model-name", m, "--port", str(port), "--max-model-len", "32768", "--seed", "0",
         "--gpu-memory-utilization", str(gpu_mem), "--enable-prefix-caching", "--max-num-seqs", str(seqs),
         "--enable-auto-tool-choice"]
    if gpus > 1: a += ["--tensor-parallel-size", str(gpus)]
    if fam == "gemma": a += ["--tool-call-parser", "gemma4", "--reasoning-parser", "gemma4", "--limit-mm-per-prompt", '{"image": 0, "audio": 0}']
    elif fam == "olmo": a += ["--tool-call-parser", "olmo3", "--chat-template", os.path.join(os.path.dirname(os.path.abspath(__file__)), "chat_templates", tag + ".jinja")]   # the checkpoint template with tools defaulted to none (vLLM renders it without tools at startup)
    else: a += ["--tool-call-parser", "hermes"]
    if tag in REVISIONS: a += ["--revision", REVISIONS[tag]]
    return a

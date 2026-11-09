"""Run every block of the study on one instance (DESIGN 13), scheduling jobs over the visible GPUs.

Work directory layout (WORK):
  data/       swebench_test.parquet, verified.parquet, test.parquet, test_ids.txt   (testset.py)
  repos/      <owner>__<name> git clones                                          (setup_instance.sh)
  graphs/     <instance_id>.pkl.gz                                                (precompute.py)
  hop/        hop_depth_<split>.csv                                               (hop_depth.py)
  results/    <block>/<model tag>/<run>/{results,traces}.jsonl                    (behaviour blocks)
  probe/      P1_<tag>.npz, P2_<tag>.npz, ...                                     (probe blocks)
  analysis/   JSON outputs;  logs/  vLLM, job logs, jobs.jsonl (timings), env records, MANIFEST.md5

Blocks: B1 main, B2 arm N, B3 FP8 control, B4 prompt wording, B5 thinking on (behaviour); B6 H3 extension; B7 placebo;
B8/B8N post-release tasks, B9 shell harness (Paper A amendment 1; B9 needs LOC_SANDBOX, setup_instance.sh WORK post); P1 own-trajectory extraction,
P2 common-input replay , P3 seed replicate + untrained network, P4 PR5 counterfactual replays, P5 PR6 patching;
X1 / X2 cross-hardware (run on the A100 with --platform a100). P6 (replay-serving agreement) is computed from P1.
  python runner.py all --work WORK --split test [--gpus 0] [--only B1,P1] [--models qwen3-4b,...]
  Analysis keys: A = Paper A (behaviour analysis, report); S = Paper A secondary analyses S1-S4 (amendment 1);
  AB = Paper B probe analyses (after its freeze)
  python runner.py all --work WORK --split dev --smoke          (smoke run: 3 development tasks, every block)
  python runner.py all --work WORK --split test --platform a100 (X1 + X2)
  python runner.py plan --work WORK --split test                (print the job list)"""
import argparse, collections, hashlib, json, os, shutil, signal, subprocess, sys, threading, time, urllib.request

CODE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, CODE)
import models as MD

PY = sys.executable
SEEDS5 = [f"t07_seed{s}" for s in range(1, 6)]   # no greedy runs: batched greedy decoding is not reproducible (DESIGN 5.2)
SEEDS2 = ["t07_seed1", "t07_seed2"]
SEEDS3 = [f"t07_seed{s}" for s in range(1, 4)]
# block -> (models, arms, decodings, prompt variants, thinking)
BLOCKS = {"B1": (MD.STUDY, "G,E,T,ET", SEEDS5, ["main"], False),
          "B2": (MD.STUDY, "N", SEEDS2, ["main"], False),
          "B3": (["qwen3-14b-fp8"], "G,E,T,ET", SEEDS2, ["main"], False),
          "B4": (["qwen3-4b", "qwen3-32b-fp8"], "G,ET", SEEDS5, ["p1", "p2"], False),
          "B5": (["qwen3-4b", "qwen3-14b"], "G,ET", SEEDS5, ["main"], True),
          "B6": (["qwen3-4b", "qwen3-32b-fp8"], "G,ET", SEEDS5, ["main"], False),   # H3 extension tasks (test split only)
          "B7": (MD.STUDY, "PL", SEEDS5, ["main"], False),   # H4 placebo tools (amendment 2026-10-28, before any data)
          # amendment 1 (2026-11-01, before any test result): S2 post-release tasks (B8, B8N), S3 shell harness (B9)
          "B8": (["qwen3-4b", "qwen3-32b-fp8", "gemma-e4b"], "G,ET,PL", SEEDS5, ["main"], False),
          "B8N": (["qwen3-4b", "qwen3-32b-fp8", "gemma-e4b"], "N", SEEDS2, ["main"], False),
          # Part 2 (PART2.md, not pre-registered): exposure arms with ET re-run, on 3 x RTX 4090 (--platform rtx4090)
          "M": (["qwen3-1.7b", "qwen3-4b", "qwen3-32b-fp8", "gemma-e2b", "gemma-e4b"], "GI,GIP,ETM,ET", SEEDS3, ["main"], False),
          "B9": (["qwen3-4b", "qwen3-32b-fp8"], "SG,SET", SEEDS5, ["main"], False),
          "X2": (["qwen3-4b"], "G,ET", ["t07_seed1", "t07_seed2"], ["main"], False),
          # revision F (exploratory): Gemma 4 12B step-cap sensitivity, 60 steps instead of 30 (92% of its no-submit
          # episodes hit the cap in B1)
          "F1": (["gemma-12b"], "G,ET", SEEDS2, ["main"], False)}
OLMO = ["olmo-7b", "olmo-32b-fp8"]   # amendment 3: the B1 / B2 / B7 designs on the OLMo models
BLOCKS.update({"OB1": (OLMO, "G,E,T,ET", SEEDS5, ["main"], False), "OB2": (OLMO, "N", SEEDS2, ["main"], False), "OB7": (OLMO, "PL", SEEDS5, ["main"], False)})
BLOCK_ARGS = {"F1": ["--max-steps", "60"]}   # extra loc_agent arguments per block
GPU_MEM, THINK_MAX_TOKENS = 0.85, 8192
H6_UNITS = "400"   # Paper B H6 units per model: provisional, set from its pilot


def run_name(dec, variant, think): return dec + (f"_{variant}" if variant != "main" else "") + ("_think" if think else "")


def md5(path):
    with open(path, "rb") as f: return hashlib.file_digest(f, "md5").hexdigest()


def sh(cmd, log, env=None):
    """run a command, appending output to log; raises on failure"""
    with open(log, "a") as f:
        f.write(f"\n$ {' '.join(cmd)}\n"); f.flush()
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=CODE)
    if r.returncode: raise RuntimeError(f"exit {r.returncode}: {' '.join(cmd[:4])} ... (see {log})")


def env_record(W, name, extra):
    def out(c):
        try: return subprocess.run(c, capture_output=True, text=True, timeout=120).stdout
        except Exception as e: return repr(e)
    rec = {"stamp": time.strftime("%Y%m%d_%H%M%S"), "name": name, "python": sys.version, "nvidia_smi": out(["nvidia-smi"]),
           "pip_freeze": out([PY, "-m", "pip", "freeze"]) or out(["uv", "pip", "freeze", "--python", PY]),
           "scripts_md5": {f: md5(os.path.join(CODE, f)) for f in sorted(os.listdir(CODE)) if f.endswith(".py")},
           "inputs_md5": {f: md5(os.path.join(W, "data", f)) for f in sorted(os.listdir(os.path.join(W, "data"))) if os.path.isfile(os.path.join(W, "data", f))},
           "model_revisions": dict(MD.REVISIONS), **extra}
    try:
        from huggingface_hub import HfApi
        rec["hf_model_sha"] = {t: HfApi().model_info(MD.hf_id(t)).sha for t in MD.MODELS}
    except Exception as e: rec["hf_model_sha"] = repr(e)
    p = os.path.join(W, "logs", f"env_{name}_{rec['stamp']}.json"); json.dump(rec, open(p, "w"), indent=1)


class Server:
    """vLLM server on the given GPUs; ready when /v1/models answers"""
    def __init__(self, W, tag, gpus, port, think, log):
        self.args = ["vllm"] + MD.vllm_args(tag, port, GPU_MEM) + (["--reasoning-parser", "qwen3"] if think and MD.family(tag) == "qwen" else [])
        self.url, self.log, self.env = f"http://localhost:{port}/v1", log, {**os.environ, "CUDA_VISIBLE_DEVICES": ",".join(map(str, gpus))}

    def __enter__(self):
        self.f = open(self.log, "a"); self.f.write(f"\n$ {' '.join(self.args)}\n"); self.f.flush()
        self.p = subprocess.Popen(self.args, stdout=self.f, stderr=subprocess.STDOUT, env=self.env, start_new_session=True)
        t0 = time.time()
        while time.time() - t0 < 2400:
            if self.p.poll() is not None: raise RuntimeError(f"vLLM exited ({self.p.returncode}); see {self.log}")
            try:
                urllib.request.urlopen(self.url + "/models", timeout=5).read(); return self
            except Exception: time.sleep(10)
        raise RuntimeError("vLLM did not become ready in 40 min")

    def __exit__(self, *_):
        try: os.killpg(self.p.pid, signal.SIGTERM); self.p.wait(120)
        except Exception: os.killpg(self.p.pid, signal.SIGKILL)
        self.f.close()


def paths(W, split):
    d = os.path.join(W, "data")
    return {"data": os.path.join(d, "verified.parquet" if split == "dev" else "test.parquet"), "depth": os.path.join(W, "hop", f"hop_depth_{split}.csv"),
            # B6 (H3 extension): extra test tasks; on the development split (smoke run) it reuses the development tasks
            "data_ext": os.path.join(d, "verified.parquet" if split == "dev" else "test_ext.parquet"),
            "depth_ext": os.path.join(W, "hop", "hop_depth_dev.csv" if split == "dev" else "hop_depth_test_ext.csv"),
            # B8 (S2): tasks created after every model's release; the smoke run reuses the development tasks
            "data_post": os.path.join(d, "verified.parquet" if split == "dev" else "postrelease.parquet"),
            "depth_post": os.path.join(W, "hop", "hop_depth_dev.csv" if split == "dev" else "hop_depth_postrelease.csv"),
            "repos": os.path.join(W, "repos"), "graphs": os.path.join(W, "graphs"), "results": os.path.join(W, "results"),
            "probe": os.path.join(W, "probe"), "analysis": os.path.join(W, "analysis"), "logs": os.path.join(W, "logs")}


# ------------------------------------------------------------------ jobs
def behaviour_job(W, P, a, block, tag):
    _, arms, decs, variants, think = BLOCKS[block]
    def fn(gpus, port):
        log = os.path.join(P["logs"], f"{block}_{tag}.log")
        env_record(W, f"{block}_{tag}", {"gpus": gpus, "vllm_serve": MD.vllm_args(tag, port, GPU_MEM), "platform": a.platform})
        with Server(W, tag, gpus, port, think, os.path.join(P["logs"], f"{block}_{tag}_vllm.log")) as srv:
            for v in variants:
                for dec in [d for d in decs if not a.decodings or d in a.decodings.split(",")]:
                    out = os.path.join(P["results"], block, tag, run_name(dec, v, think))
                    data, depth = ((P["data_ext"], P["depth_ext"]) if block == "B6" else (P["data_post"], P["depth_post"])
                                   if block in ("B8", "B8N") else (P["data"], P["depth"]))
                    arms_run = ",".join(x for x in arms.split(",") if not a.arms or x in a.arms.split(","))
                    if not arms_run: continue
                    cmd = [PY, "loc_agent.py", "--data", data, "--depth", depth, "--repos", P["repos"], "--graph-cache", P["graphs"],
                           "--emb-cache", os.path.join(P["results"], block, tag, "emb_cache.npz"), "--url", srv.url, "--model", MD.hf_id(tag),
                           "--per-bucket", "0", "--arms", arms_run, "--workers", str(MD.MODELS[tag][5]), "--prompt-variant", v, "--out", out]
                    cmd += [] if think else ["--no-think"]
                    cmd += ["--max-tokens", str(THINK_MAX_TOKENS)] if think else []
                    cmd += ["--temperature", "0.7", "--seed", dec.split("seed")[1]] + BLOCK_ARGS.get(block, [])
                    if a.limit: cmd += ["--limit", str(a.limit)]
                    sh(cmd, log, {**os.environ, "CUDA_VISIBLE_DEVICES": ",".join(map(str, gpus))})
    return fn


def probe_cmd(P, *args): return [PY, "tooldag_probe.py", *args]


def p1_ids(P, tag, n=None):
    """'instance_id arm' lines of the P1 sample (in sample order); n = the first n"""
    import numpy as np
    M = json.loads(str(np.load(os.path.join(P["probe"], f"P1_{tag}.npz"), allow_pickle=True)["meta"]))
    return [f"{t['instance_id']} {t['arm']}" for t in M["trajs"]][:n]


def probe_job(W, P, a, stage, tag):
    hf = MD.hf_id(tag); R = lambda dec: os.path.join(P["results"], "B1", tag, dec)
    n = "1000"; units = "600"   # sizes from the power analysis (results/power_analysis/exploration_based.md)
    def fn(gpus, port):
        log = os.path.join(P["logs"], f"{stage}_{tag}.log"); env = {**os.environ, "CUDA_VISIBLE_DEVICES": ",".join(map(str, gpus))}
        out = lambda nm: os.path.join(P["probe"], f"{nm}_{tag}.npz")
        if stage == "P1":
            sh(probe_cmd(P, "extract", "--traces", R("t07_seed1") + "/traces.jsonl", "--results", R("t07_seed1") + "/results.jsonl",
                         "--model", hf, "--n", n, "--out", out("P1")), log, env)
        elif stage == "P3":
            sh(probe_cmd(P, "extract", "--traces", R("t07_seed2") + "/traces.jsonl", "--results", R("t07_seed2") + "/results.jsonl",
                         "--model", hf, "--n", n, "--out", out("P3seed2")), log, env)
            ids = os.path.join(P["probe"], f"P1_ids_{tag}.txt"); open(ids, "w").write("\n".join(p1_ids(P, tag)) + "\n")
            sh(probe_cmd(P, "extract", "--traces", R("t07_seed1") + "/traces.jsonl", "--results", R("t07_seed1") + "/results.jsonl",
                         "--model", hf, "--ids", ids, "--random-init", "--out", out("P3rand")), log, env)
        elif stage == "P2":
            sh(probe_cmd(P, "extract", "--traces", os.path.join(P["probe"], "common.jsonl"), "--ids", os.path.join(P["probe"], "common_ids.txt"),
                         "--foreign", "--n", "100000", "--model", hf, "--out", out("P2")), log, env)
        elif stage == "P4":
            d = os.path.join(P["probe"], f"pr5_{tag}")
            sh([PY, "tooldag_causal.py", "perturb", "--npz", out("P1"), "--traces", R("t07_seed1") + "/traces.jsonl", "--graphs", P["graphs"], "--out", d], log, env)
            for kind in ("value", "struct"):
                sh(probe_cmd(P, "extract", "--traces", f"{d}/{kind}.jsonl", "--results", R("t07_seed1") + "/results.jsonl", "--ids", f"{d}/ids.txt",
                             "--n", "100000", "--model", hf, "--out", out(f"P4{kind}")), log, env)
        elif stage == "P5":
            sh([PY, "tooldag_causal.py", "pr6", "--model", hf, "--npz", out("P1"), "--traces", R("t07_seed1") + "/traces.jsonl",
                "--results", R("t07_seed1") + "/results.jsonl", "--graphs", P["graphs"], "--units", units, "--out", out("P5")], log, env)
        elif stage == "X1":   # A100: the P1 sample again, same code and inputs (P1_<tag>.npz copied from the RTX PRO 6000 run)
            ids = os.path.join(P["probe"], f"P1_ids_{tag}.txt"); open(ids, "w").write("\n".join(p1_ids(P, tag)) + "\n")
            sh(probe_cmd(P, "extract", "--traces", R("t07_seed1") + "/traces.jsonl", "--results", R("t07_seed1") + "/results.jsonl",
                         "--model", hf, "--ids", ids, "--n", "100000", "--out", out("X1")), log, env)
        elif stage == "H6":   # Paper B: causal test of the tool-output probe on the P1 sample
            sh([PY, "tooldag_causal.py", "h6", "--model", hf, "--npz", out("P1"), "--traces", R("t07_seed1") + "/traces.jsonl",
                "--results", R("t07_seed1") + "/results.jsonl", "--graphs", P["graphs"], "--units", H6_UNITS,
                "--out", os.path.join(P["probe"], f"H6_{tag}.json")], log, env)
        elif stage == "FIT":
            sh(probe_cmd(P, "fitcheck", "--model", hf), log, env)
    return fn


def build_common(P, tags, per_model=100):
    """common-input set: the first 100 trajectories of each model's P1 sample (arm mix preserved), tagged with their source"""
    lines, ids = [], []
    for tag in tags:
        want = p1_ids(P, tag, per_model); keys = {tuple(x.split()) for x in want}
        src = os.path.join(P["results"], "B1", tag, "t07_seed1", "traces.jsonl")
        for t in map(json.loads, open(src)):
            if (t["instance_id"], t["arm"]) in keys:
                t["source"] = tag; lines.append(json.dumps(t)); ids.append(f"{t['instance_id']} {t['arm']} {tag}")
    open(os.path.join(P["probe"], "common.jsonl"), "w").write("\n".join(lines) + "\n")
    open(os.path.join(P["probe"], "common_ids.txt"), "w").write("\n".join(ids) + "\n")
    return len(ids)


def smoke_args(a): return ["--perms", "5", "--boot", "200", "--reps", "2"] if a.smoke else []


def probe_analysis_job(W, P, a, stage, tag):
    """probe estimands for one extraction file (GPU fits); PR5 / PR6 statistics with the P1 file of the same model"""
    def fn(gpus, port):
        log = os.path.join(P["logs"], f"A{stage}_{tag}.log"); env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpus[0])}
        A = lambda nm: os.path.join(P["analysis"], nm); pr = lambda nm: os.path.join(P["probe"], f"{nm}_{tag}.npz")
        boot = ["--boot", "200"] if a.smoke else []
        if stage == "P4":
            sh([PY, "tooldag_causal.py", "pr5", "--clean", pr("P1"), "--value", pr("P4value"), "--struct", pr("P4struct"),
                "--units", os.path.join(P["probe"], f"pr5_{tag}", "units.json"), "--out", A(f"pr5_{tag}.json")] + boot, log, env)
        elif stage == "P5":
            sh([PY, "tooldag_causal.py", "pr6stats", "--clean", pr("P1"), "--pr6", pr("P5"), "--out", A(f"pr6_{tag}.json")] + boot, log, env)
        elif stage == "X1":
            sh(probe_cmd(P, "xhw", "--a", pr("P1"), "--b", pr("X1"), "--out", A(f"xhw_{tag}.json")) + boot, log, env)
        elif stage == "H6":
            sh([PY, "tooldag_causal.py", "h6stats", "--h6", os.path.join(P["probe"], f"H6_{tag}.json"), "--out", A(f"h6_{tag}.json")] + boot, log, env)
        elif stage == "R":   # Paper B: tool-output probe (gold, uptake)
            sh(probe_cmd(P, "analyze-responses", "--inputs", pr("P1"), "--labels", "gold,uptake", "--graphs", P["graphs"], "--core",
                         "--out", A(f"probe_resp_{tag}.json"), *smoke_args(a)), log, env)
        else:
            sh(probe_cmd(P, "analyze", "--inputs", pr(stage), "--out", A(f"probe_{stage}_{tag}.json"), *smoke_args(a)), log, env)
    return fn


def final_analysis(W, P, a, tags):
    """behaviour analysis, label-audit sheet, cross-hardware behaviour check, claim report (CPU)"""
    def fn(gpus, port):
        log = os.path.join(P["logs"], "analysis.log"); A = lambda nm: os.path.join(P["analysis"], nm)
        sh([PY, "analysis_behaviour.py", "main", "--results", P["results"], "--graphs", P["graphs"], "--out", A("behaviour")]
           + (["--reps", "500"] if a.smoke else []), log)
        ins = [os.path.join(P["probe"], f"P1_{t}.npz") for t in tags if os.path.exists(os.path.join(P["probe"], f"P1_{t}.npz"))]
        if ins: sh([PY, "label_audit.py", "sample", "--inputs", *ins, "--out", A("label_audit")], log)
        a100 = os.path.join(W, "results_a100")      # cross-hardware behavioural check, once the A100 results are copied there
        if os.path.isdir(a100): sh([PY, "analysis_behaviour.py", "xhw", "--a", P["results"], "--b", a100, "--graphs", P["graphs"], "--out", A("xhw_behaviour.json")], log)
        sh([PY, "report.py", "--analysis", P["analysis"], "--out", A("report.json")], log)
    return fn


def secondary_analysis(W, P, a):
    """Paper A S1-S4 (amendment 1): analysis_secondary.py main, and the S4 Tier-2 coding sheets (CPU)"""
    def fn(gpus, port):
        log = os.path.join(P["logs"], "analysis_secondary.log"); A = lambda nm: os.path.join(P["analysis"], nm)
        sh([PY, "analysis_secondary.py", "main", "--results", P["results"], "--graphs", P["graphs"], "--out", A("secondary")]
           + (["--reps", "500"] if a.smoke else []), log)
        sh([PY, "analysis_secondary.py", "sheets", "--results", P["results"], "--graphs", P["graphs"], "--out", A("failure_coding")], log)
    return fn


def jobs_for(W, P, a):
    tags = [t for t in (a.models.split(",") if a.models else MD.MODELS)]
    only = set(a.only.split(",")) if a.only else None
    J, want = [], lambda b: only is None or b in only
    gp = lambda t: MD.MODELS[t][4]
    if a.platform == "a100":
        for t in [x for x in tags if x in MD.STUDY]:
            if want("X1"): J.append((f"X1_{t}", gp(t), [], probe_job(W, P, a, "X1", t)))
        if want("X2"): J.append(("X2_qwen3-4b", 1, [], behaviour_job(W, P, a, "X2", "qwen3-4b")))
        if want("F1"): J.append(("F1_gemma-12b", 1, [], behaviour_job(W, P, a, "F1", "gemma-12b")))   # revision F on the A100
        return J
    for b in ("B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8N", "B9", "M", "F1", "OB1", "OB2", "OB7"):
        for t in BLOCKS[b][0]:
            if t in tags and want(b): J.append((f"{b}_{t}", gp(t), [], behaviour_job(W, P, a, b, t)))
    study = [t for t in tags if t in MD.STUDY]
    for t in study:
        if a.smoke and want("FIT"): J.append((f"FIT_{t}", gp(t), [], probe_job(W, P, a, "FIT", t)))
        if want("P1"): J.append((f"P1_{t}", gp(t), [f"B1_{t}"], probe_job(W, P, a, "P1", t)))
        if want("H6"): J.append((f"H6_{t}", gp(t), [f"P1_{t}"], probe_job(W, P, a, "H6", t)))
        if want("P3"): J.append((f"P3_{t}", gp(t), [f"P1_{t}"], probe_job(W, P, a, "P3", t)))
        if want("P4"): J.append((f"P4_{t}", gp(t), [f"P1_{t}"], probe_job(W, P, a, "P4", t)))
        if want("P5"): J.append((f"P5_{t}", gp(t), [f"P1_{t}"], probe_job(W, P, a, "P5", t)))
    if want("P2"):
        J.append(("COMMON", 0, [f"P1_{t}" for t in study], lambda g, p: print("common-input trajectories:", build_common(P, study))))
        for t in study: J.append((f"P2_{t}", gp(t), ["COMMON"], probe_job(W, P, a, "P2", t)))
    if want("AB"):        # Paper B probe analyses (tool-output probe, H6, call-pair probe): only after Paper B's own freeze
        for t in study:
            if any(j[0] == f"P1_{t}" for j in J) or os.path.exists(os.path.join(P["probe"], f"P1_{t}.npz")):
                J.append((f"AR_{t}", 1, [f"P1_{t}"], probe_analysis_job(W, P, a, "R", t)))
            if any(j[0] == f"H6_{t}" for j in J) or os.path.exists(os.path.join(P["probe"], f"H6_{t}.json")):
                J.append((f"AH6_{t}", 0, [f"H6_{t}"], probe_analysis_job(W, P, a, "H6", t)))
            for stage, dep, npz in (("P1", "P1", "P1"), ("P2", "P2", "P2"), ("P3seed2", "P3", "P3seed2"), ("P3rand", "P3", "P3rand"),
                                    ("P4", "P4", "P4value"), ("P5", "P5", "P5")):   # run now, or already on disk from an earlier run
                if any(j[0] == f"{dep}_{t}" for j in J) or os.path.exists(os.path.join(P["probe"], f"{npz}_{t}.npz")):
                    J.append((f"A{stage}_{t}", 1, [f"{dep}_{t}"] + ([f"P1_{t}"] if stage in ("P4", "P5") else []), probe_analysis_job(W, P, a, stage, t)))
            if os.path.exists(os.path.join(P["probe"], f"X1_{t}.npz")): J.append((f"AX1_{t}", 1, [], probe_analysis_job(W, P, a, "X1", t)))
    if want("A") or want("AB"):
        J.append(("REPORT", 0, ["~" + j[0] for j in J], final_analysis(W, P, a, study)))   # ~: wait, success not required
    if want("S"):   # secondary analyses (amendment 1), after every behaviour block in this run
        J.append(("SECONDARY", 0, ["~" + j[0] for j in J], secondary_analysis(W, P, a)))
    return J


def schedule(J, gpus, log_path):
    """start every job whose dependencies have finished and whose GPU need fits the free GPUs; a failed job fails its
    dependents but not unrelated jobs"""
    names = {j[0] for j in J}; done, failed, running, free = set(), set(), {}, list(gpus)
    lock = threading.Lock(); port = iter(range(8100, 9000))
    def work(name, need, fn, g, pt):
        t0 = time.time(); ok, err = True, None
        try: fn(g, pt)
        except Exception as e: ok, err = False, repr(e)
        with lock:
            (done if ok else failed).add(name); free.extend(g); running.pop(name)
            rec = {"job": name, "gpus": g, "ok": ok, "error": err, "seconds": round(time.time() - t0, 1), "end": time.strftime("%F %T")}
            open(log_path, "a").write(json.dumps(rec) + "\n"); print(("OK   " if ok else "FAIL ") + json.dumps(rec), flush=True)
    pending = []
    for j in J:   # a job needing more GPUs than exist would wait forever: fail it now
        if j[1] > len(gpus):
            failed.add(j[0]); open(log_path, "a").write(json.dumps({"job": j[0], "ok": False, "error": f"needs {j[1]} GPUs, {len(gpus)} visible"}) + "\n")
        else: pending.append(j)
    while pending or running:
        with lock:
            for j in list(pending):
                name, need, deps, fn = j
                if any(d in failed for d in deps if d in names):   # hard dependencies only ('~' marks a soft one)
                    pending.remove(j); failed.add(name); open(log_path, "a").write(json.dumps({"job": name, "ok": False, "error": "dependency failed"}) + "\n"); continue
                if all((d in done or d not in names) if not d.startswith("~") else (d[1:] in done | failed or d[1:] not in names) for d in deps) and len(free) >= need:
                    g = [free.pop(0) for _ in range(need)]; pending.remove(j); running[name] = g
                    threading.Thread(target=work, args=(name, need, fn, g, next(port)), daemon=True).start()
        time.sleep(2)
    return done, failed


PLANNED = {"OB1": 500 * 4 * 5, "OB2": 500 * 2, "OB7": 500 * 5, "F1": 500 * 2 * 2, "M": 500 * 4 * 3, "B7": 500 * 5, "B1": 500 * 4 * 5, "B2": 500 * 2, "B3": 500 * 4 * 2, "B4": 500 * 2 * 5 * 2, "B5": 500 * 2 * 5, "B6": 750 * 2 * 5,
           "X2": 500 * 2 * 2, "P1": 1000, "H6": int(H6_UNITS), "P2": 900, "P3": 2000, "P4": 2000, "P5": 600, "X1": 1000}   # per model: episodes or trajectories / units


def budget(W, P):
    """GPU-hour projection of the full study from a run's timings: seconds per episode (behaviour) or per trajectory /
    unit (probe) x the planned count x the job's GPUs. Smoke runs have far less parallelism than the full runs (3 tasks vs
    500), so behaviour projections are upper bounds."""
    import numpy as np
    jobs = [json.loads(l) for l in open(os.path.join(P["logs"], "jobs.jsonl")) if '"seconds"' in l]
    rows, tot = [], 0.0
    for j in jobs:
        if not j["ok"]: continue
        blk, _, tag = j["job"].partition("_")
        if blk in BLOCKS:
            n = sum(sum(1 for _ in open(f)) for f in __import__("glob").glob(os.path.join(P["results"], blk, tag, "*", "results.jsonl")))
        elif blk in ("P1", "P2", "P3", "P4", "P5", "X1"):
            fs = [os.path.join(P["probe"], f"{x}_{tag}.npz") for x in {"P1": ["P1"], "P2": ["P2"], "P3": ["P3seed2", "P3rand"], "P4": ["P4value", "P4struct"], "P5": ["P5"], "X1": ["X1"]}[blk]]
            n = 0
            for f in fs:
                if os.path.exists(f):
                    M = json.loads(str(np.load(f, allow_pickle=True)["meta"])); n += len(M.get("trajs", M.get("units", [])))
        elif blk == "H6":
            f = os.path.join(P["probe"], f"H6_{tag}.json"); n = len(json.load(open(f))["units"]) if os.path.exists(f) else 0
        else: continue
        if not n: continue
        gpu_h = j["seconds"] / n * PLANNED[blk] * len(j["gpus"]) / 3600; tot += gpu_h
        rows.append({"job": j["job"], "measured_n": n, "seconds": j["seconds"], "projected_gpu_hours": round(gpu_h, 2)})
    out = {"jobs": rows, "projected_total_gpu_hours": round(tot, 1), "note": "behaviour projections are upper bounds (low parallelism in the smoke run)"}
    json.dump(out, open(os.path.join(P["logs"], "budget.json"), "w"), indent=1); print(json.dumps(out, indent=1))


def selftest():
    import tempfile
    log = os.path.join(tempfile.mkdtemp(), "jobs.jsonl"); seen = []
    def ok(name): return lambda g, p: seen.append((name, tuple(g)))
    def bad(g, p): raise RuntimeError("boom")
    J = [("a", 1, [], ok("a")), ("b", 2, [], ok("b")), ("c", 1, ["a"], bad), ("d", 1, ["c"], ok("d")), ("e", 1, ["a", "b"], ok("e")),
         ("z", 1, ["~a", "~c", "~d"], ok("z"))]
    done, failed = schedule(J, [0, 1], log)
    assert done == {"a", "b", "e", "z"} and failed == {"c", "d"}, (done, failed)
    assert [n for n, _ in seen][-1] == "z", seen
    assert dict(seen)["b"] == (0, 1) or sorted(dict(seen)["b"]) == [0, 1]
    assert run_name("t07_seed1", "main", True) == "t07_seed1_think" and run_name("t07_seed3", "p1", False) == "t07_seed3_p1"
    print("runner selftest OK")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["all", "plan", "budget", "selftest"]); ap.add_argument("--work")
    ap.add_argument("--split", choices=["dev", "test"], default="dev"); ap.add_argument("--gpus", default="0")
    ap.add_argument("--only", help="comma list of blocks: B1..B9, B8N, S, P1..P5, H6, FIT, A, AB, X1, X2"); ap.add_argument("--models")
    ap.add_argument("--platform", choices=["rtxpro6000", "a100", "rtx4090", "mi350x", "l40s"], default="rtxpro6000"); ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--limit", type=int, help="tasks per run (smoke: 3)")
    ap.add_argument("--decodings", help="comma list, e.g. t07_seed1: run only these decodings of each block (pilots)")
    ap.add_argument("--arms", help="comma list, e.g. G,ET: run only these arms of each block (pilots)")
    a = ap.parse_args()
    if a.cmd == "selftest": return selftest()
    if a.cmd == "budget": return budget(a.work, paths(a.work, a.split))
    if a.smoke and a.split != "dev": raise SystemExit("the smoke run uses the development set only")
    if a.smoke and not a.limit: a.limit = 3
    if a.platform == "rtx4090":   # 24 GB cards: Qwen3-32B-FP8 needs tensor parallel 2 (8 KV heads: 3 does not divide)
        m = MD.MODELS["qwen3-32b-fp8"]; MD.MODELS["qwen3-32b-fp8"] = (*m[:4], 2, m[5])
    P = paths(a.work, a.split)
    for k in ("results", "probe", "analysis", "logs"): os.makedirs(P[k], exist_ok=True)
    J = jobs_for(a.work, P, a)
    if a.cmd == "plan":
        for name, need, deps, _ in J: print(f"{name:24s} gpus={need} after={','.join(deps) if len(deps) < 6 else f'{len(deps)} jobs'}")
        return
    gpus = [int(x) for x in a.gpus.split(",")]
    done, failed = schedule(J, gpus, os.path.join(P["logs"], "jobs.jsonl"))
    with open(os.path.join(P["logs"], "MANIFEST.md5"), "w") as f:   # md5 of every output file
        for root in (P["results"], P["probe"], P["analysis"]):
            for dp, _, fs in os.walk(root):
                for fn_ in sorted(fs): f.write(f"{md5(os.path.join(dp, fn_))}  {os.path.relpath(os.path.join(dp, fn_), a.work)}\n")
    print(f"done {len(done)}, failed {len(failed)}: {sorted(failed)}")
    if failed: sys.exit(1)


if __name__ == "__main__":
    main()

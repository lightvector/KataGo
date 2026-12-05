#!/usr/bin/python3
"""Tune training performance settings for one training setup on this machine, and write a performance config.

Run it on the machine and GPU count you will train on, with the same model, per-GPU batch size, optimizer,
precision and training flags as the run. It searches the performance settings whose best value depends on
the hardware and setup, checks the result, and writes a JSON config (format in katago/train/perf_config.py).
Train with it by setting KATAGO_PERF_CONFIG=<config path> in the environment of train.py.

Phases:
  1. Kernel launch configs: microbenchmarks of the custom kernels at this setup's exact shapes: attention (the
     packed-sequence kernels when the model packs on-board tokens, otherwise flex attention and the board
     attention kernels), fused RoPE, fused SwiGLU, and on GPUs of compute capability 9.0 or higher the
     persistent SwiGLU kernels. Every candidate's outputs and gradients are checked against a reference, and a
     candidate is kept only if it is faster than the default config by at least -kernel-min-gain.
  2. Settings: whole training steps (benchmark_fresh_model.py -mode trainloop) with each candidate setting
     added to the current config in turn. Each comparison runs blocks of four benchmark runs in the order
     current, candidate, candidate, current, so that slow drift cancels, and adds blocks until the result is
     clear or the tier's budget is used. The gain is estimated with its standard error, using the run-to-run
     noise measured over the whole tuning run. A change is kept if gain - floor > bias * standard error, with
     the floor and bias set by how much the default is favored (see PRIORS), and if peak memory stays under
     -max-memory-frac of the GPU's memory. Of several values of one setting, the best accepted one is kept.
  3. Validation: check_training_paths.py with the final config, and the final loss of a short training run
     compared with the code defaults. Then the final config must beat the code defaults by more than one
     standard error. Changes that fail either check are removed before the config is written.

Output: the config, a log (<output>.log) that ends with a summary of every comparison and decision, and a report
(<output>.report.json) with every benchmark run, the kernel search results, and the reason for each decision.

Tiers trade tuning time for search breadth: "quick" (roughly 30-45 min: small kernel grids, the settings that
most often matter), "standard" (roughly 1.5-2.5 h), "thorough" (several hours: larger grids and settings with
long compile times). Times are rough and grow with model size and compile time.

Example:
  python tune_training_perf.py -model-kind b11c768h12nbt3tflrs-fson-silu -batch-size 224 -multi-gpus 0,1 \\
      -optimizer aurora -use-amp -attn-logit-penalty-cap 250 -attn-logit-penalty-coeff 2e-5 \\
      -attn-logit-penalty-batch-frac 0.25 -wd-floor-frac 0.05 -tier standard -output perf_b11_224.json
  KATAGO_PERF_CONFIG=perf_b11_224.json python train.py ...
"""

import argparse
import datetime
import json
import math
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA = os.path.join(HERE, "testdata", "benchmark_data_1024.npz")

# Settings searched in phase 2, in order, with the values tried and the tiers that include them. "requires"
# names a condition on the setup (see setting_applies). "prior" says how much the measurement must favor a
# change before it is kept (see PRIORS).
SETTING_CANDIDATES = [
    dict(name="KATAGO_FUSED_SWIGLU_PERSISTENT", values=["1"], tiers=("quick", "standard", "thorough"), requires="swiglu_persistent", prior="neutral"),
    dict(name="KATAGO_FUSED_SWIGLU_KERNEL", values=["0"], tiers=("quick", "standard", "thorough"), requires="fused_swiglu", prior="neutral"),
    dict(name="KATAGO_ATTENTION_KERNEL", values=["board"], tiers=("quick", "standard", "thorough"), requires="board_attention", prior="neutral"),
    dict(name="KATAGO_PACKED_TOKENS", values=["0"], tiers=("thorough",), requires="packed_tokens", prior="default_favored"),
    dict(name="TORCHINDUCTOR_MAX_AUTOTUNE_GEMM", values=["1"], tiers=("quick", "standard", "thorough"), prior="neutral"),
    dict(name="KATAGO_MUON_GATHER_BF16_UPDATES", values=["0"], tiers=("quick", "standard", "thorough"), requires="ddp_muon", prior="neutral"),
    dict(name="KATAGO_MUON_NS_BATCH_SIZE", values=["64", "16"], tiers=("quick", "standard", "thorough"), requires="muon", prior="neutral"),
    dict(name="KATAGO_COMPILE_PER_BLOCK", values=["0"], tiers=("standard", "thorough"), requires="transformer", prior="default_favored"),
    dict(name="KATAGO_FUSED_ROPE_BACKWARD", values=["0"], tiers=("standard", "thorough"), requires="fused_rope", prior="default_favored"),
    dict(name="TORCHINDUCTOR_COORDINATE_DESCENT_TUNING", values=["1"], tiers=("standard", "thorough"), prior="neutral"),
    dict(name="KATAGO_PREFERRED_BLAS", values=["cublaslt"], tiers=("standard", "thorough"), prior="neutral"),
    dict(name="KATAGO_DDP_BUCKET_CAP_MB", values=["10", "50", "100"], tiers=("standard", "thorough"), requires="ddp", prior="neutral"),
    dict(name="KATAGO_FUSED_QKV_PROJ", values=["0"], tiers=("thorough",), requires="transformer", prior="default_favored"),
    dict(name="KATAGO_FLEX_ATTENTION", values=["0"], tiers=("thorough",), requires="flex_unpacked", prior="default_favored"),
    dict(name="KATAGO_COMPILE_MODE", values=["max-autotune-no-cudagraphs"], tiers=("thorough",), prior="neutral"),
    dict(name="KATAGO_DDP_STATIC_GRAPH", values=["0"], tiers=("thorough",), requires="ddp", prior="default_favored"),
]

# How strongly the default is favored. A change is kept if (gain - floor) > bias * standard error of the gain.
#   neutral: the default value was not chosen because it wins broadly (an arbitrary size, a library choice, an
#     option whose best value flips between GPUs), so the better-measured value is taken, with a small floor for
#     the risk of running a less-used code path.
#   default_favored: turning off an optimization that was measured to win on nearly every GPU and setup, so a
#     change needs clear evidence.
PRIORS = {
    "neutral": dict(bias=0.5, floor_arg="min_gain"),
    "default_favored": dict(bias=2.0, floor_arg="min_gain_default_favored"),
}
# The kernel configs each already beat the default in isolation and passed correctness checks; their combined
# whole-step effect is often within the noise, so they are kept unless measurably slower end to end.
KERNEL_CONFIG_BIAS = -1.0
# The final config must be faster than the code defaults by more than this many standard errors.
FINAL_BIAS = 1.0
BLOCKS_PER_TIER = {"quick": 2, "standard": 3, "thorough": 4}


class Log:
    def __init__(self, path):
        self.f = open(path, "a")

    def __call__(self, *args):
        line = " ".join(str(a) for a in args)
        print(line, flush=True)
        self.f.write(line + "\n")
        self.f.flush()


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-model-kind", required=True, help="Model config name, as in train.py")
    p.add_argument("-override-config", default=None, help='Model config overrides, as in benchmark_fresh_model.py, e.g. "attention_qk_norm=true"')
    p.add_argument("-batch-size", type=int, required=True, help="Batch size per GPU, as in the training run")
    p.add_argument("-multi-gpus", default=None, help="Comma-separated GPU ids for DDP, as the training run uses, e.g. 0,1")
    p.add_argument("-gpu", type=int, default=0, help="GPU id when not using -multi-gpus")
    p.add_argument("-optimizer", default="aurora", choices=["muon", "aurora", "adam", "sgd"])
    p.add_argument("-use-amp", action="store_true", help="fp16 autocast with GradScaler, as train.py -use-fp16")
    p.add_argument("-use-bf16", action="store_true", help="bf16 autocast, as train.py -use-bf16")
    p.add_argument("-attn-logit-penalty-cap", type=float, default=None)
    p.add_argument("-attn-logit-penalty-coeff", type=float, default=1e-3)
    p.add_argument("-attn-logit-penalty-batch-frac", type=float, default=1.0)
    p.add_argument("-wd-floor-frac", type=float, default=None)
    p.add_argument("-pos-len", type=int, default=19)
    p.add_argument("-distinct-batches", type=int, default=None,
                   help="Different batches each benchmark run cycles through, so that per-batch variation such as the "
                        "packed token count is measured. Default: up to 4, as many as -data holds")
    p.add_argument("-data", default=DEFAULT_DATA, help="npz file the benchmark batches come from")
    p.add_argument("-tier", default="standard", choices=["quick", "standard", "thorough"])
    p.add_argument("-output", required=True, help="Path of the performance config to write")
    p.add_argument("-max-memory-frac", type=float, default=0.9,
                   help="Reject settings whose benchmark peak memory exceeds this fraction of the GPU's memory (default 0.9)")
    p.add_argument("-min-gain", type=float, default=0.0025,
                   help="Minimum whole-step speedup to keep a change of a neutral setting (default 0.0025)")
    p.add_argument("-min-gain-default-favored", type=float, default=0.01,
                   help="Minimum whole-step speedup to turn off an optimization that usually wins (default 0.01)")
    p.add_argument("-kernel-min-gain", type=float, default=0.02, help="Minimum kernel speedup to keep a launch config (default 0.02)")
    p.add_argument("-iters", type=int, default=30, help="Timed steps per benchmark run (default 30)")
    p.add_argument("-warmup-iters", type=int, default=12, help="Untimed steps per benchmark run (default 12, minimum 10)")
    p.add_argument("-kernel-worker", default=None, help=argparse.SUPPRESS)  # internal: run phase 1 and write results here
    return vars(p.parse_args(argv))


# ---------------------------------------------------------------------------------------------------------
# Phase 1: kernel launch configs (runs in a child process)

def kernel_worker(args):
    import torch
    from katago.train import modelconfigs, perf_tuning
    from katago.train.model_pytorch import Model, get_flex_kernel_options
    from benchmark_fresh_model import apply_config_overrides, load_batch

    assert not os.environ.get("KATAGO_PERF_CONFIG"), "the kernel phase must run against the code defaults"
    size = args["tier"]
    log = print
    first_gpu = int(args["multi_gpus"].split(",")[0]) if args["multi_gpus"] else args["gpu"]
    torch.cuda.set_device(first_gpu)
    dev = torch.device("cuda", first_gpu)
    cfg = modelconfigs.config_of_name[args["model_kind"]].copy()
    apply_config_overrides(cfg, args["override_config"])
    model = Model(cfg, args["pos_len"])
    shapes = perf_tuning.model_kernel_shapes(model)
    props = torch.cuda.get_device_properties(dev)
    out = dict(shapes=shapes, gpu_name=props.name, gpu_memory_bytes=props.total_memory, kernel_configs={}, kernel_info={})
    # Written now and again at the end, so that the model's shapes and the GPU are known even if a candidate kernel
    # crashes this process.
    with open(args["kernel_worker"], "w") as f:
        json.dump(out, f, indent=1)
    batch = args["batch_size"]
    half = args["use_amp"] or args["use_bf16"]
    dtype = torch.bfloat16 if args["use_bf16"] else torch.float16
    if not half:
        print("Kernel phase skipped: the fused kernels are used only under fp16/bf16 autocast")
    elif shapes["attention"]:
        attn = shapes["attention"][0]
        if len(shapes["attention"]) > 1:
            print(f"Model has several attention shapes; tuning for the first: {attn}")
        packed = shapes["packed_tokens"]
        if packed:
            # Flex and the unpacked board attention are not used. Packing is only turned off in the thorough tier, and
            # then runs with their default launch configs.
            print("Tuning packed-sequence attention launch configs")
            data = load_batch(args["data"], batch, args["pos_len"], cfg, dev)
            board = data["binaryInputNCHW"][:, 0:1]
            best, info = perf_tuning.tune_varlen_attention(board, attn["num_heads"], attn["q_head_dim"], size, args["kernel_min_gain"], log, dtype=dtype)
            out["kernel_info"].update(info)
            out["kernel_configs"].update(best)
            del data, board
        if shapes["flex"] and not packed:
            default = get_flex_kernel_options(attn["q_head_dim"], attn["v_head_dim"])
            if default is not None:
                print("Tuning flex attention launch options")
                data = load_batch(args["data"], batch, args["pos_len"], cfg, dev)
                board = data["binaryInputNCHW"][:, 0:1]
                best, block_size, info = perf_tuning.tune_flex(board, attn["num_heads"], attn["q_head_dim"], default, size, args["kernel_min_gain"], log, dtype=dtype)
                out["kernel_info"]["flex_head_dim_32"] = info
                if best is not None:
                    out["kernel_configs"]["flex_head_dim_32"] = best
                if block_size is not None:
                    out["kernel_configs"]["flex_block_mask"] = {"BLOCK_SIZE": block_size}
                del data, board
        if shapes["flex"] and shapes["board_attention"] and not packed and attn["q_head_dim"] == attn["v_head_dim"]:
            print("Tuning board attention launch configs")
            data = load_batch(args["data"], batch, args["pos_len"], cfg, dev)
            board = data["binaryInputNCHW"][:, 0:1]
            best, info = perf_tuning.tune_board_attention(board, attn["num_heads"], attn["q_head_dim"], size, args["kernel_min_gain"], log, dtype=dtype)
            out["kernel_info"].update(info)
            out["kernel_configs"].update(best)
            del data, board
        if attn["fused_rope"]:
            print("Tuning fused RoPE launch configs")
            norm_batch = 0
            if args["attn_logit_penalty_cap"] is not None:
                norm_batch = max(1, int(math.ceil(batch * args["attn_logit_penalty_batch_frac"])))
            rope_board = None
            if packed:
                rope_board = load_batch(args["data"], batch, args["pos_len"], cfg, dev)["binaryInputNCHW"][:, 0:1]
            best, info = perf_tuning.tune_rope(batch, args["pos_len"], attn["num_heads"], attn["q_head_dim"], attn["v_head_dim"],
                                               attn["qk_norm"], norm_batch, size, args["kernel_min_gain"], log, board_mask=rope_board, dtype=dtype)
            out["kernel_info"].update(info)
            out["kernel_configs"].update(best)
    if half and shapes["swiglu"]:
        # One launch config serves every FFN shape, so tune on the largest and keep the result only if its
        # block sizes divide every shape.
        k, n = max(shapes["swiglu"], key=lambda s: s[0] * s[1])
        print(f"Tuning fused SwiGLU launch configs (K={k}, N={n})")
        best, info = perf_tuning.tune_swiglu(batch * args["pos_len"] ** 2, k, n, size, args["kernel_min_gain"], log, dtype=dtype)
        for name, c in best.items():
            if all(kk % c["BLOCK_K"] == 0 and nn % c["BLOCK_N"] == 0 for kk, nn in shapes["swiglu"]):
                out["kernel_configs"][name] = c
        out["kernel_info"].update(info)
        from katago.train import fused_swiglu
        if fused_swiglu.persistent_available(dev):
            print(f"Tuning persistent SwiGLU launch configs (K={k}, N={n})")
            best, info, usable = perf_tuning.tune_swiglu_persistent(batch * args["pos_len"] ** 2, k, n, size, args["kernel_min_gain"], log, dtype=dtype)
            out["kernel_info"].update(info)
            configs = {name: best.get(name, getattr(fused_swiglu, attr)) for name, attr in
                       (("swiglu_persistent_fwd", "_PERSISTENT_FWD_CONFIG"), ("swiglu_persistent_bwd", "_PERSISTENT_BWD_CONFIG"))}
            # Offered as a setting only when both kernels have a correct config that tiles every FFN shape, and their
            # combined time beats the default fused kernel's.
            faster = usable and (
                info["swiglu_persistent_fwd"]["best_us"] + info["swiglu_persistent_bwd"]["best_us"]
                < info["swiglu_persistent_fwd"]["shipped_us"] + info["swiglu_persistent_bwd"]["shipped_us"])
            if usable and not faster:
                print("  swiglu_persistent: slower than the default fused kernel here, not offered as a setting")
            shapes["swiglu_persistent"] = faster and all(
                fused_swiglu.persistent_supported_shape(kk, nn, configs["swiglu_persistent_fwd"], configs["swiglu_persistent_bwd"])
                for kk, nn in shapes["swiglu"])
            if shapes["swiglu_persistent"]:
                out["kernel_configs"].update(best)
    with open(args["kernel_worker"], "w") as f:
        json.dump(out, f, indent=1)


# ---------------------------------------------------------------------------------------------------------
# Phase 2 and 3 helpers: benchmark and preflight runs in subprocesses

def gpu_args(args):
    return ["-multi-gpus", args["multi_gpus"]] if args["multi_gpus"] else ["-gpu", str(args["gpu"])]


def free_port():
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("localhost", 0))
        return sock.getsockname()[1]


def run_child(cmd, env, timeout):
    """Run cmd in its own process group and return (returncode, combined output), or (None, output so far) if it
    timed out. On timeout the whole group is killed, including DDP worker processes it spawned."""
    import signal
    p = subprocess.Popen(cmd, env=env, cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         start_new_session=True)
    try:
        out, _ = p.communicate(timeout=timeout)
        return p.returncode, out
    except subprocess.TimeoutExpired:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        out, _ = p.communicate()
        return None, out


def common_setup_args(args):
    a = ["-model-kind", args["model_kind"], "-batch-size", str(args["batch_size"]), "-pos-len", str(args["pos_len"])]
    if args["override_config"]:
        a += ["-override-config", args["override_config"]]
    return a


def write_config(path, config):
    with open(path, "w") as f:
        json.dump(config, f, indent=1)


def warm_up(args, config, workdir, log, label):
    """A short discarded benchmark run with `config`. The first process to use a config compiles and autotunes
    its kernels, partly during the timed steps; later processes reuse inductor's on-disk caches. Returns
    False if the config fails to run."""
    return run_benchmark(args, config, workdir, log, label + " (warm-up)", iters=3, warmup_iters=3) is not None


def run_benchmark(args, config, workdir, log, label, iters=None, warmup_iters=None):
    """One trainloop benchmark run with `config`. Returns a dict with throughput, peak_gib, loss, or None."""
    path = os.path.join(workdir, "candidate.json")
    write_config(path, config)
    cmd = [sys.executable, os.path.join(HERE, "benchmark_fresh_model.py")] + common_setup_args(args) + gpu_args(args) + [
        "-optimizer", args["optimizer"], "-mode", "trainloop", "-data", args["data"],
        "-distinct-batches", str(args["distinct_batches"]), "-master-port", str(free_port()),
        "-num-iters", str(iters or args["iters"]), "-warmup-iters", str(warmup_iters or args["warmup_iters"])]
    if args["use_amp"]:
        cmd.append("-use-amp")
    if args["use_bf16"]:
        cmd.append("-use-bf16")
    if args["attn_logit_penalty_cap"] is not None:
        cmd += ["-attn-logit-penalty-cap", str(args["attn_logit_penalty_cap"]),
                "-attn-logit-penalty-coeff", str(args["attn_logit_penalty_coeff"]),
                "-attn-logit-penalty-batch-frac", str(args["attn_logit_penalty_batch_frac"])]
    if args["wd_floor_frac"] is not None:
        cmd += ["-wd-floor-frac", str(args["wd_floor_frac"])]
    env = clean_env()
    env["KATAGO_PERF_CONFIG"] = path
    returncode, text = run_child(cmd, env, timeout=3600)
    if returncode is None:
        log(f"    {label}: timed out")
        return None
    tp = re.search(r"Throughput: ([\d,.]+) samples/s", text)
    if returncode != 0 or tp is None:
        log(f"    {label}: benchmark failed (exit {returncode}): {tail(text)}")
        return None
    peak = re.search(r"Peak GPU memory \(rank 0\): ([\d.]+) GiB", text)
    loss = re.search(r"Final loss_sum: ([-\d.eE+naif]+)", text)
    warm = re.search(r"Warmup took ([\d.]+) s", text)
    skipped = re.search(r"Bad-gnorm batches: \d+/\d+ \((\d+) nonfinite", text)
    return dict(throughput=float(tp.group(1).replace(",", "")), peak_gib=float(peak.group(1)) if peak else None,
                loss=float(loss.group(1)) if loss else None, warmup_s=float(warm.group(1)) if warm else None,
                nonfinite_steps=int(skipped.group(1)) if skipped else None)


def run_preflight(args, config, workdir, log):
    path = os.path.join(workdir, "validate.json")
    write_config(path, config)
    cmd = [sys.executable, os.path.join(HERE, "check_training_paths.py")] + common_setup_args(args) + gpu_args(args) + [
        "-master-port", str(free_port())]
    if args["use_bf16"]:
        cmd.append("-use-bf16")
    if args["attn_logit_penalty_cap"] is not None:
        cmd += ["-attn-logit-penalty-cap", str(args["attn_logit_penalty_cap"]),
                "-attn-logit-penalty-batch-frac", str(args["attn_logit_penalty_batch_frac"])]
    env = clean_env()
    env["KATAGO_PERF_CONFIG"] = path
    returncode, text = run_child(cmd, env, timeout=7200)
    if returncode is None:
        log("    preflight timed out")
        return False
    passed = returncode == 0 and "PREFLIGHT PASSED" in text
    if not passed:
        log(f"    preflight FAILED: {tail(text, 1500)}")
    return passed


def clean_env():
    """The environment for child processes, without any performance settings of the caller, so that each
    child runs exactly the config it is given."""
    from katago.train import perf_config
    env = dict(os.environ)
    for name in list(perf_config.SETTING_NAMES) + ["KATAGO_PERF_CONFIG"]:
        env.pop(name, None)
    return env


class Stats:
    """Run-to-run noise of whole-step benchmark throughput on this machine, pooled over the tuning run.

    Every comparison is made of blocks of four runs in the order A B B A, so slow drift (clocks, temperature)
    cancels in each block's paired difference. Within a block, the two runs of the same config estimate the
    per-run relative noise sigma: (x1 - x2) / mean has variance 2 * sigma^2. A block's relative difference
    mean(B) / mean(A) - 1 then has a standard deviation of about sigma."""

    def __init__(self):
        self.pair_sq = []  # squared relative differences between two runs of the same config in one block

    def sigma(self):
        """Robust estimate: from the median absolute pair difference once there are a few pairs, so that one
        disturbed run (something else using the machine) does not inflate it. For a normal difference with
        variance 2 * sigma^2, the median absolute value is 0.6745 * sqrt(2) * sigma."""
        if not self.pair_sq:
            return None
        if len(self.pair_sq) < 4:
            return math.sqrt(sum(self.pair_sq) / (2 * len(self.pair_sq)))
        abs_diffs = sorted(math.sqrt(x) for x in self.pair_sq)
        n = len(abs_diffs)
        median = abs_diffs[n // 2] if n % 2 else (abs_diffs[n // 2 - 1] + abs_diffs[n // 2]) / 2
        # Floor: a perfectly quiet calibration would otherwise make every tiny difference significant.
        return max(median / (0.6745 * math.sqrt(2)), 0.001)

    def add_block(self, block):
        for x1, x2 in (block["a"], block["b"]):
            self.pair_sq.append(((x1 - x2) / ((x1 + x2) / 2)) ** 2)


def run_block(args, config_a, config_b, workdir, log, label_a, label_b):
    """One A B B A block. Returns a dict with the four throughputs, the block's relative difference, peak
    memory and warmup times, or None if a run failed."""
    runs = {}
    for i, which in enumerate(("a", "b", "b", "a")):
        r = run_benchmark(args, config_a if which == "a" else config_b, workdir, log, label_a if which == "a" else label_b)
        if r is None:
            return None
        runs.setdefault(which, []).append(r)
    a = [r["throughput"] for r in runs["a"]]
    b = [r["throughput"] for r in runs["b"]]
    return dict(a=a, b=b, d=mean(b) / mean(a) - 1.0,
                a_peak_gib=max(r["peak_gib"] or 0.0 for r in runs["a"]), b_peak_gib=max(r["peak_gib"] or 0.0 for r in runs["b"]),
                a_warmup_s=[r["warmup_s"] for r in runs["a"]], b_warmup_s=[r["warmup_s"] for r in runs["b"]],
                a_loss=runs["a"][0]["loss"], b_loss=runs["b"][0]["loss"])


def block_disturbed(block, sigma, n_pairs):
    """A block whose two runs of the current config (A) differ by much more than the noise seen so far, most likely
    from something else using the machine. Only judged once the noise estimate rests on a few pairs. Erratic runs of
    the candidate (B) do not exclude a block: they may be caused by the candidate itself, so they count against it."""
    if sigma is None or n_pairs < 4:
        return False
    x1, x2 = block["a"]
    return abs(x1 - x2) / ((x1 + x2) / 2) > 4 * math.sqrt(2) * sigma


def estimate(blocks, stats):
    """Mean paired relative gain of B over A and its standard error. The per-run noise is the larger of the pooled
    estimate and the candidate's own, from the spread of its two runs in each block, so that a candidate noisier
    than the machine's usual runs is not judged with too small an error."""
    ds = [b["d"] for b in blocks]
    gain = mean(ds)
    sigma = stats.sigma() or 0.0
    b_pairs = [((x1 - x2) / ((x1 + x2) / 2)) ** 2 for x1, x2 in (b["b"] for b in blocks)]
    sigma = max(sigma, math.sqrt(sum(b_pairs) / (2 * len(b_pairs))))
    se = sigma / math.sqrt(len(ds))
    if len(ds) >= 3:
        sd = math.sqrt(sum((d - gain) ** 2 for d in ds) / (len(ds) - 1))
        se = max(se, sd / math.sqrt(len(ds)))
    return gain, se


def sequential_compare(args, config_a, config_b, workdir, log, label_a, label_b, stats, bias, floor, max_blocks,
                       min_blocks=1):
    """Compare config B against A in A B B A blocks until the decision is clear or max_blocks usable blocks
    have been run.

    B is accepted if (gain - floor) > bias * standard error. Sampling stops early once the gain is clearly on
    one side of that bar (more than two standard errors away), or clearly far below zero. Blocks in which two
    runs of the same config disagree by far more than the noise (see block_disturbed) are excluded, judged
    again against the latest noise estimate as more runs come in, and replaced while the budget allows (up to
    two extra blocks). Returns a record with every block, the estimate, and the decision."""
    blocks = []
    rec = dict(a=label_a, b=label_b, bias=bias, floor=floor)

    def usable():
        sigma, n_pairs = stats.sigma(), len(stats.pair_sq)
        return [b for b in blocks if not block_disturbed(b, sigma, n_pairs)]

    while True:
        good = usable()
        if len(good) >= max_blocks or len(blocks) >= max_blocks + 2:
            break
        if len(good) >= min_blocks:
            gain, se = estimate(good, stats)
            if abs(gain - floor - bias * se) > 2 * se or gain < -0.05:
                break
        blk = run_block(args, config_a, config_b, workdir, log, label_a, label_b)
        if blk is None:
            rec.update(decision=False, reason="a benchmark run failed", gain=None, se=None, blocks=blocks, disturbed_blocks=[])
            return rec
        stats.add_block(blk)
        blocks.append(blk)
    good = usable()
    if not good:
        rec.update(decision=False, reason="every block was disturbed", gain=None, se=None, blocks=blocks, disturbed_blocks=[])
        return rec
    disturbed = [b for b in blocks if b not in good]
    if disturbed:
        log(f"    excluded {len(disturbed)} disturbed block(s): " + "; ".join(f"{b['a']} vs {b['b']}" for b in disturbed))
    gain, se = estimate(good, stats)
    rec.update(gain=gain, se=se, sigma=stats.sigma(), n_blocks=len(good), blocks=good, disturbed_blocks=disturbed,
               a_mean=mean([x for b in good for x in b["a"]]), b_mean=mean([x for b in good for x in b["b"]]),
               a_peak_gib=max(b["a_peak_gib"] for b in good), b_peak_gib=max(b["b_peak_gib"] for b in good),
               a_loss=good[0]["a_loss"], b_loss=good[0]["b_loss"])
    rec["decision"] = gain - floor > bias * se
    rec["reason"] = (f"gain {100 * gain:+.2f}% +- {100 * se:.2f}% {'clears' if rec['decision'] else 'does not clear'} "
                     f"the bar {100 * floor:.2f}% + {bias:g} x SE = {100 * (floor + bias * se):+.2f}%")
    return rec


def drop_last_change(config, log, why):
    if config["settings"]:
        name = list(config["settings"])[-1]
        log(f"  {why}; dropping {name}")
        return dict(config, settings={k: v for k, v in config["settings"].items() if k != name})
    log(f"  {why}; dropping the kernel configs")
    return dict(config, kernel_configs={})


def log_decision(log, rec):
    if rec.get("gain") is None:
        log(f"  {rec['label']}: {rec['reason']} -> not kept")
        return
    runs = "; ".join(f"{[round(x) for x in b['a']]} vs {[round(x) for x in b['b']]}" for b in rec["blocks"])
    log(f"  {rec['label']}: {rec['b_mean']:.1f} vs {rec['a_mean']:.1f} samples/s over {rec['n_blocks']} block(s) [{runs}], "
        f"peak {rec['b_peak_gib']:.1f} vs {rec['a_peak_gib']:.1f} GiB: {rec['reason']} -> {'KEEP' if rec['decision'] else 'not kept'}")


def log_summary(log, decisions, kernel, final_kernel_configs):
    log("Summary")
    log("  Kernel launch configs (phase 1, microbenchmarks), and whether the final config uses the tuned one:")
    for name, info in sorted(kernel.get("kernel_info", {}).items()):
        if not info:
            continue
        if not info.get("usable", True):
            log(f"    {name:22s} no correct config on this GPU")
            continue
        log(f"    {name:22s} default {info['default_us']:8.1f} us, best {info['best_us']:8.1f} us ({100 * info['gain']:+5.1f}%)"
            f"{' -> used' if name in final_kernel_configs else ''}")
    log("  Whole-step comparisons (phase 2 and 3), gain over the config at that point +- standard error:")
    for d in decisions:
        if d["kind"] in ("noise_calibration", "validation") or d.get("gain") is None:
            if d["kind"] == "validation":
                log(f"    {'validation':54s} {'passed' if d['decision'] else 'FAILED'}: {d['reason']}")
            elif d["kind"] != "noise_calibration":
                log(f"    {d['label'][:54]:54s} {d['reason']}")
            continue
        bar = d["floor"] + d["bias"] * d["se"]
        status = "KEEP" if d["decision"] and d.get("chosen", True) else ("accepted, not chosen" if d["decision"] else "-")
        prior = f" [{d['prior']}]" if d.get("prior") else ""
        log(f"    {(d['label'] + prior)[:54]:54s} {100 * d['gain']:+6.2f}% +- {100 * d['se']:4.2f}%  bar {100 * bar:+6.2f}%  "
            f"{d['n_blocks']} blk  {status}")


def tail(text, n=600):
    text = text.strip().replace("\n", " | ")
    return text[-n:]


def mean(xs):
    return sum(xs) / len(xs)


# ---------------------------------------------------------------------------------------------------------

def active_kernel_names(settings, shapes):
    """Names of the kernel launch configs whose kernels run with these settings (on top of the code defaults)."""
    def on(name, default="1"):
        return settings.get(name, default) != "0"
    names = set()
    per_block = on("KATAGO_COMPILE_PER_BLOCK")
    fused_rope = any(a["fused_rope"] for a in shapes["attention"]) and per_block and on("KATAGO_FUSED_ROPE_BACKWARD") \
        and on("KATAGO_FUSED_QKV_PROJ")
    if fused_rope:
        names |= {"rope_fwd", "rope_bwd", "rope_qkn_bwd"}
    packed = shapes.get("packed_tokens", False) and fused_rope and on("KATAGO_PACKED_TOKENS")
    if packed:
        names |= {"board_attn_varlen_fwd", "board_attn_varlen_bwd"}
    elif shapes["flex"] and on("KATAGO_FLEX_ATTENTION"):
        if settings.get("KATAGO_ATTENTION_KERNEL") == "board":
            names |= {"board_attn_fwd", "board_attn_bwd"}
        else:
            names |= {"flex_head_dim_32", "flex_block_mask"}
    if shapes["swiglu"] and on("KATAGO_FUSED_SWIGLU_KERNEL"):
        if settings.get("KATAGO_FUSED_SWIGLU_PERSISTENT") == "1":
            names |= {"swiglu_persistent_fwd", "swiglu_persistent_bwd"}
        else:
            names |= {"swiglu_fwd", "swiglu_bwd"}
    return names


def setting_applies(cand, args, shapes):
    req = cand.get("requires")
    ddp = bool(args["multi_gpus"]) and len(args["multi_gpus"].split(",")) > 1
    muon = args["optimizer"] in ("muon", "aurora")
    if req is None:
        return True
    return {
        "fused_swiglu": bool(shapes["swiglu"]) and (args["use_amp"] or args["use_bf16"]),
        "ddp": ddp,
        "muon": muon,
        "ddp_muon": ddp and muon,
        "transformer": bool(shapes["attention"]),
        "fused_rope": any(a["fused_rope"] for a in shapes["attention"]),
        "flex": shapes["flex"],
        "flex_unpacked": shapes["flex"] and not shapes.get("packed_tokens", False),
        "board_attention": (shapes["flex"] and shapes.get("board_attention", False) and not shapes.get("packed_tokens", False)
                            and (args["use_amp"] or args["use_bf16"])),
        "packed_tokens": shapes.get("packed_tokens", False),
        "swiglu_persistent": shapes.get("swiglu_persistent", False) and (args["use_amp"] or args["use_bf16"]),
    }[req]


def main():
    args = parse_args()
    if args["kernel_worker"]:
        kernel_worker(args)
        return
    if args["use_amp"] and args["use_bf16"]:
        raise ValueError("-use-amp and -use-bf16 are mutually exclusive")
    if args["warmup_iters"] < 10:
        raise ValueError("-warmup-iters must be at least 10: GradScaler calibration and late compiles fall in the first steps")
    if args["distinct_batches"] is None:
        import numpy as np
        with np.load(args["data"]) as npz:
            rows = npz["globalInputNC"].shape[0]
        args["distinct_batches"] = max(1, min(4, rows // args["batch_size"]))
    out_path = os.path.abspath(args["output"])
    workdir = tempfile.mkdtemp(prefix="tune_training_perf_", dir=os.path.dirname(out_path))
    log = Log(out_path + ".log")
    started = datetime.datetime.now()
    log(f"tune_training_perf started {started.isoformat(timespec='seconds')}, tier {args['tier']}, workdir {workdir}")
    log("Setup: " + " ".join(f"{k}={v}" for k, v in args.items() if k not in ("kernel_worker",)))
    from katago.train import perf_config
    inherited = sorted(name for name in perf_config.SETTING_NAMES | {"KATAGO_PERF_CONFIG"} if name in os.environ)
    if inherited:
        log(f"  WARNING: {', '.join(inherited)} set in this shell. The tuning runs ignore them, but a training run started "
            "from this shell would use them in place of the config's values.")

    # Phase 1
    log("Phase 1: kernel launch configs")
    kernel_out = os.path.join(workdir, "kernels.json")
    returncode, text = run_child([sys.executable, os.path.abspath(__file__)] + sys.argv[1:] + ["-kernel-worker", kernel_out],
                                 clean_env(), timeout=3 * 3600)
    names = sorted(list(perf_config.KERNEL_CONFIG_NAMES) + ["swiglu_persistent"], key=len, reverse=True)
    kernel_line = re.compile(r"  (%s)[: ]" % "|".join(names))
    for line in (text or "").splitlines():
        # Kernel result lines start with "  <kernel config name>". Other indented output (such as compiler dumps for
        # candidate configs that fail to compile) is left out of the log.
        if line.startswith(("Tuning", "Kernel phase", "Model has")) or kernel_line.match(line):
            log(line)
    kernel = None
    if os.path.exists(kernel_out):
        with open(kernel_out) as f:
            kernel = json.load(f)
    if returncode != 0:
        why = "timed out" if returncode is None else f"failed (exit {returncode})"
        log(f"Kernel phase {why}, continuing without kernel configs: {tail(text, 1500)}")
        if kernel is not None:
            kernel = dict(kernel, kernel_configs={})
    if kernel is None:
        log("ERROR: the kernel phase did not get far enough to describe the model; cannot tune.")
        sys.exit(1)
    shapes = kernel["shapes"]
    gpu_mem_gib = kernel["gpu_memory_bytes"] / 2**30 if kernel["gpu_memory_bytes"] else None
    mem_limit = args["max_memory_frac"] * gpu_mem_gib if gpu_mem_gib else None

    # Phase 2
    log("Phase 2: settings")
    max_blocks = BLOCKS_PER_TIER[args["tier"]]
    stats = Stats()
    decisions = []
    defaults = dict(version=1, settings={}, kernel_configs={})
    all_kernel_configs = dict(kernel["kernel_configs"])

    def active_configs(settings):
        names = active_kernel_names(settings, shapes)
        return {k: v for k, v in all_kernel_configs.items() if k in names}

    # Kernel configs are judged for the kernels that run in the config being tested. Those of kernels that only a
    # later setting turns on are judged after the settings (see below).
    current = dict(version=1, settings={}, kernel_configs=active_configs({}))
    judged_kernel_configs = set(current["kernel_configs"])
    if not warm_up(args, defaults, workdir, log, "defaults"):
        log("The benchmark fails with the code defaults; cannot tune.")
        sys.exit(1)
    if current["kernel_configs"] and not warm_up(args, current, workdir, log, "kernel configs"):
        log("  the kernel configs fail end to end; dropping them")
        current["kernel_configs"] = {}
    if current["kernel_configs"]:
        # This first comparison also calibrates the noise estimate, so it always runs at least three blocks.
        rec = sequential_compare(args, defaults, current, workdir, log, "defaults", "kernel configs", stats,
                                 bias=KERNEL_CONFIG_BIAS, floor=0.0, max_blocks=max(3, max_blocks), min_blocks=3)
        rec.update(kind="kernel_configs", label="kernel configs " + ",".join(sorted(current["kernel_configs"])))
        decisions.append(rec)
        log_decision(log, rec)
        if not rec["decision"]:
            current["kernel_configs"] = {}
    else:
        rec = sequential_compare(args, defaults, defaults, workdir, log, "defaults", "defaults", stats,
                                 bias=0.0, floor=0.0, max_blocks=3, min_blocks=3)
        rec.update(kind="noise_calibration", label="defaults vs defaults (noise calibration)", decision=None, reason="")
        decisions.append(rec)
    if stats.sigma() is None:
        log("  the first comparison failed; measuring the noise with the code defaults instead")
        rec = sequential_compare(args, defaults, defaults, workdir, log, "defaults", "defaults", stats,
                                 bias=0.0, floor=0.0, max_blocks=3, min_blocks=3)
        rec.update(kind="noise_calibration", label="defaults vs defaults (noise calibration)", decision=None, reason="")
        decisions.append(rec)
    sigma = stats.sigma()
    if sigma is None:
        log("ERROR: benchmark runs keep failing on this machine; cannot tune.")
        sys.exit(1)
    log(f"  per-run noise {100 * sigma:.2f}% (relative standard deviation of one benchmark run)")
    if sigma > 0.03:
        log(f"  WARNING: runs on this machine vary by {100 * sigma:.1f}%; small gains cannot be resolved within the "
            "run budget. Consider a quieter machine or more -iters.")
    if mem_limit is not None:
        log(f"  memory limit {mem_limit:.1f} GiB ({args['max_memory_frac']} of {gpu_mem_gib:.1f} GiB)")

    for cand in SETTING_CANDIDATES:
        if args["tier"] not in cand["tiers"] or not setting_applies(cand, args, shapes):
            continue
        prior = PRIORS[cand["prior"]]
        accepted = []
        for value in cand["values"]:
            trial = dict(current, settings=dict(current["settings"], **{cand["name"]: value}))
            label = f"{cand['name']}={value}"
            base = dict(kind="setting", setting=cand["name"], value=value, prior=cand["prior"], label=label)
            if not warm_up(args, trial, workdir, log, label):
                rec = dict(base, decision=False, reason="the config fails to run", gain=None, se=None, blocks=[])
            else:
                rec = sequential_compare(args, current, trial, workdir, log, "current", label, stats,
                                         bias=prior["bias"], floor=args[prior["floor_arg"]], max_blocks=max_blocks)
                rec.update(base)
                if rec["decision"] and mem_limit is not None and rec["b_peak_gib"] > mem_limit:
                    rec["decision"] = False
                    rec["reason"] += f"; but peak memory {rec['b_peak_gib']:.1f} GiB exceeds the limit {mem_limit:.1f} GiB"
            decisions.append(rec)
            log_decision(log, rec)
            if rec["decision"]:
                accepted.append((rec["gain"], value, trial, rec))
        if accepted:
            # The values of one setting are alternatives; keep the best-measured accepted one.
            gain, value, trial, rec = max(accepted, key=lambda x: x[0])
            rec["chosen"] = True
            for other in accepted:
                if other[3] is not rec:
                    other[3]["chosen"] = False
                    other[3]["reason"] += f"; {cand['name']}={value} measured better"
            if len(accepted) > 1:
                log(f"  keeping {cand['name']}={value}, the best of the accepted values")
            current = trial

    # Kernel configs of kernels turned on by the chosen settings, and none of kernels they turned off.
    active = active_configs(current["settings"])
    pending = {k: v for k, v in active.items() if k not in judged_kernel_configs}
    current["kernel_configs"] = {k: v for k, v in current["kernel_configs"].items() if k in active}
    if pending:
        trial = dict(current, kernel_configs=dict(current["kernel_configs"], **pending))
        label = "kernel configs " + ",".join(sorted(pending))
        if not warm_up(args, trial, workdir, log, label):
            rec = dict(kind="kernel_configs", label=label, decision=False, reason="the config fails to run", gain=None, se=None, blocks=[])
        else:
            rec = sequential_compare(args, current, trial, workdir, log, "current", label, stats,
                                     bias=KERNEL_CONFIG_BIAS, floor=0.0, max_blocks=max_blocks)
            rec.update(kind="kernel_configs", label=label)
        decisions.append(rec)
        log_decision(log, rec)
        if rec["decision"]:
            current = trial

    # Phase 3
    log("Phase 3: validation")
    validation_retried = False
    while True:
        if not current["settings"] and not current["kernel_configs"]:
            log("  nothing beats the code defaults; writing an empty config")
            break
        final_runs = [run_benchmark(args, current, workdir, log, "final"), run_benchmark(args, defaults, workdir, log, "defaults")]
        ok_runs = final_runs[0] is not None and final_runs[1] is not None
        loss_ok = False
        if ok_runs and final_runs[0]["loss"] is not None and final_runs[1]["loss"] is not None:
            # Under fp16 the gradient scaler skips the first steps whose gradients overflow. Kernels that sum in a
            # different order can make one borderline step overflow or not, so the runs then differ by a whole
            # optimizer step and their losses legitimately differ by a fraction of a percent. With equal skip counts
            # the losses must agree closely. The gradient comparison against the plain PyTorch path in the
            # preflight is the main correctness check either way.
            same_steps = final_runs[0].get("nonfinite_steps") == final_runs[1].get("nonfinite_steps")
            tolerance = 0.001 if same_steps else 0.01
            loss_ok = abs(final_runs[0]["loss"] - final_runs[1]["loss"]) <= tolerance * abs(final_runs[1]["loss"])
        if ok_runs:
            log(f"  final loss {final_runs[0]['loss']} vs defaults {final_runs[1]['loss']}, steps skipped by the gradient "
                f"scaler {final_runs[0].get('nonfinite_steps')} vs {final_runs[1].get('nonfinite_steps')}" + ("" if loss_ok else " -> MISMATCH"))
        preflight_ok = ok_runs and loss_ok and run_preflight(args, current, workdir, log)
        if not preflight_ok and not validation_retried:
            # One more try before dropping a change, in case the failure was a one-off (a crashed run, a port in use).
            validation_retried = True
            log("  validation failed; trying it once more before dropping a change")
            continue
        validation_retried = False
        decisions.append(dict(kind="validation", label="validation", decision=preflight_ok, gain=None, se=None, blocks=[],
                              reason="final loss matches and preflight passed" if preflight_ok else
                              ("final loss mismatch" if ok_runs and not loss_ok else "benchmark or preflight failed"),
                              config=dict(settings=current["settings"], kernel_configs=sorted(current["kernel_configs"]))))
        if preflight_ok:
            log("  preflight passed")
            break
        current = drop_last_change(current, log, "validation failed")

    validated = json.dumps(current, sort_keys=True)
    final_retried = False
    while current["settings"] or current["kernel_configs"]:
        rec = sequential_compare(args, defaults, current, workdir, log, "defaults", "final", stats,
                                 bias=FINAL_BIAS, floor=0.0, max_blocks=max(2, max_blocks), min_blocks=2)
        rec.update(kind="final", label="final config vs code defaults",
                   config=dict(settings=current["settings"], kernel_configs=sorted(current["kernel_configs"])))
        decisions.append(rec)
        log_decision(log, rec)
        if rec["gain"] is None:
            if not final_retried:
                final_retried = True
                log("  the comparison with the defaults failed; trying it once more")
                continue
            log("  WARNING: the comparison with the code defaults could not be completed. Keeping the validated config, "
                "each of whose changes was measured faster on its own; check the failed runs above.")
            break
        if rec["decision"]:
            break
        # Not measurably faster than the defaults: the settings were kept on unlucky measurements, or do not
        # combine well. Drop the most recently added change and check again.
        current = drop_last_change(current, log, "not measurably faster than the defaults")
    if json.dumps(current, sort_keys=True) != validated and (current["settings"] or current["kernel_configs"]):
        log("  validating the reduced config")
        if not run_preflight(args, current, workdir, log):
            log("  reduced config failed validation; writing an empty config")
            current = dict(current, settings={}, kernel_configs={})

    import torch
    import triton
    ngpu = len(args["multi_gpus"].split(",")) if args["multi_gpus"] else 1
    current["tuned_for"] = dict(
        gpu_name=kernel["gpu_name"], num_gpus=ngpu, model_kind=args["model_kind"], override_config=args["override_config"],
        batch_size=args["batch_size"], optimizer=args["optimizer"], precision="bf16" if args["use_bf16"] else ("fp16" if args["use_amp"] else "fp32"),
        attn_logit_penalty_cap=args["attn_logit_penalty_cap"], attn_logit_penalty_batch_frac=args["attn_logit_penalty_batch_frac"],
        wd_floor_frac=args["wd_floor_frac"], torch_version=torch.__version__, triton_version=triton.__version__,
        tier=args["tier"], date=started.isoformat(timespec="seconds"),
    )
    report_path = out_path + ".report.json"
    finals = [d for d in decisions if d["kind"] == "final" and d.get("gain") is not None]
    current["measurements"] = dict(
        report=report_path, per_run_noise=stats.sigma(),
        final=dict(gain=finals[-1]["gain"], se=finals[-1]["se"], tuned=finals[-1]["b_mean"], default=finals[-1]["a_mean"],
                   tuned_peak_gib=finals[-1]["b_peak_gib"], default_peak_gib=finals[-1]["a_peak_gib"]) if finals else None,
        decisions=[dict(label=d["label"], gain=d.get("gain"), se=d.get("se"), decision=d.get("decision"), chosen=d.get("chosen"))
                   for d in decisions if d["kind"] != "noise_calibration"],
    )
    write_config(out_path, current)
    with open(report_path, "w") as f:
        json.dump(dict(setup={k: v for k, v in args.items() if k != "kernel_worker"}, tuned_for=current["tuned_for"],
                       per_run_noise=stats.sigma(), priors=PRIORS, kernel_config_bias=KERNEL_CONFIG_BIAS, final_bias=FINAL_BIAS,
                       kernel_phase=kernel, decisions=decisions,
                       config=dict(settings=current["settings"], kernel_configs=current["kernel_configs"])), f, indent=1)
    log_summary(log, decisions, kernel, current["kernel_configs"])
    log(f"Wrote {out_path} after {(datetime.datetime.now() - started).total_seconds() / 60:.0f} min: "
        f"settings {current['settings']}, kernel configs {sorted(current['kernel_configs'])}")
    log(f"Every measurement and decision is in {report_path}")
    log(f"Use it with: KATAGO_PERF_CONFIG={out_path} python train.py ...")


if __name__ == "__main__":
    main()

"""Kernel launch config tuning for tune_training_perf.py.

Each tune_* function times candidate launch configs for one of the custom kernels at the exact shapes a
training setup uses, checks every candidate's outputs (and gradients) against the code's default config, and
returns the fastest valid config if it beats the default by at least min_gain, else None. Candidates that
fail to compile or launch (for example, too much shared memory on this GPU) are skipped.

These functions must run in a process without an active performance config (KATAGO_PERF_CONFIG unset), so
that the code defaults they compare against are the real defaults.
"""

import itertools
import math

import torch
import triton

GRID_SIZES = ("quick", "standard", "thorough")


def _bench_us(fn, warmup=10, rep=80):
    return 1000.0 * triton.testing.do_bench(fn, warmup=warmup, rep=rep)


def _retime_alternating(call, set_config, default, best, launch=None, rounds=2):
    """Time `default` and `best` again in alternating order and return their mean times in microseconds.
    Either `call` with `set_config` (which installs a config for `call`), or `launch(config)`."""
    times = {"default": [], "best": []}
    try:
        for _ in range(rounds):
            for which in ("default", "best", "best", "default"):
                cfg = default if which == "default" else best
                if launch is not None:
                    times[which].append(_bench_us(lambda: launch(cfg)))
                else:
                    set_config(cfg)
                    times[which].append(_bench_us(call))
    finally:
        if set_config is not None:
            set_config(default)
    return sum(times["default"]) / len(times["default"]), sum(times["best"]) / len(times["best"])


def _rel(a, b):
    a = a.double()
    b = b.double()
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


def model_kernel_shapes(model):
    """Shapes of the custom-kernel calls of a katago.train.model_pytorch.Model: a list of distinct attention
    shapes and a list of distinct fused SwiGLU (K, N) shapes, with which fused paths each uses."""
    from katago.train.model_pytorch import TransformerAttentionBlock, TransformerFFNBlock
    attn = []
    ffn = []
    for m in model.modules():
        if isinstance(m, TransformerAttentionBlock):
            entry = dict(
                num_heads=m.num_heads, q_head_dim=m.q_head_dim, v_head_dim=m.v_head_dim,
                fused_rope=bool(m.fused_rope_backward), qk_norm=bool(m.use_qk_norm),
            )
            if entry not in attn:
                attn.append(entry)
        if isinstance(m, TransformerFFNBlock) and m.fused_swiglu_kernel:
            entry = (m.c_main, m.ffn_dim)
            if entry not in ffn:
                ffn.append(entry)
    board = bool(attn) and all(a["q_head_dim"] == a["v_head_dim"] and a["q_head_dim"] in (16, 32, 64, 128) for a in attn)
    return dict(attention=attn, swiglu=ffn, flex=bool(getattr(model, "use_flex_attention", False)), board_attention=board)


# ---------------------------------------------------------------------------------------------------------
# Flex attention

def _flex_grids(size):
    if size == "quick":
        fwd = itertools.product([64, 128], [32, 64], [2, 3], [2, 4])
        bwd = [(m1, n1, st, nw) for m1, n1, st, nw in itertools.product([16, 32], [64, 128], [2, 3], [4])]
    elif size == "standard":
        fwd = itertools.product([32, 64, 128], [32, 64, 128], [1, 2, 3, 4], [2, 4, 8])
        bwd = [c for c in itertools.product([16, 32, 64], [32, 64, 128], [1, 2, 3, 4], [4, 8]) if c[1] % c[0] == 0]
    else:
        fwd = itertools.product([16, 32, 64, 128], [16, 32, 64, 128], [1, 2, 3, 4, 5], [1, 2, 4, 8])
        bwd = [c for c in itertools.product([16, 32, 64, 128], [16, 32, 64, 128], [1, 2, 3, 4, 5], [2, 4, 8]) if c[1] % c[0] == 0]
    return list(fwd), list(bwd)


def tune_flex(board_mask, num_heads, head_dim, default_opts, size="standard", min_gain=0.02, log=print):
    """Tune flex attention kernel_options for head dim `head_dim` with the board key mask of `board_mask`
    ((B, 1, H, W) or (B, S) 0/1), with the default 128-token block mask and, except for size "quick", also with a
    64-token block mask. Returns (options or None, block mask size or None, info dict); None means keep the
    default."""
    import torch._functorch.config
    from torch.nn.attention.flex_attention import flex_attention, create_block_mask

    torch._functorch.config.donated_buffer = False  # backward is timed on a retained graph
    dev = board_mask.device
    batch = board_mask.shape[0]
    seq = board_mask[0].numel()
    keys_onboard = board_mask.reshape(batch, seq) > 0.5
    onboard = keys_onboard.reshape(batch, 1, seq, 1)
    scale = 1.0 / math.sqrt(head_dim)
    gen = torch.Generator(device=dev).manual_seed(0)
    q0, k0, v0, g0 = [torch.randn(batch, num_heads, seq, head_dim, device=dev, dtype=torch.float16, generator=gen) for _ in range(4)]

    def mask_mod(b, h, q_idx, kv_idx):
        return keys_onboard[b, kv_idx]

    block_masks = {}

    def get_block_mask(block_size):
        # The same mask as katago.train.model_pytorch.build_flex_attention_block_mask, at a chosen block size.
        if block_size not in block_masks:
            block_masks[block_size] = create_block_mask(mask_mod, batch, None, seq, seq, device=dev, BLOCK_SIZE=block_size, _compile=True)
        return block_masks[block_size]

    def reference():
        keymask = keys_onboard.reshape(batch, 1, 1, seq)
        q, k, v = [t.float().requires_grad_(True) for t in (q0, k0, v0)]
        p = torch.softmax(torch.where(keymask, (q @ k.transpose(-1, -2)) * scale, float("-inf")), dim=-1)
        o = p @ v
        return [o.detach()] + list(torch.autograd.grad(o, (q, k, v), g0.float()))

    def masked(t):
        return torch.where(onboard, t.float(), 0.0)

    ref = [masked(t) for t in reference()]

    def trial(opts, block_size):
        """(fwd us, bwd us, max relative error vs the fp32 reference, all finite), or None if it fails."""
        try:
            torch._dynamo.reset()
            flex = torch.compile(flex_attention, dynamic=False, fullgraph=True)
            bm = get_block_mask(block_size)
            q, k, v = [t.clone().requires_grad_(True) for t in (q0, k0, v0)]
            ko = dict(opts)
            o = flex(q, k, v, block_mask=bm, scale=scale, kernel_options=ko)
            grads = torch.autograd.grad(o, (q, k, v), g0, retain_graph=True)
            err = max(_rel(masked(a), b) for a, b in zip([o.detach()] + list(grads), ref))
            finite = all(torch.isfinite(t).all().item() for t in [o] + list(grads))
            fwd = _bench_us(lambda: flex(q, k, v, block_mask=bm, scale=scale, kernel_options=ko))
            bwd = _bench_us(lambda: torch.autograd.grad(o, (q, k, v), g0, retain_graph=True))
            return fwd, bwd, err, finite
        except Exception:
            return None

    base = trial(default_opts, 128)
    if base is None:
        log("  flex: the default options fail here; not tuning flex")
        return None, None, {}
    base_fwd, base_bwd, base_err, _ = base
    tol = 2 * base_err + 2e-4
    log(f"  flex default: fwd {base_fwd:.1f} us, bwd {base_bwd:.1f} us, error vs fp32 {base_err:.1e}")

    searched = []  # every candidate timed in the search, for the tuner's report (in-process timings)

    def valid(r):
        return r is not None and r[3] and r[2] <= tol

    def note(opts, block_size, r):
        searched.append(dict(block_size=block_size, options=opts, fwd_us=r[0] if r else None, bwd_us=r[1] if r else None,
                             error=r[2] if r else None, ok=valid(r)))

    def search(start, block_size):
        """Greedy search from `start`: forward tiles, then backward tiles, then BLOCKS_ARE_CONTIGUOUS, each step
        judged by forward plus backward time (forward options can change the backward's speed). Tiles larger
        than the block mask's block size are not allowed by flex and are skipped."""
        r = trial(start, block_size)
        if not valid(r):
            return None
        best, best_fwd, best_bwd = dict(start), r[0], r[1]
        fwd_grid, bwd_grid = _flex_grids(size)
        for bm, bn, st, nw in fwd_grid:
            if bm > block_size or bn > block_size:
                continue
            cand = dict(best, fwd_BLOCK_M=bm, fwd_BLOCK_N=bn, fwd_num_stages=st, fwd_num_warps=nw)
            r = trial(cand, block_size)
            note(cand, block_size, r)
            if valid(r) and r[0] + r[1] < best_fwd + best_bwd:
                best, best_fwd, best_bwd = cand, r[0], r[1]
        for m1, n1, st, nw in bwd_grid:
            if m1 > block_size or n1 > block_size:
                continue
            cand = dict(best, bwd_BLOCK_M1=m1, bwd_BLOCK_N1=n1, bwd_BLOCK_M2=n1, bwd_BLOCK_N2=m1, bwd_num_stages=st, bwd_num_warps=nw)
            r = trial(cand, block_size)
            note(cand, block_size, r)
            if valid(r) and r[0] + r[1] < best_fwd + best_bwd:
                best, best_fwd, best_bwd = cand, r[0], r[1]
        for contig in (True, False):
            cand = dict(best, BLOCKS_ARE_CONTIGUOUS=contig)
            r = trial(cand, block_size)
            if valid(r) and r[0] + r[1] < best_fwd + best_bwd:
                best, best_fwd, best_bwd = cand, r[0], r[1]
        log(f"  flex with {block_size}-token block mask: fwd {best_fwd:.1f} us, bwd {best_bwd:.1f} us {best}")
        return best, best_fwd + best_bwd

    candidates = []
    found = search(default_opts, 128)
    if found is not None:
        candidates.append((found[1], found[0], 128))
    if size != "quick":
        start64 = dict(default_opts, fwd_BLOCK_M=64, fwd_BLOCK_N=32, bwd_BLOCK_M1=32, bwd_BLOCK_N1=64, bwd_BLOCK_M2=64, bwd_BLOCK_N2=32)
        found = search(start64, 64)
        if found is not None:
            candidates.append((found[1], found[0], 64))
    if not candidates:
        return None, None, {}
    _, best, block_size = min(candidates, key=lambda c: c[0])
    if not valid(trial(best, block_size)):
        log("  flex: best candidate failed its final check; keeping the default")
        return None, None, {}
    # Timings within this process, after many recompiles, were seen to be off by several percent in either
    # direction, which is fine for ranking candidates but not for the final decision. Compare the default and
    # the winner in fresh processes, alternating.
    default_runs, best_runs = [], []
    for which in ("default", "best", "best", "default", "default", "best"):
        t = _flex_time_fresh_process(board_mask, num_heads, head_dim, default_opts if which == "default" else best,
                                     128 if which == "default" else block_size)
        if t is not None:
            (default_runs if which == "default" else best_runs).append(t)
    if not default_runs or not best_runs:
        log("  flex: the fresh-process timing failed; keeping the default")
        return None, None, {}
    default_us, best_us = sum(default_runs) / len(default_runs), sum(best_runs) / len(best_runs)
    gain = default_us / best_us - 1.0
    info = dict(default_us=default_us, best_us=best_us, gain=gain, best=best, block_size=block_size,
                default_runs_us=default_runs, best_runs_us=best_runs, searched=searched)
    log(f"  flex best: {block_size}-token blocks, {best_us:.1f} us vs default {default_us:.1f} us ({100 * gain:+.1f}%)")
    if gain < min_gain:
        return None, None, info
    return best, (block_size if block_size != 128 else None), info


def _flex_time_fresh_process(board_mask, num_heads, head_dim, opts, block_size):
    """Forward plus backward microseconds of flex attention with `opts` and `block_size`, timed in a new
    process. None if it fails."""
    import json
    import os
    import subprocess
    import sys
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        mask_path = os.path.join(d, "mask.pt")
        torch.save(board_mask.detach().cpu(), mask_path)
        env = dict(os.environ)
        env.pop("KATAGO_PERF_CONFIG", None)
        cmd = [sys.executable, "-m", "katago.train.perf_tuning", "flex_time", mask_path, str(board_mask.device.index or 0),
               str(num_heads), str(head_dim), str(block_size), json.dumps(opts)]
        p = subprocess.run(cmd, env=env, capture_output=True, text=True, cwd=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
        for line in p.stdout.splitlines():
            if line.startswith("FLEX_TIME "):
                return float(line.split()[1])
    return None


def _flex_time_main(mask_path, device_index, num_heads, head_dim, block_size, opts_json):
    import json
    import torch._functorch.config
    from torch.nn.attention.flex_attention import flex_attention, create_block_mask
    torch._functorch.config.donated_buffer = False
    torch.cuda.set_device(device_index)
    dev = torch.device("cuda", device_index)
    board = torch.load(mask_path).to(dev)
    batch = board.shape[0]
    seq = board[0].numel()
    keys_onboard = board.reshape(batch, seq) > 0.5
    bm = create_block_mask(lambda b, h, q_idx, kv_idx: keys_onboard[b, kv_idx], batch, None, seq, seq, device=dev,
                           BLOCK_SIZE=block_size, _compile=True)
    gen = torch.Generator(device=dev).manual_seed(0)
    q, k, v, g = [torch.randn(batch, num_heads, seq, head_dim, device=dev, dtype=torch.float16, generator=gen) for _ in range(4)]
    for t in (q, k, v):
        t.requires_grad_(True)
    opts = json.loads(opts_json)
    flex = torch.compile(flex_attention, dynamic=False, fullgraph=True)
    f = lambda: flex(q, k, v, block_mask=bm, scale=1.0 / math.sqrt(head_dim), kernel_options=opts)
    o = f()
    fwd = _bench_us(f, warmup=50, rep=300)
    bwd = _bench_us(lambda: torch.autograd.grad(o, (q, k, v), g, retain_graph=True), warmup=50, rep=300)
    print(f"FLEX_TIME {fwd + bwd}")


# ---------------------------------------------------------------------------------------------------------
# Board attention (katago/train/board_attention.py)

def tune_board_attention(board_mask, num_heads, head_dim, size="standard", min_gain=0.02, log=print):
    """Tune the board attention forward and backward launch configs with the key mask of `board_mask`
    ((B, 1, H, W) or (B, S) 0/1). Returns ({kernel config name: config}, info). Also reports flex attention with
    its current default options for comparison, in info["flex_us"]."""
    from katago.train import board_attention as ba

    dev = board_mask.device
    batch = board_mask.shape[0]
    seq = board_mask[0].numel()
    keymask = (board_mask.reshape(batch, seq) > 0.5).to(torch.int8)
    onboard = keymask.bool().reshape(batch, 1, seq, 1)
    scale = 1.0 / math.sqrt(head_dim)
    gen = torch.Generator(device=dev).manual_seed(0)
    q, k, v, g = [torch.randn(batch, num_heads, seq, head_dim, device=dev, dtype=torch.float16, generator=gen) for _ in range(4)]

    def masked(t):
        return torch.where(onboard, t.float(), 0.0)

    qf, kf, vf = [t.float().requires_grad_(True) for t in (q, k, v)]
    p = torch.softmax(torch.where(keymask.bool()[:, None, None, :], (qf @ kf.transpose(-1, -2)) * scale, float("-inf")), dim=-1)
    of = p @ vf
    ref = [masked(t) for t in [of.detach()] + list(torch.autograd.grad(of, (qf, kf, vf), g.float()))]
    del qf, kf, vf, p, of
    base_err = None

    def check(outs):
        return max(_rel(masked(a), b) for a, b in zip(outs, ref))

    if size == "quick":
        fwd_grid = [dict(BLOCK_M=bm, BLOCK_N=bn, num_warps=4, num_stages=st, SKIP_EMPTY=sk)
                    for bm, bn, st, sk in itertools.product([64, 128], [64, 128], [2, 3], [False, True])]
        bwd_grid = [dict(BLOCK_M=bm, BLOCK_N=bn, num_warps=4, num_stages=st, WARP_SPEC=ws)
                    for bm, bn, st, ws in itertools.product([32, 64], [64, 128], [1, 2], [False, True])]
    else:
        fwd_grid = [dict(BLOCK_M=bm, BLOCK_N=bn, num_warps=nw, num_stages=st, SKIP_EMPTY=sk)
                    for bm, bn, nw, st, sk in itertools.product([32, 64, 128], [32, 64, 128], [2, 4, 8], [1, 2, 3], [False, True])]
        bwd_grid = [dict(BLOCK_M=bm, BLOCK_N=bn, num_warps=nw, num_stages=st, WARP_SPEC=ws)
                    for bm, bn, nw, st, ws in itertools.product([16, 32, 64, 128], [32, 64, 128], [2, 4, 8], [1, 2, 3], [False, True])]

    results, info = {}, {}
    o, lse = ba._fwd_impl(q, k, v, keymask, scale, ba._FWD_CONFIG)
    dq, dk, dv = ba._bwd_impl(g, q, k, v, o, lse, keymask, scale, ba._BWD_CONFIG)
    base_err = check([o, dq, dk, dv])
    tol = 2 * base_err + 2e-4
    for name, grid, default in (("board_attn_fwd", fwd_grid, dict(ba._FWD_CONFIG)), ("board_attn_bwd", bwd_grid, dict(ba._BWD_CONFIG))):
        if name == "board_attn_fwd":
            call = lambda cfg: ba._fwd_impl(q, k, v, keymask, scale, cfg)
            outs_of = lambda cfg: list(call(cfg)[:1]) + [dq, dk, dv]
        else:
            fwd_cfg = results.get("board_attn_fwd", ba._FWD_CONFIG)
            o, lse = ba._fwd_impl(q, k, v, keymask, scale, fwd_cfg)
            call = lambda cfg: ba._bwd_impl(g, q, k, v, o, lse, keymask, scale, cfg)
            outs_of = lambda cfg: [o] + list(call(cfg))
        base_us = _bench_us(lambda: call(default))
        best, best_us, searched = default, base_us, []
        for cand in grid:
            try:
                if check(outs_of(cand)) > tol:
                    continue
                us = _bench_us(lambda: call(cand), warmup=5, rep=40)
            except Exception:
                continue
            searched.append(dict(config=cand, us=us))
            if us < best_us:
                best, best_us = cand, us
        if best is not default:
            base_us, best_us = _retime_alternating(None, None, default, best, launch=call)
        gain = base_us / best_us - 1.0
        info[name] = dict(default_us=base_us, best_us=best_us, gain=gain, best=best, searched=searched)
        log(f"  {name}: default {base_us:.1f} us, best {best_us:.1f} us ({100 * gain:+.1f}%) {best}")
        if gain >= min_gain:
            results[name] = best
    return results, info


# ---------------------------------------------------------------------------------------------------------
# Fused RoPE

def tune_rope(batch, pos_len, num_heads, head_dim, v_head_dim, qk_norm, norm_batch, size="standard", min_gain=0.02, log=print):
    """Tune the fused RoPE forward and backward launch configs. Returns ({kernel config name: config}, info)."""
    from katago.train import fused_rope as fr

    dev = torch.device("cuda")
    seq = pos_len * pos_len
    channels = 2 * num_heads * head_dim + num_heads * v_head_dim
    gen = torch.Generator(device=dev).manual_seed(0)
    qkv = torch.randn(batch, seq, channels, device=dev, dtype=torch.float16, generator=gen)
    freqs = torch.randn(num_heads, head_dim // 2, 2, device=dev, generator=gen) * 0.3
    qw = 1.0 + 0.2 * torch.randn(head_dim, device=dev, generator=gen)
    kw = 1.0 + 0.2 * torch.randn(head_dim, device=dev, generator=gen)
    grads = [torch.randn(batch, num_heads, seq, d, device=dev, dtype=torch.float16, generator=gen) for d in (head_dim, head_dim, v_head_dim)]
    norm_grads = [torch.randn(norm_batch, num_heads, seq, device=dev, generator=gen) * 0.01 for _ in range(2)] if norm_batch > 0 else [None, None]

    def fwd_call():
        if qk_norm:
            return fr._qkn_fwd_impl(qkv, freqs, qw, kw, 1e-6, pos_len, num_heads, head_dim, v_head_dim, norm_batch)
        return fr._fwd_impl(qkv, freqs, pos_len, num_heads, head_dim, v_head_dim, norm_batch)

    def bwd_call():
        if qk_norm:
            return fr._qkn_bwd_impl(*grads, *norm_grads, qkv, freqs, qw, kw, 1e-6, pos_len, num_heads, head_dim, v_head_dim)
        return fr._bwd_impl(*grads, *norm_grads, qkv, freqs, pos_len, num_heads, head_dim, v_head_dim)

    results = {}
    info = {}
    bwd_name, bwd_attr = ("rope_qkn_bwd", "_QKN_BWD_CONFIG") if qk_norm else ("rope_bwd", "_BWD_CONFIG")
    specs = [("rope_fwd", "_FWD_CONFIG", fwd_call), (bwd_name, bwd_attr, bwd_call)]
    if size == "quick":
        fwd_grid = [dict(BLOCK_S=s, num_warps=w, num_stages=st) for s, w, st in itertools.product([16, 32, 64], [2, 4], [1, 2])]
        bwd_grid = [dict(BLOCK_S=s, BLOCK_B=b, num_warps=w, num_stages=st) for s, b, w, st in itertools.product([16, 32], [1, 2, 4], [4], [1, 2])]
    else:
        fwd_grid = [dict(BLOCK_S=s, num_warps=w, num_stages=st) for s, w, st in itertools.product([16, 32, 64, 128], [1, 2, 4, 8], [1, 2, 3])]
        bwd_grid = [dict(BLOCK_S=s, BLOCK_B=b, num_warps=w, num_stages=st) for s, b, w, st in itertools.product([16, 32, 64], [1, 2, 4, 8], [2, 4, 8], [1, 2, 3])]
    for (name, attr, call), grid in zip(specs, (fwd_grid, bwd_grid)):
        default = dict(getattr(fr, attr))
        ref = [t.clone() for t in call()]
        base_us = _bench_us(call)
        best, best_us = default, base_us
        searched = []
        try:
            for cand in grid:
                setattr(fr, attr, cand)
                try:
                    out = call()
                except Exception:
                    continue
                if not all(torch.isfinite(t).all().item() for t in out):
                    continue
                if max(_rel(a.float(), b.float()) for a, b in zip(out, ref)) > 1e-4:
                    continue
                us = _bench_us(call)
                searched.append(dict(config=dict(cand), us=us))
                if us < best_us:
                    best, best_us = cand, us
        finally:
            setattr(fr, attr, default)
        if best is not default:
            base_us, best_us = _retime_alternating(call, lambda c: setattr(fr, attr, c), default, best)
        gain = base_us / best_us - 1.0
        info[name] = dict(default_us=base_us, best_us=best_us, gain=gain, best=best, searched=searched)
        log(f"  {name}: default {base_us:.1f} us, best {best_us:.1f} us ({100 * gain:+.1f}%) {best}")
        if gain >= min_gain:
            results[name] = best
    return results, info


# ---------------------------------------------------------------------------------------------------------
# Fused SwiGLU dual GEMM

def tune_swiglu(num_tokens, in_channels, ffn_channels, size="standard", min_gain=0.02, log=print):
    """Tune the fused SwiGLU forward and backward launch configs for one (K, N) shape with num_tokens rows.
    Returns ({kernel config name: config}, info). Only configs whose BLOCK_K and BLOCK_N divide the shape
    are considered, so the shape stays supported."""
    from katago.train import fused_swiglu as fs

    dev = torch.device("cuda")
    M, K, N = num_tokens, in_channels, ffn_channels
    gen = torch.Generator(device=dev).manual_seed(0)
    x = torch.randn(M, K, device=dev, dtype=torch.float16, generator=gen)
    w13 = (torch.randn(2 * N, K, device=dev, generator=gen) / K ** 0.5).to(torch.float16)
    dh = torch.randn(M, N, device=dev, dtype=torch.float16, generator=gen)

    def launch_fwd(cfg):
        h = torch.empty((M, N), dtype=x.dtype, device=dev)
        grid = (triton.cdiv(M, cfg["BLOCK_M"]) * triton.cdiv(N, cfg["BLOCK_N"]),)
        fs._dual_gemm_swiglu_fwd_kernel[grid](x, w13[:N], w13[N:], h, M, N, K, x.stride(0), x.stride(1),
                                              w13.stride(0), w13.stride(1), h.stride(0), h.stride(1), **cfg)
        return h

    def launch_bwd(cfg):
        d13 = torch.empty((M, 2 * N), dtype=x.dtype, device=dev)
        grid = (triton.cdiv(M, cfg["BLOCK_M"]) * triton.cdiv(N, cfg["BLOCK_N"]),)
        fs._dual_gemm_swiglu_bwd_kernel[grid](x, w13[:N], w13[N:], dh, d13, M, N, K, x.stride(0), x.stride(1),
                                              w13.stride(0), w13.stride(1), dh.stride(0), dh.stride(1),
                                              d13.stride(0), d13.stride(1), **cfg)
        return d13

    if size == "quick":
        grid = list(itertools.product([64, 128], [64, 128], [32, 64], [4, 8], [2, 3, 4]))
    else:
        grid = list(itertools.product([64, 128, 256], [32, 64, 128], [32, 64, 128], [4, 8], [2, 3, 4, 5]))
    results = {}
    info = {}
    for name, launch, default in (("swiglu_fwd", launch_fwd, dict(fs._FWD_CONFIG)), ("swiglu_bwd", launch_bwd, dict(fs._BWD_CONFIG))):
        ref = launch(default).float()
        base_us = _bench_us(lambda: launch(default))
        best, best_us = default, base_us
        searched = []
        for bm, bn, bk, nw, st in grid:
            if K % bk or N % bn:
                continue
            cand = dict(BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, GROUP_M=8, num_warps=nw, num_stages=st)
            try:
                out = launch(cand)
            except Exception:
                continue
            if not torch.isfinite(out).all().item() or _rel(out.float(), ref) > 2e-3:
                continue
            us = _bench_us(lambda: launch(cand), warmup=5, rep=40)
            searched.append(dict(config=dict(cand), us=us))
            if us < best_us:
                best, best_us = cand, us
        if best is not default:
            base_us, best_us = _retime_alternating(None, None, default, best, launch=launch)
        gain = base_us / best_us - 1.0
        info[name] = dict(default_us=base_us, best_us=best_us, gain=gain, best=best, searched=searched)
        log(f"  {name} (K={K}, N={N}): default {base_us:.1f} us, best {best_us:.1f} us ({100 * gain:+.1f}%) {best}")
        if gain >= min_gain:
            results[name] = best
    return results, info


if __name__ == "__main__":
    import sys
    if len(sys.argv) == 8 and sys.argv[1] == "flex_time":
        _flex_time_main(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), sys.argv[7])
    else:
        raise SystemExit("usage: python -m katago.train.perf_tuning flex_time <mask.pt> <device index> <heads> <head dim> "
                         "<block size> <options json>")

"""Fused SwiGLU feed-forward input projection: h = silu(x @ W1^T) * (x @ W2^T) in one Triton kernel.

Motivation: in the nested-bottleneck transformer blocks the mid channel count is small (384 in
tf3-b11c768, for example), so the FFN GEMMs are memory-bandwidth-bound rather than compute-bound.
Computing the two projections as ordinary GEMMs writes both ffn-width intermediates to HBM, then
a separate pointwise kernel reads them back and writes the gated result. This kernel computes
both GEMM tiles in registers and writes only the gated result, and the backward recomputes the
two intermediates tile-wise from the saved input instead of reading saved copies. Net effect
is far less memory traffic (and no saved intermediates) at the price of recomputing both
projections in backward, which is cheap on a bandwidth-bound workload.

Numerics: accumulation is fp32 in the GEMM and the gating is applied in fp32 before the
single rounding to the output dtype, so results are at least as accurate as the unfused
path (which rounds the two intermediates to fp16 or bf16 first).

Exposed as torch custom ops (katago::fused_swiglu_fwd / katago::fused_swiglu_bwd_intermediates)
with an autograd rule, so they are opaque to torch.compile and work under DDP like any other op.

A second, persistent implementation (KATAGO_FUSED_SWIGLU_PERSISTENT, off by default, chosen per setup by
tune_training_perf.py) runs a fixed number of programs that each loop over many output tiles, loading tiles with
TMA. It needs compute capability 9.0 or higher. It stores W1 and W2 with their rows interleaved
([w1_0, w2_0, w1_1, w2_1, ...]), so that each program computes both projections of a tile as one wide matrix
product and splits the result. The backward's (M, 2N) intermediate gradient then has its columns interleaved the
same way, and the input and weight gradient GEMMs use the interleaved weights, so autograd maps the weight
gradient back to W1 and W2 unchanged. On H200 at the tf3-b11c768 shape it is about 1.3x faster forward and 1.2x
backward than the default kernel.
The custom ops have no autocast rule: the inputs must already be fp16 or bf16, and TransformerFFNBlock
casts them first. K (input channels) and N (ffn channels) must be multiples of the kernel tile
sizes, REQUIRED_K_MULTIPLE and REQUIRED_N_MULTIPLE below. TransformerFFNBlock falls back to
ordinary matmuls otherwise.
"""

import logging

import torch
import triton
import triton.language as tl

from . import perf_config


@triton.jit
def _dual_gemm_swiglu_fwd_kernel(
    A, W1, W2, H,
    M, N, K,
    stride_am, stride_ak,
    stride_wn, stride_wk,
    stride_hm, stride_hn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    # Grouped (swizzled) program ordering for L2 reuse of A across N tiles.
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    mask_m = offs_m < M

    a_ptrs = A + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    # W is (N, K) as in torch.nn.Linear, loaded here as a (BLOCK_K, BLOCK_N) tile of W^T.
    w1_ptrs = W1 + offs_k[:, None] * stride_wk + offs_n[None, :] * stride_wn
    w2_ptrs = W2 + offs_k[:, None] * stride_wk + offs_n[None, :] * stride_wn

    acc1 = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BLOCK_K)):
        a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
        w1 = tl.load(w1_ptrs)
        w2 = tl.load(w2_ptrs)
        acc1 = tl.dot(a, w1, acc1)
        acc2 = tl.dot(a, w2, acc2)
        a_ptrs += BLOCK_K * stride_ak
        w1_ptrs += BLOCK_K * stride_wk
        w2_ptrs += BLOCK_K * stride_wk

    h = acc1 * tl.sigmoid(acc1) * acc2
    h_ptrs = H + offs_m[:, None] * stride_hm + offs_n[None, :] * stride_hn
    tl.store(h_ptrs, h.to(H.dtype.element_ty), mask=mask_m[:, None])


@triton.jit
def _dual_gemm_swiglu_bwd_kernel(
    A, W1, W2, DH, D13,
    M, N, K,
    stride_am, stride_ak,
    stride_wn, stride_wk,
    stride_dhm, stride_dhn,
    stride_dm, stride_dn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    # Recompute the two projection tiles, then write the gradients w.r.t. both
    # intermediates into the concatenated (M, 2N) buffer D13 = [d_x1 | d_gate].
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    mask_m = offs_m < M

    a_ptrs = A + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    w1_ptrs = W1 + offs_k[:, None] * stride_wk + offs_n[None, :] * stride_wn
    w2_ptrs = W2 + offs_k[:, None] * stride_wk + offs_n[None, :] * stride_wn

    acc1 = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BLOCK_K)):
        a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
        w1 = tl.load(w1_ptrs)
        w2 = tl.load(w2_ptrs)
        acc1 = tl.dot(a, w1, acc1)
        acc2 = tl.dot(a, w2, acc2)
        a_ptrs += BLOCK_K * stride_ak
        w1_ptrs += BLOCK_K * stride_wk
        w2_ptrs += BLOCK_K * stride_wk

    dh_ptrs = DH + offs_m[:, None] * stride_dhm + offs_n[None, :] * stride_dhn
    dh = tl.load(dh_ptrs, mask=mask_m[:, None], other=0.0).to(tl.float32)
    s = tl.sigmoid(acc1)
    silu = acc1 * s
    dsilu = s * (1.0 + acc1 * (1.0 - s))
    d_x1 = dh * acc2 * dsilu
    d_gate = dh * silu
    d1_ptrs = D13 + offs_m[:, None] * stride_dm + offs_n[None, :] * stride_dn
    d2_ptrs = d1_ptrs + N * stride_dn
    tl.store(d1_ptrs, d_x1.to(D13.dtype.element_ty), mask=mask_m[:, None])
    tl.store(d2_ptrs, d_gate.to(D13.dtype.element_ty), mask=mask_m[:, None])


# Tile configuration, chosen by sweeping BLOCK_M/N/K, warps and stages on an RTX PRO 6000
# Blackwell (sm_120) for M ~ 80k tokens, K = 384, N = 1152. Two accumulators per program
# means BLOCK_N=64 with 4 warps has the register footprint of a normal 128x128 GEMM tile,
# and 128x128 tiles spill and run ~2x slower. Other GPUs may prefer different tiles.
_FWD_CONFIG = perf_config.kernel_config(
    "swiglu_fwd", dict(BLOCK_M=128, BLOCK_N=64, BLOCK_K=32, GROUP_M=8, num_warps=4, num_stages=3))
_BWD_CONFIG = perf_config.kernel_config(
    "swiglu_bwd", dict(BLOCK_M=128, BLOCK_N=64, BLOCK_K=32, GROUP_M=8, num_warps=4, num_stages=4))
# Neither kernel masks the K loop or the N tile, so K and N must be multiples of both configs' BLOCK_K
# and BLOCK_N. The block sizes are powers of two, so the larger of the two is the common multiple.
REQUIRED_K_MULTIPLE = max(_FWD_CONFIG["BLOCK_K"], _BWD_CONFIG["BLOCK_K"])
REQUIRED_N_MULTIPLE = max(_FWD_CONFIG["BLOCK_N"], _BWD_CONFIG["BLOCK_N"])


def is_supported_shape(in_channels: int, ffn_channels: int) -> bool:
    return in_channels % REQUIRED_K_MULTIPLE == 0 and ffn_channels % REQUIRED_N_MULTIPLE == 0


# ---- Persistent implementation ------------------------------------------------------------------


@triton.jit
def _tile_pid(tile_id, num_pid_m, num_pid_n, GROUP_M: tl.constexpr):
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = tile_id // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((tile_id % num_pid_in_group) % group_size_m)
    pid_n = (tile_id % num_pid_in_group) // group_size_m
    return pid_m, pid_n


@triton.jit
def _persistent_swiglu_fwd_kernel(
    a_desc, w_desc, h_desc, M, N, K,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, GROUP_M: tl.constexpr,
    NUM_PROGS: tl.constexpr, FLATTEN: tl.constexpr, WARP_SPEC: tl.constexpr, OUT_BF16: tl.constexpr,
):
    # a: (M, K). w: (2N, K) with W1 and W2 rows interleaved, so rows [2 * n0, 2 * (n0 + BLOCK_N)) hold the
    # matching BLOCK_N rows of each. h: (M, N). Out-of-range rows of the last M tile are zero-filled on load
    # and dropped on store by TMA.
    start_pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_tiles = num_pid_m * num_pid_n
    k_tiles = tl.cdiv(K, BLOCK_K)
    for tile_id in tl.range(start_pid, num_tiles, NUM_PROGS, flatten=FLATTEN, warp_specialize=WARP_SPEC):
        pid_m, pid_n = _tile_pid(tile_id, num_pid_m, num_pid_n, GROUP_M)
        off_m = pid_m * BLOCK_M
        acc = tl.zeros((BLOCK_M, 2 * BLOCK_N), dtype=tl.float32)
        for ki in range(k_tiles):
            a = a_desc.load([off_m, ki * BLOCK_K])
            w = w_desc.load([pid_n * 2 * BLOCK_N, ki * BLOCK_K])
            acc = tl.dot(a, w.T, acc)
        x1, gate = tl.split(tl.reshape(acc, (BLOCK_M, BLOCK_N, 2)))
        h = x1 * tl.sigmoid(x1) * gate
        if OUT_BF16:
            h_desc.store([off_m, pid_n * BLOCK_N], h.to(tl.bfloat16))
        else:
            h_desc.store([off_m, pid_n * BLOCK_N], h.to(tl.float16))


@triton.jit
def _persistent_swiglu_bwd_kernel(
    a_desc, w_desc, dh_desc, d_desc, M, N, K,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, GROUP_M: tl.constexpr,
    NUM_PROGS: tl.constexpr, FLATTEN: tl.constexpr, WARP_SPEC: tl.constexpr, OUT_BF16: tl.constexpr,
):
    # As the forward, then writes d: (M, 2N) with columns interleaved like the rows of w,
    # [d_x1_0, d_gate_0, d_x1_1, d_gate_1, ...].
    start_pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_tiles = num_pid_m * num_pid_n
    k_tiles = tl.cdiv(K, BLOCK_K)
    for tile_id in tl.range(start_pid, num_tiles, NUM_PROGS, flatten=FLATTEN, warp_specialize=WARP_SPEC):
        pid_m, pid_n = _tile_pid(tile_id, num_pid_m, num_pid_n, GROUP_M)
        off_m = pid_m * BLOCK_M
        acc = tl.zeros((BLOCK_M, 2 * BLOCK_N), dtype=tl.float32)
        for ki in range(k_tiles):
            a = a_desc.load([off_m, ki * BLOCK_K])
            w = w_desc.load([pid_n * 2 * BLOCK_N, ki * BLOCK_K])
            acc = tl.dot(a, w.T, acc)
        x1, gate = tl.split(tl.reshape(acc, (BLOCK_M, BLOCK_N, 2)))
        dh = dh_desc.load([off_m, pid_n * BLOCK_N]).to(tl.float32)
        s = tl.sigmoid(x1)
        dsilu = s * (1.0 + x1 * (1.0 - s))
        d = tl.reshape(tl.join(dh * gate * dsilu, dh * x1 * s), (BLOCK_M, 2 * BLOCK_N))
        if OUT_BF16:
            d_desc.store([off_m, pid_n * 2 * BLOCK_N], d.to(tl.bfloat16))
        else:
            d_desc.store([off_m, pid_n * 2 * BLOCK_N], d.to(tl.float16))


# Measured on H200 at M = 224 * 361, K = 384, N = 1152 (tf3-b11c768). PROGRAMS_PER_SM sets the number of
# persistent programs as a multiple of the GPU's SM count.
_PERSISTENT_FWD_CONFIG = perf_config.kernel_config("swiglu_persistent_fwd", dict(
    BLOCK_M=128, BLOCK_N=128, BLOCK_K=64, GROUP_M=8, PROGRAMS_PER_SM=1, FLATTEN=True, WARP_SPEC=False,
    num_warps=8, num_stages=3))
_PERSISTENT_BWD_CONFIG = perf_config.kernel_config("swiglu_persistent_bwd", dict(
    BLOCK_M=128, BLOCK_N=128, BLOCK_K=64, GROUP_M=8, PROGRAMS_PER_SM=1, FLATTEN=False, WARP_SPEC=False,
    num_warps=8, num_stages=3))
# Whether trainloop_helpers.configure_model_for_compile turns on the persistent kernels in each FFN block where
# persistent_usable holds (see TransformerFFNBlock.fused_swiglu_persistent).
PERSISTENT = perf_config.get_setting("KATAGO_FUSED_SWIGLU_PERSISTENT") == "1"
if perf_config.get_setting("KATAGO_FUSED_SWIGLU_PERSISTENT") not in (None, "0", "1"):
    raise ValueError(f"KATAGO_FUSED_SWIGLU_PERSISTENT must be 0 or 1, got {perf_config.get_setting('KATAGO_FUSED_SWIGLU_PERSISTENT')!r}")

_persistent_available = {}


def persistent_available(device) -> bool:
    """Whether the persistent kernels can run on this device: TMA (compute capability 9.0 or higher) and a Triton
    with host-side tensor descriptors."""
    index = torch.device(device).index if torch.device(device).index is not None else torch.cuda.current_device()
    if index not in _persistent_available:
        ok = torch.cuda.get_device_capability(index)[0] >= 9
        if ok:
            try:
                from triton.tools.tensor_descriptor import TensorDescriptor  # noqa: F401
            except ImportError:
                ok = False
        _persistent_available[index] = ok
    return _persistent_available[index]


_persistent_usable = {}


def persistent_usable(device, in_channels: int, ffn_channels: int) -> bool:
    """Whether the persistent kernels run with the configured launch configs for this (K, N) on this device: the
    GPU supports them, the shape divides the tiles, and a small trial launch succeeds (a config can need more
    shared memory than some GPUs have). Cached. Must be called outside torch.compile tracing."""
    device = torch.device(device)
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    key = (device.index, in_channels, ffn_channels, repr(_PERSISTENT_FWD_CONFIG), repr(_PERSISTENT_BWD_CONFIG))
    if key not in _persistent_usable:
        ok = persistent_available(device) and persistent_supported_shape(in_channels, ffn_channels)
        if ok:
            try:
                with torch.no_grad():
                    gen = torch.Generator(device=device).manual_seed(0)
                    m = 300  # not a multiple of the tile height, so the partial last tile is checked too
                    x = torch.randn(m, in_channels, device=device, generator=gen).to(torch.float16)
                    w1, w2 = [(torch.randn(ffn_channels, in_channels, device=device, generator=gen) / in_channels ** 0.5)
                              .to(torch.float16) for _ in range(2)]
                    dh = torch.randn(m, ffn_channels, device=device, generator=gen).to(torch.float16)
                    h = _persistent_fwd_impl(x, interleave_rows(w1, w2))
                    d13 = _persistent_bwd_impl(x, interleave_rows(w1, w2), dh)
                    x1 = x.float() @ w1.float().t()
                    gate = x.float() @ w2.float().t()
                    sig = torch.sigmoid(x1)
                    ref_h = x1 * sig * gate
                    ref_d = torch.stack([dh.float() * gate * sig * (1 + x1 * (1 - sig)), dh.float() * x1 * sig], dim=2)
                    for out, ref in ((h, ref_h), (d13.view(m, ffn_channels, 2), ref_d)):
                        err = ((out.float() - ref).norm() / ref.norm()).item()
                        if not err < 1e-2:
                            raise RuntimeError(f"trial result differs from the fp32 reference (relative error {err})")
            except Exception as e:
                logging.warning(f"Persistent SwiGLU kernels failed a trial launch for K={in_channels}, N={ffn_channels} "
                                f"on {device}: {type(e).__name__}: {str(e)[:200]}")
                ok = False
        _persistent_usable[key] = ok
    return _persistent_usable[key]


def persistent_supported_shape(in_channels: int, ffn_channels: int, fwd_config=None, bwd_config=None) -> bool:
    fwd_config = fwd_config or _PERSISTENT_FWD_CONFIG
    bwd_config = bwd_config or _PERSISTENT_BWD_CONFIG
    return all(in_channels % c["BLOCK_K"] == 0 and ffn_channels % c["BLOCK_N"] == 0 for c in (fwd_config, bwd_config))


def interleave_rows(w1: torch.Tensor, w2: torch.Tensor) -> torch.Tensor:
    """(2N, K) weight with the rows of w1 and w2 (each (N, K)) alternating."""
    return torch.stack([w1, w2], dim=1).reshape(2 * w1.shape[0], w1.shape[1])


def _tma_ready(t: torch.Tensor) -> torch.Tensor:
    # TMA needs a 16-byte aligned base address and row stride, and unit stride along rows.
    if not t.is_contiguous() or t.data_ptr() % 16 != 0:
        t = t.contiguous()
    return t


def _persistent_launch(kernel, cfg, m, n, device, descriptors, out_bf16, k):
    num_progs = cfg["PROGRAMS_PER_SM"] * torch.cuda.get_device_properties(device).multi_processor_count
    num_tiles = triton.cdiv(m, cfg["BLOCK_M"]) * triton.cdiv(n, cfg["BLOCK_N"])
    num_progs = max(1, min(num_progs, num_tiles))
    kernel[(num_progs,)](
        *descriptors, m, n, k,
        BLOCK_M=cfg["BLOCK_M"], BLOCK_N=cfg["BLOCK_N"], BLOCK_K=cfg["BLOCK_K"], GROUP_M=cfg["GROUP_M"],
        NUM_PROGS=num_progs, FLATTEN=cfg["FLATTEN"], WARP_SPEC=cfg["WARP_SPEC"], OUT_BF16=out_bf16,
        num_warps=cfg["num_warps"], num_stages=cfg["num_stages"],
    )


def _persistent_fwd_impl(x: torch.Tensor, w13i: torch.Tensor, cfg=None) -> torch.Tensor:
    from triton.tools.tensor_descriptor import TensorDescriptor
    cfg = cfg or _PERSISTENT_FWD_CONFIG
    assert x.dim() == 2 and w13i.dim() == 2 and x.dtype == w13i.dtype and x.dtype in (torch.float16, torch.bfloat16)
    m, k = x.shape
    n = w13i.shape[0] // 2
    assert w13i.shape[1] == k and k % cfg["BLOCK_K"] == 0 and n % cfg["BLOCK_N"] == 0
    x, w13i = _tma_ready(x), _tma_ready(w13i)
    h = torch.empty((m, n), dtype=x.dtype, device=x.device)
    descriptors = (
        TensorDescriptor.from_tensor(x, [cfg["BLOCK_M"], cfg["BLOCK_K"]]),
        TensorDescriptor.from_tensor(w13i, [2 * cfg["BLOCK_N"], cfg["BLOCK_K"]]),
        TensorDescriptor.from_tensor(h, [cfg["BLOCK_M"], cfg["BLOCK_N"]]),
    )
    _persistent_launch(_persistent_swiglu_fwd_kernel, cfg, m, n, x.device, descriptors, x.dtype == torch.bfloat16, k)
    return h


def _persistent_bwd_impl(x: torch.Tensor, w13i: torch.Tensor, dh: torch.Tensor, cfg=None) -> torch.Tensor:
    from triton.tools.tensor_descriptor import TensorDescriptor
    cfg = cfg or _PERSISTENT_BWD_CONFIG
    m, k = x.shape
    n = w13i.shape[0] // 2
    assert dh.shape == (m, n) and dh.dtype == x.dtype and k % cfg["BLOCK_K"] == 0 and n % cfg["BLOCK_N"] == 0
    x, w13i, dh = _tma_ready(x), _tma_ready(w13i), _tma_ready(dh)
    d13 = torch.empty((m, 2 * n), dtype=x.dtype, device=x.device)
    descriptors = (
        TensorDescriptor.from_tensor(x, [cfg["BLOCK_M"], cfg["BLOCK_K"]]),
        TensorDescriptor.from_tensor(w13i, [2 * cfg["BLOCK_N"], cfg["BLOCK_K"]]),
        TensorDescriptor.from_tensor(dh, [cfg["BLOCK_M"], cfg["BLOCK_N"]]),
        TensorDescriptor.from_tensor(d13, [cfg["BLOCK_M"], 2 * cfg["BLOCK_N"]]),
    )
    _persistent_launch(_persistent_swiglu_bwd_kernel, cfg, m, n, x.device, descriptors, x.dtype == torch.bfloat16, k)
    return d13


def _check_inputs(x: torch.Tensor, w13: torch.Tensor):
    assert x.dim() == 2 and w13.dim() == 2
    assert x.dtype == w13.dtype and x.dtype in (torch.float16, torch.bfloat16)
    assert x.is_cuda and w13.is_cuda
    assert x.shape[1] == w13.shape[1]
    assert w13.shape[0] % 2 == 0
    n = w13.shape[0] // 2
    k = x.shape[1]
    assert k % REQUIRED_K_MULTIPLE == 0, f"K={k} must be a multiple of {REQUIRED_K_MULTIPLE}"
    assert n % REQUIRED_N_MULTIPLE == 0, f"ffn dim {n} must be a multiple of {REQUIRED_N_MULTIPLE}"
    assert x.stride(1) == 1 and w13.stride(1) == 1
    # The kernels compute element offsets in int32 for whole tiles, so the row count is rounded up
    # to the tile height. The largest indexed tensors are x (through its strides) and the
    # contiguous (M, 2N) backward buffer.
    block_m = max(_FWD_CONFIG["BLOCK_M"], _BWD_CONFIG["BLOCK_M"])
    padded_m = -(-x.shape[0] // block_m) * block_m
    assert (padded_m - 1) * x.stride(0) + k < 2**31 and padded_m * 2 * n < 2**31, \
        f"M={x.shape[0]}, K={k}, N={n} too large for int32 kernel indexing"


def _fwd_impl(x: torch.Tensor, w13: torch.Tensor) -> torch.Tensor:
    _check_inputs(x, w13)
    m, k = x.shape
    n = w13.shape[0] // 2
    w1 = w13[:n]
    w2 = w13[n:]
    h = torch.empty((m, n), dtype=x.dtype, device=x.device)
    cfg = _FWD_CONFIG
    grid = (triton.cdiv(m, cfg["BLOCK_M"]) * triton.cdiv(n, cfg["BLOCK_N"]),)
    _dual_gemm_swiglu_fwd_kernel[grid](
        x, w1, w2, h,
        m, n, k,
        x.stride(0), x.stride(1),
        w13.stride(0), w13.stride(1),
        h.stride(0), h.stride(1),
        **cfg,
    )
    return h


def _bwd_intermediates_impl(x: torch.Tensor, w13: torch.Tensor, dh: torch.Tensor) -> torch.Tensor:
    """Return d13 = [d_x1 | d_gate] of shape (M, 2N), recomputing x1/gate tile-wise."""
    _check_inputs(x, w13)
    m, k = x.shape
    n = w13.shape[0] // 2
    assert dh.shape == (m, n) and dh.dtype == x.dtype
    dh = dh.contiguous()
    w1 = w13[:n]
    w2 = w13[n:]
    d13 = torch.empty((m, 2 * n), dtype=x.dtype, device=x.device)
    cfg = _BWD_CONFIG
    grid = (triton.cdiv(m, cfg["BLOCK_M"]) * triton.cdiv(n, cfg["BLOCK_N"]),)
    _dual_gemm_swiglu_bwd_kernel[grid](
        x, w1, w2, dh, d13,
        m, n, k,
        x.stride(0), x.stride(1),
        w13.stride(0), w13.stride(1),
        dh.stride(0), dh.stride(1),
        d13.stride(0), d13.stride(1),
        **cfg,
    )
    return d13


# With persistent=True, w13 has its W1 and W2 rows interleaved (interleave_rows) and the persistent kernels run.
# Otherwise w13 = [W1; W2] and the kernels above run.
@torch.library.custom_op("katago::fused_swiglu_fwd", mutates_args=())
def fused_swiglu_fwd(x: torch.Tensor, w13: torch.Tensor, persistent: bool) -> torch.Tensor:
    if persistent:
        return _persistent_fwd_impl(x, w13)
    return _fwd_impl(x, w13)


@fused_swiglu_fwd.register_fake
def _(x, w13, persistent):
    return x.new_empty((x.shape[0], w13.shape[0] // 2))


@torch.library.custom_op("katago::fused_swiglu_bwd_intermediates", mutates_args=())
def fused_swiglu_bwd_intermediates(x: torch.Tensor, w13: torch.Tensor, dh: torch.Tensor, persistent: bool) -> torch.Tensor:
    if persistent:
        return _persistent_bwd_impl(x, w13, dh)
    return _bwd_intermediates_impl(x, w13, dh)


@fused_swiglu_bwd_intermediates.register_fake
def _(x, w13, dh, persistent):
    return x.new_empty((x.shape[0], w13.shape[0]))


def _setup_context(ctx, inputs, output):
    x, w13, persistent = inputs
    ctx.save_for_backward(x, w13)
    ctx.persistent = persistent


def _backward(ctx, dh):
    x, w13 = ctx.saved_tensors
    d13 = fused_swiglu_bwd_intermediates(x, w13, dh, ctx.persistent)
    # Ordinary GEMMs (cuBLAS) for the input and weight gradients, exactly as the
    # unfused concatenated-weight path would do them. d13's columns are ordered like w13's rows.
    dx = d13 @ w13
    dw13 = d13.t() @ x
    return dx, dw13, None


fused_swiglu_fwd.register_autograd(_backward, setup_context=_setup_context)


def fused_swiglu(x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, persistent: bool = False) -> torch.Tensor:
    """h = silu(x @ w1^T) * (x @ w2^T) for x of shape (..., K), w1/w2 of shape (N, K).

    Low precision only (fp16/bf16): callers must have applied the autocast dtype already. persistent selects the
    persistent kernels, which the caller must have checked with persistent_usable.
    """
    lead_shape = x.shape[:-1]
    x2 = x.reshape(-1, x.shape[-1])
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    w13 = interleave_rows(w1, w2) if persistent else torch.cat([w1, w2], dim=0)
    h = fused_swiglu_fwd(x2, w13, persistent)
    return h.reshape(*lead_shape, h.shape[-1])


def reference_swiglu(x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor) -> torch.Tensor:
    x1 = torch.nn.functional.linear(x, w1)
    gate = torch.nn.functional.linear(x, w2)
    return torch.nn.functional.silu(x1) * gate

"""Attention specialized for KataGo boards, as Triton kernels (custom ops with autograd).

The attention mask in KataGo transformers depends only on the key: each query attends to the on-board positions
of its own board. These kernels take that mask directly as a per-sample (B, S) table of on-board keys, instead of
flex attention's block-sparse BlockMask, and specialize to it:

Forward: one program per (query block, batch * head) loops over the key blocks, optionally skipping key blocks
with no on-board key, with an online softmax in the log2 domain. It writes the output and the row logsumexp
(log2 domain) for the backward.

Backward: delta = rowsum(dO * O) first. Then one program per (key block, batch * head) loops over every query
block, recomputes the attention probabilities from the saved logsumexp, accumulates dK and dV in registers, and
adds its contribution to dQ into an fp32 buffer with atomic adds. Unlike flex attention's backward, the scores are
not recomputed in a separate pass for dQ. The atomic adds make dQ's summation order, and so its last-bit
rounding, vary between runs.

Inputs q, k, v: (B, H, S, D), the same head dim for queries and values, D 16, 32 or 64. (128 would need smaller
launch configs than the defaults on GPUs with about 100 KB of shared memory per SM.)
Off-board query rows get the same kind of meaningless values as with flex attention, and are masked downstream.
Every row must have at least one on-board key, which every board does.

Use is selected with KATAGO_ATTENTION_KERNEL=board (see katago/train/perf_config.py); launch configs can be
replaced through the performance config entries "board_attn_fwd" and "board_attn_bwd".
"""

import torch
import triton
import triton.language as tl

from . import perf_config

LOG2E = 1.4426950408889634


@triton.jit
def _dot(a, b, IEEE: tl.constexpr):
    # fp32 inputs would otherwise be multiplied in TF32 on GPUs that have it.
    if IEEE:
        return tl.dot(a, b, input_precision="ieee")
    else:
        return tl.dot(a, b)


@triton.jit
def _fwd_step(q, K, V, base, offs_n, offs_d, kvalid, m_i, l_i, acc, scale_log2, S, D: tl.constexpr,
              IEEE: tl.constexpr):
    k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :], mask=(offs_n < S)[:, None], other=0.0)
    v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :], mask=(offs_n < S)[:, None], other=0.0)
    s = _dot(q, tl.trans(k), IEEE) * scale_log2
    s = tl.where(kvalid[None, :], s, float("-inf"))
    m_new = tl.maximum(m_i, tl.max(s, axis=1))
    # While a row has seen no valid key, m_new is -inf. Subtracting 0 instead keeps alpha and p at 0 rather than NaN.
    m_sub = tl.where(m_new == float("-inf"), 0.0, m_new)
    alpha = tl.exp2(m_i - m_sub)
    p = tl.exp2(s - m_sub[:, None])
    l_i = l_i * alpha + tl.sum(p, axis=1)
    acc = acc * alpha[:, None] + _dot(p.to(v.dtype), v, IEEE)
    return m_new, l_i, acc


@triton.jit
def _attn_fwd_kernel(Q, K, V, O, LSE, KM, scale_log2, S, H,
                     D: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, NUM_N: tl.constexpr,
                     SKIP_EMPTY: tl.constexpr):
    qb = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // H
    offs_m = qb * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D)
    base = bh.to(tl.int64) * S * D
    mask_m = offs_m < S
    q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=mask_m[:, None], other=0.0)
    m_i = tl.full((BLOCK_M,), float("-inf"), tl.float32)
    l_i = tl.zeros((BLOCK_M,), tl.float32)
    acc = tl.zeros((BLOCK_M, D), tl.float32)
    for nb in range(NUM_N):
        offs_n = nb * BLOCK_N + tl.arange(0, BLOCK_N)
        kvalid = tl.load(KM + b * S + offs_n, mask=offs_n < S, other=0) != 0
        if SKIP_EMPTY:
            if tl.sum(kvalid.to(tl.int32), axis=0) > 0:
                m_i, l_i, acc = _fwd_step(q, K, V, base, offs_n, offs_d, kvalid, m_i, l_i, acc, scale_log2, S, D, False)
        else:
            m_i, l_i, acc = _fwd_step(q, K, V, base, offs_n, offs_d, kvalid, m_i, l_i, acc, scale_log2, S, D, False)
    o = acc / l_i[:, None]
    tl.store(O + base + offs_m[:, None] * D + offs_d[None, :], o.to(O.dtype.element_ty), mask=mask_m[:, None])
    tl.store(LSE + bh.to(tl.int64) * S + offs_m, m_i + tl.log2(l_i), mask=mask_m)


@triton.jit
def _attn_bwd_delta_kernel(O, DO, DELTA, S, D: tl.constexpr, BLOCK_M: tl.constexpr):
    qb = tl.program_id(0)
    bh = tl.program_id(1)
    offs_m = qb * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D)
    base = bh.to(tl.int64) * S * D
    mask_m = offs_m < S
    o = tl.load(O + base + offs_m[:, None] * D + offs_d[None, :], mask=mask_m[:, None], other=0.0).to(tl.float32)
    do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :], mask=mask_m[:, None], other=0.0).to(tl.float32)
    tl.store(DELTA + bh.to(tl.int64) * S + offs_m, tl.sum(o * do, axis=1), mask=mask_m)


@triton.jit
def _attn_bwd_kernel(Q, K, V, DO, LSE, DELTA, KM, DQ32, DK, DV, scale, scale_log2, S, H,
                     D: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, NUM_M: tl.constexpr,
                     WARP_SPEC: tl.constexpr):
    nb = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // H
    offs_n = nb * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D)
    base = bh.to(tl.int64) * S * D
    mask_n = offs_n < S
    kvalid = tl.load(KM + b * S + offs_n, mask=mask_n, other=0) != 0
    dk = tl.zeros((BLOCK_N, D), tl.float32)
    dv = tl.zeros((BLOCK_N, D), tl.float32)
    if tl.sum(kvalid.to(tl.int32), axis=0) > 0:
        k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :], mask=mask_n[:, None], other=0.0)
        v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :], mask=mask_n[:, None], other=0.0)
        for mb in tl.range(0, NUM_M, warp_specialize=WARP_SPEC):
            offs_m = mb * BLOCK_M + tl.arange(0, BLOCK_M)
            mask_m = offs_m < S
            q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=mask_m[:, None], other=0.0)
            do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :], mask=mask_m[:, None], other=0.0)
            lse = tl.load(LSE + bh.to(tl.int64) * S + offs_m, mask=mask_m, other=0.0)
            delta = tl.load(DELTA + bh.to(tl.int64) * S + offs_m, mask=mask_m, other=0.0)
            p = tl.exp2(tl.dot(q, tl.trans(k)) * scale_log2 - lse[:, None])
            p = tl.where(kvalid[None, :] & mask_m[:, None], p, 0.0)
            dv += tl.dot(tl.trans(p.to(do.dtype)), do)
            ds = p * (tl.dot(do, tl.trans(v)) - delta[:, None])
            ds_lo = ds.to(q.dtype)
            dk += tl.dot(tl.trans(ds_lo), q)
            tl.atomic_add(DQ32 + base + offs_m[:, None] * D + offs_d[None, :], tl.dot(ds_lo, k) * scale,
                          mask=mask_m[:, None], sem="relaxed")
    tl.store(DK + base + offs_n[:, None] * D + offs_d[None, :], (dk * scale).to(DK.dtype.element_ty), mask=mask_n[:, None])
    tl.store(DV + base + offs_n[:, None] * D + offs_d[None, :], dv.to(DV.dtype.element_ty), mask=mask_n[:, None])


# Measured on H200 for B=224, S=361, D=32 with 8 and 12 heads.
_FWD_CONFIG = perf_config.kernel_config(
    "board_attn_fwd", dict(BLOCK_M=64, BLOCK_N=128, num_warps=4, num_stages=3, SKIP_EMPTY=False))
_BWD_CONFIG = perf_config.kernel_config(
    "board_attn_bwd", dict(BLOCK_M=64, BLOCK_N=128, num_warps=4, num_stages=1, WARP_SPEC=False))


def is_supported(q_head_dim, v_head_dim):
    return q_head_dim == v_head_dim and q_head_dim in (16, 32, 64)


def _check(q, k, v, keymask):
    assert q.dim() == 4 and q.shape == k.shape == v.shape, (q.shape, k.shape, v.shape)
    assert is_supported(q.shape[3], v.shape[3])
    assert q.dtype == k.dtype == v.dtype and q.dtype in (torch.float16, torch.bfloat16)
    assert keymask.shape == (q.shape[0], q.shape[2]) and keymask.dtype == torch.int8


def _fwd_impl(q, k, v, keymask, scale, cfg):
    _check(q, k, v, keymask)
    B, H, S, D = q.shape
    q, k, v, keymask = q.contiguous(), k.contiguous(), v.contiguous(), keymask.contiguous()
    o = torch.empty_like(q)
    lse = torch.empty((B, H, S), device=q.device, dtype=torch.float32)
    grid = (triton.cdiv(S, cfg["BLOCK_M"]), B * H)
    _attn_fwd_kernel[grid](q, k, v, o, lse, keymask, scale * LOG2E, S, H, D=D, BLOCK_M=cfg["BLOCK_M"],
                           BLOCK_N=cfg["BLOCK_N"], NUM_N=triton.cdiv(S, cfg["BLOCK_N"]), SKIP_EMPTY=cfg["SKIP_EMPTY"],
                           num_warps=cfg["num_warps"], num_stages=cfg["num_stages"])
    return o, lse


def _bwd_impl(do, q, k, v, o, lse, keymask, scale, cfg):
    _check(q, k, v, keymask)
    B, H, S, D = q.shape
    q, k, v, o, do, keymask = q.contiguous(), k.contiguous(), v.contiguous(), o.contiguous(), do.contiguous(), keymask.contiguous()
    delta = torch.empty((B, H, S), device=q.device, dtype=torch.float32)
    _attn_bwd_delta_kernel[(triton.cdiv(S, 64), B * H)](o, do, delta, S, D=D, BLOCK_M=64)
    dq32 = torch.zeros((B, H, S, D), device=q.device, dtype=torch.float32)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    grid = (triton.cdiv(S, cfg["BLOCK_N"]), B * H)
    _attn_bwd_kernel[grid](q, k, v, do, lse, delta, keymask, dq32, dk, dv, scale, scale * LOG2E, S, H, D=D,
                           BLOCK_M=cfg["BLOCK_M"], BLOCK_N=cfg["BLOCK_N"], NUM_M=triton.cdiv(S, cfg["BLOCK_M"]),
                           WARP_SPEC=cfg["WARP_SPEC"], num_warps=cfg["num_warps"], num_stages=cfg["num_stages"])
    return dq32.to(q.dtype), dk, dv


@torch.library.custom_op("katago::board_attention_forward", mutates_args=())
def board_attention_forward(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, keymask: torch.Tensor,
                            scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    return _fwd_impl(q, k, v, keymask, scale, _FWD_CONFIG)


@board_attention_forward.register_fake
def _(q, k, v, keymask, scale):
    B, H, S, D = q.shape
    return torch.empty_like(q, memory_format=torch.contiguous_format), q.new_empty((B, H, S), dtype=torch.float32)


@torch.library.custom_op("katago::board_attention_backward", mutates_args=())
def board_attention_backward(do: torch.Tensor, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, o: torch.Tensor,
                             lse: torch.Tensor, keymask: torch.Tensor,
                             scale: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _bwd_impl(do, q, k, v, o, lse, keymask, scale, _BWD_CONFIG)


@board_attention_backward.register_fake
def _(do, q, k, v, o, lse, keymask, scale):
    return (torch.empty_like(q, memory_format=torch.contiguous_format), torch.empty_like(k, memory_format=torch.contiguous_format),
            torch.empty_like(v, memory_format=torch.contiguous_format))


def _setup_context(ctx, inputs, output):
    q, k, v, keymask, scale = inputs
    o, lse = output
    # lse is only for the backward. Without this, autograd would materialize a zero gradient for it.
    ctx.mark_non_differentiable(lse)
    ctx.save_for_backward(q, k, v, o, lse, keymask)
    ctx.scale = scale


def _backward(ctx, do, dlse):
    q, k, v, o, lse, keymask = ctx.saved_tensors
    dq, dk, dv = board_attention_backward(do, q, k, v, o, lse, keymask, ctx.scale)
    return dq, dk, dv, None, None


board_attention_forward.register_autograd(_backward, setup_context=_setup_context)


def board_attention(q, k, v, keymask, scale):
    """softmax(q k^T * scale, keys restricted to keymask) v, for q, k, v of shape (B, H, S, D) in fp16 or bf16 and
    keymask of shape (B, S), nonzero for on-board keys (int8). Returns (B, H, S, D)."""
    return board_attention_forward(q, k, v, keymask, scale)[0]


# ---- Packed (variable-length) sequences ---------------------------------------------------------
#
# With packed tokens (see Model.packed_tokens) the trunk holds only on-board tokens, all boards'
# tokens concatenated into one sequence of length T. Board b's tokens are rows cu_seqlens[b] to
# cu_seqlens[b + 1] - 1, and each token attends to every token of its own board, so no mask is
# needed. The kernels are the ones above with the key mask replaced by the board's length.


@triton.jit
def _varlen_fwd_kernel(Q, K, V, O, LSE, CU, scale_log2, T, H,
                       D: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, IEEE: tl.constexpr):
    qb = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // H
    h = bh % H
    start = tl.load(CU + b)
    seq_len = tl.load(CU + b + 1) - start
    if qb * BLOCK_M < seq_len:
        offs_m = qb * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, D)
        row_base = h.to(tl.int64) * T + start
        base = row_base * D
        mask_m = offs_m < seq_len
        q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=mask_m[:, None], other=0.0)
        m_i = tl.full((BLOCK_M,), float("-inf"), tl.float32)
        l_i = tl.zeros((BLOCK_M,), tl.float32)
        acc = tl.zeros((BLOCK_M, D), tl.float32)
        for nb in range(0, tl.cdiv(seq_len, BLOCK_N)):
            offs_n = nb * BLOCK_N + tl.arange(0, BLOCK_N)
            m_i, l_i, acc = _fwd_step(q, K, V, base, offs_n, offs_d, offs_n < seq_len, m_i, l_i, acc, scale_log2,
                                      seq_len, D, IEEE)
        o = acc / l_i[:, None]
        tl.store(O + base + offs_m[:, None] * D + offs_d[None, :], o.to(O.dtype.element_ty), mask=mask_m[:, None])
        tl.store(LSE + row_base + offs_m, m_i + tl.log2(l_i), mask=mask_m)


@triton.jit
def _varlen_bwd_kernel(Q, K, V, DO, LSE, DELTA, CU, DQ32, DK, DV, scale, scale_log2, T, H,
                       D: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, IEEE: tl.constexpr):
    nb = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // H
    h = bh % H
    start = tl.load(CU + b)
    seq_len = tl.load(CU + b + 1) - start
    if nb * BLOCK_N < seq_len:
        offs_n = nb * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, D)
        row_base = h.to(tl.int64) * T + start
        base = row_base * D
        mask_n = offs_n < seq_len
        k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :], mask=mask_n[:, None], other=0.0)
        v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :], mask=mask_n[:, None], other=0.0)
        dk = tl.zeros((BLOCK_N, D), tl.float32)
        dv = tl.zeros((BLOCK_N, D), tl.float32)
        for mb in range(0, tl.cdiv(seq_len, BLOCK_M)):
            offs_m = mb * BLOCK_M + tl.arange(0, BLOCK_M)
            mask_m = offs_m < seq_len
            q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=mask_m[:, None], other=0.0)
            do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :], mask=mask_m[:, None], other=0.0)
            lse = tl.load(LSE + row_base + offs_m, mask=mask_m, other=0.0)
            delta = tl.load(DELTA + row_base + offs_m, mask=mask_m, other=0.0)
            p = tl.exp2(_dot(q, tl.trans(k), IEEE) * scale_log2 - lse[:, None])
            p = tl.where(mask_n[None, :] & mask_m[:, None], p, 0.0)
            dv += _dot(tl.trans(p.to(do.dtype)), do, IEEE)
            ds = p * (_dot(do, tl.trans(v), IEEE) - delta[:, None])
            ds_lo = ds.to(q.dtype)
            dk += _dot(tl.trans(ds_lo), q, IEEE)
            tl.atomic_add(DQ32 + base + offs_m[:, None] * D + offs_d[None, :], _dot(ds_lo, k, IEEE) * scale,
                          mask=mask_m[:, None], sem="relaxed")
        tl.store(DK + base + offs_n[:, None] * D + offs_d[None, :], (dk * scale).to(DK.dtype.element_ty),
                 mask=mask_n[:, None])
        tl.store(DV + base + offs_n[:, None] * D + offs_d[None, :], dv.to(DV.dtype.element_ty), mask=mask_n[:, None])


_VARLEN_FWD_CONFIG = perf_config.kernel_config("board_attn_varlen_fwd", dict(BLOCK_M=64, BLOCK_N=128, num_warps=4, num_stages=3))
_VARLEN_BWD_CONFIG = perf_config.kernel_config("board_attn_varlen_bwd", dict(BLOCK_M=64, BLOCK_N=128, num_warps=4, num_stages=1))
# fp32 inputs (training without autocast, and fp32 references in tests) use exact fp32 products, with smaller
# tiles to fit the larger elements in shared memory. Not tuned: this path is for correctness, not speed.
_VARLEN_FP32_CONFIG = dict(BLOCK_M=32, BLOCK_N=64, num_warps=4, num_stages=1)


def _check_varlen(q, k, v, cu_seqlens):
    assert q.dim() == 4 and q.shape[0] == 1 and q.shape == k.shape == v.shape, (q.shape, k.shape, v.shape)
    assert is_supported(q.shape[3], v.shape[3])
    assert q.dtype == k.dtype == v.dtype and q.dtype in (torch.float16, torch.bfloat16, torch.float32)
    assert cu_seqlens.dim() == 1 and cu_seqlens.dtype == torch.int32


def _varlen_fwd_impl(q, k, v, cu_seqlens, max_seqlen, scale, cfg):
    _check_varlen(q, k, v, cu_seqlens)
    ieee = q.dtype == torch.float32
    if ieee:
        cfg = _VARLEN_FP32_CONFIG
    _, H, T, D = q.shape
    num_seqs = cu_seqlens.shape[0] - 1
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    o = torch.empty_like(q)
    lse = torch.empty((1, H, T), device=q.device, dtype=torch.float32)
    grid = (triton.cdiv(max_seqlen, cfg["BLOCK_M"]), num_seqs * H)
    _varlen_fwd_kernel[grid](q, k, v, o, lse, cu_seqlens, scale * LOG2E, T, H, D=D, BLOCK_M=cfg["BLOCK_M"],
                             BLOCK_N=cfg["BLOCK_N"], IEEE=ieee, num_warps=cfg["num_warps"], num_stages=cfg["num_stages"])
    return o, lse


def _varlen_bwd_impl(do, q, k, v, o, lse, cu_seqlens, max_seqlen, scale, cfg):
    _check_varlen(q, k, v, cu_seqlens)
    ieee = q.dtype == torch.float32
    if ieee:
        cfg = _VARLEN_FP32_CONFIG
    _, H, T, D = q.shape
    num_seqs = cu_seqlens.shape[0] - 1
    q, k, v, o, do = q.contiguous(), k.contiguous(), v.contiguous(), o.contiguous(), do.contiguous()
    # Every row of the packed sequence belongs to some board, so the plain kernel computes delta for all of them.
    delta = torch.empty((1, H, T), device=q.device, dtype=torch.float32)
    _attn_bwd_delta_kernel[(triton.cdiv(T, 64), H)](o, do, delta, T, D=D, BLOCK_M=64)
    dq32 = torch.zeros((1, H, T, D), device=q.device, dtype=torch.float32)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    grid = (triton.cdiv(max_seqlen, cfg["BLOCK_N"]), num_seqs * H)
    _varlen_bwd_kernel[grid](q, k, v, do, lse, delta, cu_seqlens, dq32, dk, dv, scale, scale * LOG2E, T, H, D=D,
                             BLOCK_M=cfg["BLOCK_M"], BLOCK_N=cfg["BLOCK_N"], IEEE=ieee,
                             num_warps=cfg["num_warps"], num_stages=cfg["num_stages"])
    return dq32.to(q.dtype), dk, dv


@torch.library.custom_op("katago::board_attention_varlen_forward", mutates_args=())
def board_attention_varlen_forward(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, cu_seqlens: torch.Tensor,
                                   max_seqlen: int, scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    return _varlen_fwd_impl(q, k, v, cu_seqlens, max_seqlen, scale, _VARLEN_FWD_CONFIG)


@board_attention_varlen_forward.register_fake
def _(q, k, v, cu_seqlens, max_seqlen, scale):
    _, H, T, D = q.shape
    return torch.empty_like(q, memory_format=torch.contiguous_format), q.new_empty((1, H, T), dtype=torch.float32)


@torch.library.custom_op("katago::board_attention_varlen_backward", mutates_args=())
def board_attention_varlen_backward(do: torch.Tensor, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                                    o: torch.Tensor, lse: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int,
                                    scale: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _varlen_bwd_impl(do, q, k, v, o, lse, cu_seqlens, max_seqlen, scale, _VARLEN_BWD_CONFIG)


@board_attention_varlen_backward.register_fake
def _(do, q, k, v, o, lse, cu_seqlens, max_seqlen, scale):
    return (torch.empty_like(q, memory_format=torch.contiguous_format), torch.empty_like(k, memory_format=torch.contiguous_format),
            torch.empty_like(v, memory_format=torch.contiguous_format))


def _varlen_setup_context(ctx, inputs, output):
    q, k, v, cu_seqlens, max_seqlen, scale = inputs
    o, lse = output
    ctx.mark_non_differentiable(lse)
    ctx.save_for_backward(q, k, v, o, lse, cu_seqlens)
    ctx.max_seqlen = max_seqlen
    ctx.scale = scale


def _varlen_backward(ctx, do, dlse):
    q, k, v, o, lse, cu_seqlens = ctx.saved_tensors
    dq, dk, dv = board_attention_varlen_backward(do, q, k, v, o, lse, cu_seqlens, ctx.max_seqlen, ctx.scale)
    return dq, dk, dv, None, None, None


board_attention_varlen_forward.register_autograd(_varlen_backward, setup_context=_varlen_setup_context)


def board_attention_varlen(q, k, v, cu_seqlens, max_seqlen, scale):
    """Attention within each board of a packed sequence. q, k, v: (1, H, T, D) in fp16, bf16 or fp32 holding several
    boards' tokens one after another, board b in rows cu_seqlens[b] to cu_seqlens[b + 1] - 1 (cu_seqlens int32,
    starting at 0 and ending at T). max_seqlen bounds every board's length. Returns (1, H, T, D)."""
    return board_attention_varlen_forward(q, k, v, cu_seqlens, max_seqlen, scale)[0]

"""
Tests for the fused training-time kernels/paths in the transformer blocks:

  1. katago.train.fused_swiglu: the Triton dual-GEMM + SwiGLU op matches the plain
     two-GEMM + pointwise reference in forward and backward (fp16 and bf16), to within
     the error of the fp16 reference itself relative to an fp64 computation.
  2. TransformerAttentionBlock.fused_qkv_proj and TransformerFFNBlock.fused_gate_proj
     (one GEMM over concatenated weights) give the same outputs and parameter gradients as
     the separate-projection path, in fp32.
  3. TransformerFFNBlock under fp16 autocast with the fused SwiGLU kernel matches the
     autocast path without it, relative to an fp32 reference.
  4. katago.train.fused_rope: the learnable-RoPE op with the fused Triton backward matches
     autograd of the plain rotation, to within rounding (the kernels keep cos/sin in fp32).

These need a CUDA device and are skipped otherwise.
"""

import os

import pytest
import torch

cuda_available = torch.cuda.is_available()
pytestmark = pytest.mark.skipif(not cuda_available, reason="requires CUDA")


def _rel(a, b):
    return ((a.double() - b.double()).norm() / (b.double().norm() + 1e-30)).item()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("m", [4096, 4096 + 37])  # second one exercises the row mask
def test_fused_swiglu_matches_reference(dtype, m):
    from katago.train.fused_swiglu import fused_swiglu, reference_swiglu

    torch.manual_seed(0)
    dev = torch.device("cuda")
    k, n = 384, 1152
    x32 = torch.randn(m, k, device=dev)
    w1_32 = torch.randn(n, k, device=dev) / k**0.5
    w2_32 = torch.randn(n, k, device=dev) / k**0.5
    dh = torch.randn(m, n, device=dev).to(dtype)

    def inputs(cast):
        return [t.to(dtype).to(cast).clone().requires_grad_(True) for t in (x32, w1_32, w2_32)]

    xf, w1f, w2f = inputs(dtype)
    hf = fused_swiglu(xf, w1f, w2f)
    hf.backward(dh)

    xr, w1r, w2r = inputs(dtype)
    hr = reference_swiglu(xr, w1r, w2r)
    hr.backward(dh)

    x64, w164, w264 = inputs(torch.float64)
    h64 = reference_swiglu(x64, w164, w264)
    h64.backward(dh.double())

    # The fused op keeps the intermediates in fp32, so it should be no worse than the
    # low-precision reference relative to fp64 (allow 1.5x slack for summation order).
    for name, f, r, exact in (
        ("out", hf, hr, h64),
        ("dx", xf.grad, xr.grad, x64.grad),
        ("dw1", w1f.grad, w1r.grad, w164.grad),
        ("dw2", w2f.grad, w2r.grad, w264.grad),
    ):
        err_f = _rel(f, exact)
        err_r = _rel(r, exact)
        assert err_f <= 1.5 * err_r + 1e-6, f"{name}: fused err {err_f} vs reference err {err_r}"


def _make_blocks(dev):
    from katago.train import modelconfigs
    from katago.train.model_pytorch import TransformerAttentionBlock, TransformerFFNBlock

    config = modelconfigs.config_of_name["b11c768h12nbt3tflrs-fson-silu"].copy()
    pos_len = 19
    torch.manual_seed(0)
    attn = TransformerAttentionBlock("attn", 384, config, "silu", pos_len, use_rope=True).to(dev)
    ffn = TransformerFFNBlock("ffn", 384, config, "silu", use_swiglu=True).to(dev)
    # Give the (identity-initialized) norms and zero-initialized projections nontrivial values.
    with torch.no_grad():
        for p in list(attn.parameters()) + list(ffn.parameters()):
            p.add_(torch.randn_like(p) * 0.05)
    return attn, ffn


def _board_inputs(dev, batch=6, pos_len=19):
    torch.manual_seed(1)
    x = torch.randn(batch, 384, pos_len, pos_len, device=dev)
    mask = torch.ones(batch, 1, pos_len, pos_len, device=dev)
    mask[0, :, 9:, :] = 0.0  # one smaller board
    mask[0, :, :, 9:] = 0.0
    mask_sum_hw = mask.sum(dim=(2, 3), keepdim=True)
    mask_sum = mask.sum()
    return x, mask, mask_sum_hw, mask_sum


def _run_blocks(attn, ffn, fused, dev, amp=False, use_kernel=False):
    attn.fused_qkv_proj = fused
    ffn.fused_gate_proj = fused
    ffn.fused_swiglu_kernel = use_kernel
    x, mask, mask_sum_hw, mask_sum = _board_inputs(dev)
    for p in list(attn.parameters()) + list(ffn.parameters()):
        p.grad = None
    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp):
        out = attn(x, mask=mask, mask_sum_hw=mask_sum_hw, mask_sum=mask_sum, extra_outputs=None)
        out = out + ffn(out, mask=mask, mask_sum_hw=mask_sum_hw, mask_sum=mask_sum, extra_outputs=None)
    out = out.float()
    out.square().mean().backward()
    grads = {n: p.grad.detach().clone() for n, p in list(attn.named_parameters()) + list(ffn.named_parameters())}
    return out.detach(), grads


def _grad_rel(ga, gb):
    d = sum((ga[n] - gb[n]).double().square().sum() for n in ga).sqrt()
    a = sum(gb[n].double().square().sum() for n in gb).sqrt()
    return (d / a).item()


def test_fused_projections_match_separate_fp32():
    dev = torch.device("cuda")
    prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        attn, ffn = _make_blocks(dev)
        out_sep, grads_sep = _run_blocks(attn, ffn, fused=False, dev=dev)
        out_fused, grads_fused = _run_blocks(attn, ffn, fused=True, dev=dev)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev
    assert _rel(out_fused, out_sep) < 1e-5
    assert _grad_rel(grads_fused, grads_sep) < 1e-5


def test_fused_swiglu_kernel_in_ffn_block_under_autocast():
    dev = torch.device("cuda")
    prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        attn, ffn = _make_blocks(dev)
        out32, grads32 = _run_blocks(attn, ffn, fused=True, dev=dev, amp=False)
        out_amp, grads_amp = _run_blocks(attn, ffn, fused=True, dev=dev, amp=True, use_kernel=False)
        out_k, grads_k = _run_blocks(attn, ffn, fused=True, dev=dev, amp=True, use_kernel=True)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev
    # Kernel path is no worse than the plain autocast path, relative to fp32.
    assert _rel(out_k, out32) <= 1.5 * _rel(out_amp, out32) + 1e-5
    assert _grad_rel(grads_k, grads32) <= 1.5 * _grad_rel(grads_amp, grads32) + 1e-5
    # And it is genuinely close to the plain autocast path.
    assert _rel(out_k, out_amp) < 1e-2


@pytest.mark.parametrize("dtype,batch,pos_len,heads,head_dim,v_head_dim", [
    (torch.float32, 6, 19, 12, 32, 32),
    (torch.float16, 6, 19, 12, 32, 32),
    (torch.float16, 5, 19, 6, 32, 32),   # odd batch exercises the batch-chunk tail of the backward
    (torch.bfloat16, 3, 9, 6, 32, 16),   # value head dim != query head dim, small board
])
def test_fused_rope_backward_matches_autograd(dtype, batch, pos_len, heads, head_dim, v_head_dim):
    from katago.train.fused_rope import learnable_rope_qkv
    from katago.train.model_pytorch import compute_learnable_rope_cos_sin, apply_learnable_rotary_emb

    torch.manual_seed(0)
    dev = torch.device("cuda")
    seq = pos_len * pos_len

    def reference(qkv, freqs):
        hd = heads * head_dim
        q = qkv[..., :hd].view(batch, seq, heads, head_dim)
        k = qkv[..., hd:2 * hd].view(batch, seq, heads, head_dim)
        v = qkv[..., 2 * hd:].view(batch, seq, heads, v_head_dim)
        s_idx = torch.arange(seq, device=dev)
        cos, sin = compute_learnable_rope_cos_sin((s_idx % pos_len).float(), (s_idx // pos_len).float(), freqs)
        q, k = apply_learnable_rotary_emb(q, k, cos, sin, cos, sin)
        return q, k, v.permute(0, 2, 1, 3)

    qkv0 = torch.randn(batch, seq, 2 * heads * head_dim + heads * v_head_dim, device=dev, dtype=dtype)
    freqs0 = torch.randn(heads, head_dim // 2, 2, device=dev) * 0.3
    gq = torch.randn(batch, heads, seq, head_dim, device=dev, dtype=dtype)
    gk = torch.randn_like(gq)
    gv = torch.randn(batch, heads, seq, v_head_dim, device=dev, dtype=dtype)

    def run(fn):
        qkv = qkv0.clone().requires_grad_(True)
        freqs = freqs0.clone().requires_grad_(True)
        q, k, v = fn(qkv, freqs)
        # Consumers see (B, H, S, D), as attention does.
        loss = (q.permute(0, 2, 1, 3).float() * gq.float()).sum() + (k.permute(0, 2, 1, 3).float() * gk.float()).sum() + (v.float() * gv.float()).sum()
        loss.backward()
        return [q.detach(), k.detach(), v.detach()], qkv.grad.clone(), freqs.grad.clone()

    outs_r, gqkv_r, gf_r = run(reference)

    def fused(a, b):
        q, k, v = learnable_rope_qkv(a, b, pos_len, heads, head_dim, v_head_dim)  # (B, H, S, D) each
        return q.permute(0, 2, 1, 3), k.permute(0, 2, 1, 3), v

    outs_f, gqkv_f, gf_f = run(fused)
    tol = {torch.float32: 1e-5, torch.float16: 2e-3, torch.bfloat16: 1.5e-2}[dtype]
    for a, b in zip(outs_f, outs_r):
        assert _rel(a, b) < tol
    assert _rel(gqkv_f, gqkv_r) < tol
    assert _rel(gf_f, gf_r) < tol


@pytest.mark.parametrize("dtype,batch,pos_len,heads,head_dim,v_head_dim", [
    (torch.float32, 6, 19, 12, 32, 32),
    (torch.float16, 6, 19, 12, 32, 32),
    (torch.float16, 5, 19, 6, 32, 32),
    (torch.bfloat16, 3, 9, 6, 32, 16),
])
def test_fused_rope_qkn_matches_autograd(dtype, batch, pos_len, heads, head_dim, v_head_dim):
    from katago.train.fused_rope import learnable_rope_qkn
    from katago.train.model_pytorch import compute_learnable_rope_cos_sin, apply_learnable_rotary_emb

    torch.manual_seed(0)
    dev = torch.device("cuda")
    seq = pos_len * pos_len
    eps = 1e-6

    def reference(qkv, freqs, qw, kw):
        hd = heads * head_dim
        q = qkv[..., :hd].view(batch, seq, heads, head_dim)
        k = qkv[..., hd:2 * hd].view(batch, seq, heads, head_dim)
        v = qkv[..., 2 * hd:].view(batch, seq, heads, v_head_dim)
        s_idx = torch.arange(seq, device=dev)
        cos, sin = compute_learnable_rope_cos_sin((s_idx % pos_len).float(), (s_idx // pos_len).float(), freqs)
        q, k = apply_learnable_rotary_emb(q, k, cos, sin, cos, sin)
        with torch.amp.autocast("cuda", dtype=dtype, enabled=(dtype != torch.float32)):
            q = torch.nn.functional.rms_norm(q, (head_dim,), qw, eps)
            k = torch.nn.functional.rms_norm(k, (head_dim,), kw, eps)
        return q, k, v.permute(0, 2, 1, 3)

    qkv0 = torch.randn(batch, seq, 2 * heads * head_dim + heads * v_head_dim, device=dev, dtype=dtype)
    freqs0 = torch.randn(heads, head_dim // 2, 2, device=dev) * 0.3
    qw0 = 1.0 + 0.2 * torch.randn(head_dim, device=dev)
    kw0 = 1.0 + 0.2 * torch.randn(head_dim, device=dev)
    gq = torch.randn(batch, heads, seq, head_dim, device=dev, dtype=dtype)
    gk = torch.randn_like(gq)
    gv = torch.randn(batch, heads, seq, v_head_dim, device=dev, dtype=dtype)

    def run(fn):
        qkv = qkv0.clone().requires_grad_(True)
        freqs = freqs0.clone().requires_grad_(True)
        qw = qw0.clone().requires_grad_(True)
        kw = kw0.clone().requires_grad_(True)
        q, k, v = fn(qkv, freqs, qw, kw)
        loss = (q.permute(0, 2, 1, 3).float() * gq.float()).sum() + (k.permute(0, 2, 1, 3).float() * gk.float()).sum() + (v.float() * gv.float()).sum()
        loss.backward()
        return [q.detach(), k.detach(), v.detach()], qkv.grad.clone(), freqs.grad.clone(), qw.grad.clone(), kw.grad.clone()

    outs_r, gqkv_r, gf_r, gqw_r, gkw_r = run(reference)

    def fused(a, b, qw, kw):
        q, k, v = learnable_rope_qkn(a, b, qw, kw, eps, pos_len, heads, head_dim, v_head_dim)
        return q.permute(0, 2, 1, 3), k.permute(0, 2, 1, 3), v

    outs_f, gqkv_f, gf_f, gqw_f, gkw_f = run(fused)
    tol = {torch.float32: 1e-5, torch.float16: 3e-3, torch.bfloat16: 2e-2}[dtype]
    for a, b in zip(outs_f, outs_r):
        assert _rel(a, b) < tol
    assert _rel(gqkv_f, gqkv_r) < tol
    assert _rel(gf_f, gf_r) < tol
    assert _rel(gqw_f, gqw_r) < tol
    assert _rel(gkw_f, gkw_r) < tol


@pytest.mark.parametrize("qk_norm", [False, True])
@pytest.mark.parametrize("dtype,batch,norm_batch", [
    (torch.float32, 5, 2),
    (torch.float16, 6, 2),
    (torch.float16, 7, 7),
])
def test_fused_rope_penalty_norms_match_autograd(qk_norm, dtype, batch, norm_batch):
    """learnable_rope_qkv / learnable_rope_qkn with norm_batch > 0: the returned squared row norms of
    the output Q and K and the gradients through them match autograd of a plain PyTorch reference."""
    from katago.train.fused_rope import learnable_rope_qkv, learnable_rope_qkn

    torch.manual_seed(0)
    dev = torch.device("cuda")
    pos_len, heads, head_dim, v_head_dim = 19, 6, 32, 32
    seq = pos_len * pos_len
    eps = 1e-6
    hd = heads * head_dim

    def reference(qkv, freqs, qw, kw):
        q = qkv[..., :hd].double().reshape(batch, seq, heads, head_dim // 2, 2)
        k = qkv[..., hd:2 * hd].double().reshape(batch, seq, heads, head_dim // 2, 2)
        v = qkv[..., 2 * hd:].view(batch, seq, heads, v_head_dim).permute(0, 2, 1, 3)
        s_idx = torch.arange(seq, device=dev, dtype=torch.float64)
        ang = (s_idx % pos_len)[:, None, None] * freqs.double()[None, :, :, 0] + torch.div(s_idx, pos_len, rounding_mode="floor")[:, None, None] * freqs.double()[None, :, :, 1]
        c, sn = torch.cos(ang), torch.sin(ang)
        def rot(x):
            return torch.stack([x[..., 0] * c - x[..., 1] * sn, x[..., 0] * sn + x[..., 1] * c], dim=-1).reshape(batch, seq, heads, head_dim)
        q, k = rot(q), rot(k)
        if qk_norm:
            q = q * torch.rsqrt(q.square().mean(-1, keepdim=True) + eps) * qw.double()
            k = k * torch.rsqrt(k.square().mean(-1, keepdim=True) + eps) * kw.double()
        q, k = q.permute(0, 2, 1, 3), k.permute(0, 2, 1, 3)
        return q, k, v, q[:norm_batch].square().sum(-1), k[:norm_batch].square().sum(-1)

    def fused(qkv, freqs, qw, kw):
        if qk_norm:
            return learnable_rope_qkn(qkv, freqs, qw, kw, eps, pos_len, heads, head_dim, v_head_dim, norm_batch=norm_batch)
        return learnable_rope_qkv(qkv, freqs, pos_len, heads, head_dim, v_head_dim, norm_batch=norm_batch)

    qkv0 = torch.randn(batch, seq, 2 * hd + heads * v_head_dim, device=dev, dtype=dtype)
    freqs0 = torch.randn(heads, head_dim // 2, 2, device=dev) * 0.3
    qw0 = 1.0 + 0.2 * torch.randn(head_dim, device=dev)
    kw0 = 1.0 + 0.2 * torch.randn(head_dim, device=dev)
    grads = [torch.randn(batch, heads, seq, head_dim, device=dev), torch.randn(batch, heads, seq, head_dim, device=dev),
             torch.randn(batch, heads, seq, v_head_dim, device=dev),
             torch.randn(norm_batch, heads, seq, device=dev) * 0.05, torch.randn(norm_batch, heads, seq, device=dev) * 0.05]

    def run(fn):
        qkv = qkv0.clone().requires_grad_(True)
        freqs = freqs0.clone().requires_grad_(True)
        qw = qw0.clone().requires_grad_(True)
        kw = kw0.clone().requires_grad_(True)
        outs = fn(qkv, freqs, qw, kw)
        loss = sum((o.double() * g.double()).sum() for o, g in zip(outs, grads))
        loss.backward()
        res = [o.detach() for o in outs] + [qkv.grad, freqs.grad]
        if qk_norm:
            res += [qw.grad, kw.grad]
        return res

    tol = {torch.float32: 1e-5, torch.float16: 3e-3}[dtype]
    for a, b in zip(run(fused), run(reference)):
        assert _rel(a, b) < tol


@pytest.mark.parametrize("heads", [12, 6])
def test_flex_kernel_options_match_default(heads):
    """The flex attention kernel_options from get_flex_kernel_options (tuned tiles and
    BLOCKS_ARE_CONTIGUOUS) give the same outputs and gradients as flex's defaults on real mixed-board
    masks, and every block index list of those masks is a contiguous run, which BLOCKS_ARE_CONTIGUOUS
    relies on."""
    from katago.train import modelconfigs
    from katago.train.model_pytorch import build_flex_attention_block_mask, get_flex_kernel_options
    from benchmark_fresh_model import load_batch
    from torch.nn.attention.flex_attention import flex_attention

    dev = torch.device("cuda")
    batch, seq, head_dim = 96, 361, 32
    cfg = modelconfigs.config_of_name["b11c768h12nbt3tflrs-fson-silu"]
    data = load_batch(os.path.join(os.path.dirname(__file__), "..", "testdata", "benchmark_data_1024.npz"), 1024, 19, cfg, dev)
    board = data["binaryInputNCHW"][:, 0:1]
    # One sample of each distinct on-board count in the data, so every board size is covered.
    counts = board.reshape(board.shape[0], -1).sum(1)
    first_of_count = {}
    for i, c in enumerate(counts.tolist()):
        first_of_count.setdefault(c, i)
    idx = list(first_of_count.values())
    idx = (idx * (batch // len(idx) + 1))[:batch]
    mask = board[idx]

    block_mask = build_flex_attention_block_mask(mask, compile_inner=True)
    for num_name, idx_name in [("kv_num_blocks", "kv_indices"), ("full_kv_num_blocks", "full_kv_indices"),
                               ("q_num_blocks", "q_indices"), ("full_q_num_blocks", "full_q_indices")]:
        nums = getattr(block_mask, num_name)
        inds = getattr(block_mask, idx_name)
        if nums is None:
            continue
        ar = torch.arange(inds.shape[-1], device=dev)
        valid = ar < nums[..., None]
        expected = inds[..., :1] + ar
        assert torch.equal(torch.where(valid, inds, 0), torch.where(valid, expected, 0)), num_name

    opts = get_flex_kernel_options(head_dim, head_dim)
    assert opts is not None
    flex = torch.compile(flex_attention, dynamic=False)
    torch.manual_seed(0)
    q0, k0, v0, g = [torch.randn(batch, heads, seq, head_dim, device=dev, dtype=torch.float16) for _ in range(4)]

    def run(kernel_options):
        q, k, v = [t.clone().requires_grad_(True) for t in (q0, k0, v0)]
        o = flex(q, k, v, block_mask=block_mask, scale=head_dim ** -0.5, kernel_options=kernel_options)
        return [o.detach()] + list(torch.autograd.grad(o, (q, k, v), g))

    onboard = (mask.reshape(batch, 1, seq, 1) > 0.5)
    for a, b in zip(run(opts), run(None)):
        assert torch.isfinite(a).all()
        # Off-board query rows are garbage by design; compare on-board rows.
        assert _rel(torch.where(onboard, a, 0), torch.where(onboard, b, 0)) < 2e-3


@pytest.mark.parametrize("model_kind,batch,per_block", [
    ("b10c384h6nbttflrs-fson-silu", 128, True),
    ("b10c384h6nbttflrs-fson-silu", 128, False),
])
def test_compiled_model_matches_eager(model_kind, batch, per_block, monkeypatch):
    """A model compiled the way training compiles it gives the same gradients as eager, with the
    per-block trunk (fused kernels on) and as a single graph (fused attention kernels turned off by
    configure_model_for_compile). Guards against inductor copying the RoPE custom op outputs into
    channels-last order for flex attention in a graph with convolutions, which made the flex attention
    backward return garbage (NaN with dirty memory) for this 6-head model at batch sizes >= 128."""
    from torch.amp import autocast
    from katago.train import modelconfigs
    from katago.train.model_pytorch import Model, TransformerAttentionBlock
    from katago.train.trainloop_helpers import wrap_model_for_training
    from benchmark_fresh_model import load_batch

    monkeypatch.setenv("KATAGO_COMPILE_PER_BLOCK", "1" if per_block else "0")
    dev = torch.device("cuda")
    torch.manual_seed(3)
    cfg = modelconfigs.config_of_name[model_kind].copy()
    model = Model(cfg, 19)
    model.initialize()
    model.to(dev)
    model.train()
    data = load_batch(os.path.join(os.path.dirname(__file__), "..", "testdata", "benchmark_data_1024.npz"), batch, 19, cfg, dev)
    # Fill freed memory with NaN so that any read of uninitialized memory shows up.
    junk = torch.empty(torch.cuda.mem_get_info()[0] // 4, dtype=torch.float16, device=dev)
    junk.fill_(float("nan"))
    del junk

    def run(fn, amp):
        model.zero_grad(set_to_none=True)
        with autocast("cuda", dtype=torch.float16, enabled=amp):
            outs = fn(data["binaryInputNCHW"], data["globalInputNC"])
        loss = sum(o.float().square().mean() for heads in outs for o in heads)
        loss.backward()
        return {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}

    grads_fp32 = run(model, amp=False)
    grads_eager = run(model, amp=True)
    compiled = wrap_model_for_training(model, dev, world_size=1, no_compile=False)
    assert model.compile_per_block_trunk == per_block
    fused_rope_active = any(m.fused_rope_backward for m in model.modules() if isinstance(m, TransformerAttentionBlock))
    assert fused_rope_active == per_block
    grads_compiled = run(compiled, amp=True)
    grads_compiled = run(compiled, amp=True)
    nonfinite = [n for n, g in grads_compiled.items() if not torch.isfinite(g).all()]
    assert not nonfinite, nonfinite[:5]
    # No worse than eager fp16 relative to fp32 (both differ from it by fp16 rounding noise).
    err_compiled = _grad_rel(grads_compiled, grads_fp32)
    err_eager = _grad_rel(grads_eager, grads_fp32)
    assert err_compiled <= 1.5 * err_eager + 1e-4, (err_compiled, err_eager)


@pytest.mark.parametrize("dtype,heads,head_dim", [
    (torch.float16, 12, 32),
    (torch.float16, 6, 32),
    (torch.bfloat16, 8, 32),
    (torch.float16, 4, 64),
])
def test_board_attention_matches_reference(dtype, heads, head_dim):
    """katago.train.board_attention matches an fp32 masked-softmax reference in output and gradients on real
    mixed-board masks, as closely as flex attention does."""
    from katago.train import modelconfigs
    from katago.train.board_attention import board_attention
    from benchmark_fresh_model import load_batch

    dev = torch.device("cuda")
    batch, seq = 64, 361
    cfg = modelconfigs.config_of_name["b11c768h12nbt3tflrs-fson-silu"]
    data = load_batch(os.path.join(os.path.dirname(__file__), "..", "testdata", "benchmark_data_1024.npz"), 1024, 19, cfg, dev)
    board = data["binaryInputNCHW"][:, 0].reshape(1024, seq) > 0.5
    # One sample of each distinct on-board count, so every board size in the data is covered.
    first_of_count = {}
    for i, c in enumerate(board.sum(1).tolist()):
        first_of_count.setdefault(c, i)
    idx = (list(first_of_count.values()) * batch)[:batch]
    keymask = board[idx]
    scale = head_dim ** -0.5
    torch.manual_seed(0)
    q0, k0, v0, g = [torch.randn(batch, heads, seq, head_dim, device=dev, dtype=dtype) for _ in range(4)]

    q, k, v = [t.float().requires_grad_(True) for t in (q0, k0, v0)]
    p = torch.softmax(torch.where(keymask[:, None, None, :], (q @ k.transpose(-1, -2)) * scale, float("-inf")), dim=-1)
    o = p @ v
    ref = [o.detach()] + list(torch.autograd.grad(o, (q, k, v), g.float()))

    q, k, v = [t.clone().requires_grad_(True) for t in (q0, k0, v0)]
    o = board_attention(q, k, v, keymask.to(torch.int8), scale)
    out = [o.detach()] + list(torch.autograd.grad(o, (q, k, v), g))
    onboard = keymask[:, None, :, None]
    tol = {torch.float16: 2e-3, torch.bfloat16: 1.5e-2}[dtype]
    for a, b in zip(out, ref):
        assert torch.isfinite(a).all()
        assert _rel(torch.where(onboard, a.float(), 0.0), torch.where(onboard, b, 0.0)) < tol


def test_board_attention_in_model_matches_flex(monkeypatch):
    """A transformer model gives the same outputs and gradients with KATAGO_ATTENTION_KERNEL=board as with flex
    attention, under fp16 autocast, relative to their common difference from fp32."""
    from torch.amp import autocast
    from katago.train import modelconfigs
    import katago.train.model_pytorch as mp
    from katago.train.model_pytorch import Model
    from benchmark_fresh_model import load_batch

    dev = torch.device("cuda")
    torch.manual_seed(3)
    cfg = modelconfigs.config_of_name["b10c384h6nbttflrs-fson-silu-rsnh"].copy()
    model = Model(cfg, 19)
    model.initialize()
    model.to(dev)
    model.train()
    data = load_batch(os.path.join(os.path.dirname(__file__), "..", "testdata", "benchmark_data_1024.npz"), 48, 19, cfg, dev)

    def run(kernel, amp):
        monkeypatch.setattr(mp, "ATTENTION_KERNEL", kernel)
        model.zero_grad(set_to_none=True)
        with autocast("cuda", dtype=torch.float16, enabled=amp):
            outs = model(data["binaryInputNCHW"], data["globalInputNC"])
        loss = sum(o.float().square().mean() for heads in outs for o in heads)
        (loss * 1024.0).backward()
        return {n: p.grad.detach().clone() / 1024.0 for n, p in model.named_parameters() if p.grad is not None}

    ref = run("flex", amp=False)
    flex = run("flex", amp=True)
    board = run("board", amp=True)
    assert set(board) == set(ref)
    assert all(torch.isfinite(t).all() for t in board.values())
    assert _grad_rel(board, ref) <= 1.5 * _grad_rel(flex, ref) + 1e-4


@pytest.mark.parametrize("dtype,heads,head_dim", [
    (torch.float16, 12, 32),
    (torch.bfloat16, 8, 32),
    (torch.float16, 4, 64),
    (torch.float32, 12, 32),
])
def test_board_attention_varlen_matches_reference(dtype, heads, head_dim):
    """board_attention_varlen on a packed sequence of boards of mixed sizes matches fp32 attention computed
    separately per board, in output and gradients."""
    from katago.train.board_attention import board_attention_varlen

    dev = torch.device("cuda")
    lengths = [361, 81, 169, 361, 324, 49, 361, 323, 256, 1, 361, 130]
    cu = torch.tensor([0] + lengths, device=dev).cumsum(0).to(torch.int32)
    total = sum(lengths)
    scale = head_dim ** -0.5
    torch.manual_seed(0)
    q0, k0, v0, g = [torch.randn(1, heads, total, head_dim, device=dev, dtype=dtype) for _ in range(4)]

    q, k, v = [t.float().requires_grad_(True) for t in (q0, k0, v0)]
    outs = []
    for b in range(len(lengths)):
        sl = slice(cu[b].item(), cu[b + 1].item())
        p = torch.softmax((q[:, :, sl] @ k[:, :, sl].transpose(-1, -2)) * scale, dim=-1)
        outs.append(p @ v[:, :, sl])
    o = torch.cat(outs, dim=2)
    ref = [o.detach()] + list(torch.autograd.grad(o, (q, k, v), g.float()))

    q, k, v = [t.clone().requires_grad_(True) for t in (q0, k0, v0)]
    o = board_attention_varlen(q, k, v, cu, 361, scale)
    out = [o.detach()] + list(torch.autograd.grad(o, (q, k, v), g))
    tol = {torch.float16: 2e-3, torch.bfloat16: 1.5e-2, torch.float32: 1e-5}[dtype]
    for a, b in zip(out, ref):
        assert torch.isfinite(a).all()
        assert _rel(a.float(), b) < tol


@pytest.mark.parametrize("qk_norm,amp_dtype", [(False, torch.float16), (True, torch.float16), (False, torch.bfloat16)])
def test_packed_tokens_match_unpacked(qk_norm, amp_dtype):
    """The packed-token trunk (Model.packed_tokens) gives the same outputs and gradients as the unpacked per-block
    path: closely in fp32, and under autocast relative to their common difference from fp32. On mixed board sizes
    without the attention logit penalty, and with the penalty on full boards (where both see the same tokens)."""
    from torch.amp import autocast
    from katago.train import modelconfigs
    from katago.train.model_pytorch import Model
    from benchmark_fresh_model import load_batch

    dev = torch.device("cuda")
    torch.manual_seed(3)
    cfg = modelconfigs.config_of_name["b10c384h6nbttflrs-fson-silu-rsnh"].copy()
    cfg["attention_qk_norm"] = qk_norm
    model = Model(cfg, 19)
    model.initialize()
    model.to(dev)
    model.train()
    model.compile_per_block_trunk = True
    assert model.supports_packed_tokens()
    if qk_norm:
        # Unit norm weights would make the head norms exactly equal across tokens; perturb them so the
        # per-board penalty maxima depend on which tokens are included.
        with torch.no_grad():
            for m in model.modules():
                if hasattr(m, "q_norm") and hasattr(m.q_norm, "weight"):
                    m.q_norm.weight.add_(0.3 * torch.randn_like(m.q_norm.weight))
                    m.k_norm.weight.add_(0.3 * torch.randn_like(m.k_norm.weight))
    data = load_batch(os.path.join(os.path.dirname(__file__), "..", "testdata", "benchmark_data_1024.npz"), 64, 19, cfg, dev)
    x, g = data["binaryInputNCHW"], data["globalInputNC"]
    on_board = x[:, 0].sum(dim=(1, 2))
    assert len(set(on_board.tolist())) > 3
    full = on_board == 361

    def run(packed, amp, xin, gin, penalty):
        model.packed_tokens = packed
        model.attn_logit_penalty_cap = 1e-3 if penalty else None
        model.attn_logit_penalty_batch_frac = 0.25
        model.zero_grad(set_to_none=True)
        with autocast("cuda", dtype=amp_dtype, enabled=amp):
            outs = model(xin, gin)
        loss = sum(o.float().square().mean() for heads in outs for o in heads)
        pen = model.attn_logit_penalty_per_sample.detach().float().clone() if penalty else None
        if penalty:
            loss = loss + model.attn_logit_penalty_per_sample.float().sum()
        (loss * 1024.0).backward()
        grads = {n: p.grad.detach().clone() / 1024.0 for n, p in model.named_parameters() if p.grad is not None}
        flat = torch.cat([o.detach().float().flatten() for heads in outs for o in heads])
        return flat, grads, pen

    for xin, gin, penalty in ((x, g, False), (x[full][:24], g[full][:24], True)):
        out_ref, grads_ref, pen_ref = run(False, False, xin, gin, penalty)
        out_un, grads_un, pen_un = run(False, True, xin, gin, penalty)
        out_pk, grads_pk, pen_pk = run(True, True, xin, gin, penalty)
        out_pk32, grads_pk32, pen_pk32 = run(True, False, xin, gin, penalty)
        # In fp32 the two paths differ only in summation order.
        assert _rel(out_pk32, out_ref) < 1e-5
        assert _grad_rel(grads_pk32, grads_ref) < 1e-4, _grad_rel(grads_pk32, grads_ref)
        if penalty:
            assert _rel(pen_pk32, pen_ref) < 1e-5
        assert set(grads_pk) == set(grads_ref)
        assert all(torch.isfinite(t).all() for t in grads_pk.values())
        assert _rel(out_pk, out_ref) <= 1.5 * _rel(out_un, out_ref) + 1e-6
        # The penalty's gradient reaches only the tokens with the largest query and key norm per board and head.
        # Under fp16 those maxima can land on different near-tied tokens than in fp32, so with the penalty both
        # variants differ from fp32 by a few percent, by varying amounts. test_rope_packed_positions_match_unpacked
        # checks the penalty norms and their gradients exactly in fp32.
        grad_factor = 3.0 if penalty else 1.5
        assert _grad_rel(grads_pk, grads_ref) <= grad_factor * _grad_rel(grads_un, grads_ref) + 1e-4
        if penalty:
            assert pen_ref.sum() > 0
            assert _rel(pen_pk, pen_ref) <= 1.5 * _rel(pen_un, pen_ref) + 1e-4


@pytest.mark.parametrize("qk_norm", [False, True])
def test_rope_packed_positions_match_unpacked(qk_norm):
    """The fused RoPE ops with per-token positions on a packed sequence (pos argument) match the unpacked ops on the
    same boards in fp32: rotated outputs, squared norms laid out by board position, and gradients with respect to
    qkv, the frequencies and the norm weights, with upstream gradients that are zero at off-board positions."""
    from katago.train.fused_rope import learnable_rope_qkv, learnable_rope_qkn

    dev = torch.device("cuda")
    torch.manual_seed(5)
    pos_len, heads, d = 19, 4, 32
    seq = pos_len * pos_len
    channels = 3 * heads * d
    sizes = [(19, 19), (9, 9), (13, 19), (19, 19), (7, 11)]
    batch = len(sizes)
    norm_batch = 3
    onboard = torch.zeros(batch, pos_len, pos_len, dtype=torch.bool, device=dev)
    for b, (h, w) in enumerate(sizes):
        onboard[b, :h, :w] = True
    onboard = onboard.reshape(batch, seq)
    index = onboard.reshape(-1).nonzero().squeeze(1)
    pos = torch.stack([index % seq, index // seq]).to(torch.int32)

    qkv0 = torch.randn(batch, seq, channels, device=dev)
    freqs0 = 0.3 * torch.randn(heads, d // 2, 2, device=dev)
    qw0 = 1.0 + 0.3 * torch.randn(d, device=dev)
    kw0 = 1.0 + 0.3 * torch.randn(d, device=dev)
    on4 = onboard[:, None, :, None]
    g_out = [torch.randn(batch, heads, seq, d, device=dev) * on4 for _ in range(3)]
    on_norm = onboard[:norm_batch, None, :]
    g_n2 = [torch.randn(norm_batch, heads, seq, device=dev) * on_norm for _ in range(2)]

    def run(packed):
        qkv = qkv0.clone().requires_grad_(True)
        freqs = freqs0.clone().requires_grad_(True)
        qw = qw0.clone().requires_grad_(True)
        kw = kw0.clone().requires_grad_(True)
        x = qkv.reshape(batch * seq, channels).index_select(0, index).unsqueeze(0) if packed else qkv
        p = pos if packed else None
        if qk_norm:
            outs = learnable_rope_qkn(x, freqs, qw, kw, 1e-6, pos_len, heads, d, d, norm_batch=norm_batch, pos=p)
        else:
            outs = learnable_rope_qkv(x, freqs, pos_len, heads, d, d, norm_batch=norm_batch, pos=p)
        q, k, v, qn2, kn2 = outs
        if packed:
            def unpack(t):
                full = t.new_zeros((heads, batch * seq, d)).index_copy(1, index, t[0])
                return full.reshape(heads, batch, seq, d).transpose(0, 1)
            q, k, v = unpack(q), unpack(k), unpack(v)
        loss = sum((a * g).sum() for a, g in zip((q, k, v), g_out)) + (qn2 * g_n2[0]).sum() + (kn2 * g_n2[1]).sum()
        params = (qkv, freqs, qw, kw) if qk_norm else (qkv, freqs)
        grads = torch.autograd.grad(loss, params)
        return [t.detach() * on4 for t in (q, k, v)] + [qn2.detach() * on_norm, kn2.detach() * on_norm], grads

    out_un, grads_un = run(False)
    out_pk, grads_pk = run(True)
    for a, b in zip(out_pk, out_un):
        assert _rel(a, b) < 1e-6
    assert _rel(grads_pk[0] * onboard[:, :, None], grads_un[0] * onboard[:, :, None]) < 1e-6
    for a, b in zip(grads_pk[1:], grads_un[1:]):
        assert _rel(a, b) < 1e-5


def _persistent_swiglu_available():
    if not torch.cuda.is_available():
        return False
    from katago.train.fused_swiglu import persistent_available
    return persistent_available(torch.device("cuda"))


@pytest.mark.skipif(not _persistent_swiglu_available(), reason="persistent SwiGLU kernels need compute capability 9.0+")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("m,k,n", [(80864, 384, 1152), (1000, 256, 768), (77, 384, 1152)])
def test_persistent_swiglu_matches_reference(monkeypatch, dtype, m, k, n):
    """The persistent SwiGLU kernels (interleaved weights) give the same output and input/weight gradients as an fp32
    reference, as closely as the default fused kernel, including row counts that do not fill the last tile."""
    import katago.train.fused_swiglu as fs

    dev = torch.device("cuda")
    torch.manual_seed(0)
    x0 = torch.randn(m, k, device=dev, dtype=dtype)
    w10 = (torch.randn(n, k, device=dev) / k**0.5).to(dtype)
    w20 = (torch.randn(n, k, device=dev) / k**0.5).to(dtype)
    g = torch.randn(m, n, device=dev, dtype=dtype)

    xr, w1r, w2r = [t.float().requires_grad_(True) for t in (x0, w10, w20)]
    out = fs.reference_swiglu(xr, w1r, w2r)
    ref = [out.detach()] + list(torch.autograd.grad(out, (xr, w1r, w2r), g.float()))

    if not fs.persistent_usable(dev, k, n):
        # The default launch configs need more shared memory than some GPUs have (the tuner picks configs per GPU).
        # This one fits all of them.
        small = dict(BLOCK_M=128, BLOCK_N=64, BLOCK_K=64, GROUP_M=8, PROGRAMS_PER_SM=1, FLATTEN=False, WARP_SPEC=False,
                     num_warps=4, num_stages=2)
        monkeypatch.setattr(fs, "_PERSISTENT_FWD_CONFIG", small)
        monkeypatch.setattr(fs, "_PERSISTENT_BWD_CONFIG", small)
        monkeypatch.setattr(fs, "_persistent_usable", {})
        assert fs.persistent_usable(dev, k, n)

    def run(persistent):
        x, w1, w2 = [t.clone().requires_grad_(True) for t in (x0, w10, w20)]
        h = fs.fused_swiglu(x, w1, w2, persistent=persistent)
        return [h.detach()] + list(torch.autograd.grad(h, (x, w1, w2), g))

    base = run(False)
    pers = run(True)
    for a, b, r in zip(pers, base, ref):
        assert torch.isfinite(a).all()
        assert _rel(a.float(), r) <= 1.2 * _rel(b.float(), r) + 1e-4


@pytest.mark.parametrize("skip_empty", [False, True])
def test_board_attention_keys_not_at_start(monkeypatch, skip_empty):
    """board_attention stays exact when the first key blocks of a row hold no valid key (not the case for KataGo
    boards, which start at position 0, but the kernels should not depend on it), with and without skipping empty
    key blocks."""
    import katago.train.board_attention as ba

    monkeypatch.setattr(ba, "_FWD_CONFIG", dict(ba._FWD_CONFIG, SKIP_EMPTY=skip_empty))
    dev = torch.device("cuda")
    torch.manual_seed(1)
    batch, heads, seq, d = 4, 4, 361, 32
    keymask = torch.zeros(batch, seq, dtype=torch.bool, device=dev)
    keymask[0, 200:220] = True
    keymask[1, 300:] = True
    keymask[2, :19] = True
    keymask[3, ::7] = True
    scale = d ** -0.5
    q0, k0, v0, g = [torch.randn(batch, heads, seq, d, device=dev, dtype=torch.float16) for _ in range(4)]
    q, k, v = [t.float().requires_grad_(True) for t in (q0, k0, v0)]
    p = torch.softmax(torch.where(keymask[:, None, None, :], (q @ k.transpose(-1, -2)) * scale, float("-inf")), dim=-1)
    o = p @ v
    ref = [o.detach()] + list(torch.autograd.grad(o, (q, k, v), g.float()))
    q, k, v = [t.clone().requires_grad_(True) for t in (q0, k0, v0)]
    o = ba.board_attention(q, k, v, keymask.to(torch.int8), scale)
    out = [o.detach()] + list(torch.autograd.grad(o, (q, k, v), g))
    for a, b in zip(out, ref):
        assert torch.isfinite(a).all()
        assert _rel(a.float(), b) < 2e-3


def test_transformer_forward_on_cpu():
    """A transformer model runs on CPU through both trunk paths: flex attention, which Inductor does not compile
    there, is only used on CUDA."""
    from katago.train import modelconfigs
    from katago.train.model_pytorch import Model
    from benchmark_fresh_model import load_batch

    cfg = modelconfigs.config_of_name["b10c384h6nbttflrs-fson-silu"].copy()
    batch = load_batch(os.path.join(os.path.dirname(__file__), "..", "testdata", "benchmark_data_1024.npz"), 2, 19, cfg,
                       torch.device("cpu"))
    model = Model(cfg, 19)
    model.initialize()
    assert model.use_flex_attention
    for per_block in (False, True):
        model.compile_per_block_trunk = per_block
        outs = model(batch["binaryInputNCHW"], batch["globalInputNC"])
        assert all(torch.isfinite(o).all() for heads in outs for o in heads)


def test_cuda_graph_compile_mode_rejected_with_per_block_trunk(monkeypatch):
    from katago.train import modelconfigs, trainloop_helpers
    from katago.train.model_pytorch import Model

    monkeypatch.setenv("KATAGO_COMPILE_MODE", "max-autotune")
    model = Model(modelconfigs.config_of_name["b10c384h6nbttflrs-fson-silu"].copy(), 19)
    with pytest.raises(ValueError, match="max-autotune-no-cudagraphs"):
        trainloop_helpers.configure_model_for_compile(model, per_block=True)
    trainloop_helpers.configure_model_for_compile(model, per_block=False)

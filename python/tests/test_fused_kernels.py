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

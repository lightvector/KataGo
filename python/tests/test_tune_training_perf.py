"""
Tests for the pure decision helpers of tune_training_perf.py. CPU only.
"""

import pytest

import tune_training_perf as ttp


def test_stats_and_estimate():
    stats = ttp.Stats()
    # Two blocks: runs of the same config differ by about 1%, and B is about 5% faster than A.
    blocks = [dict(a=[100.0, 101.0], b=[105.0, 106.0]), dict(a=[100.5, 99.5], b=[104.5, 105.5])]
    for b in blocks:
        b["d"] = sum(b["b"]) / sum(b["a"]) - 1.0
        stats.add_block(b)
    assert 0.003 < stats.sigma() < 0.02
    gain, se = ttp.estimate(blocks, stats)
    assert 0.045 < gain < 0.055
    assert se >= stats.sigma() / 2 ** 0.5


def test_robust_sigma_ignores_one_outlier():
    stats = ttp.Stats()
    for a in ([100.0, 100.5], [100.2, 99.9], [100.1, 100.4], [99.8, 100.0]):
        stats.add_block(dict(a=a, b=[101.0, 101.3]))
    quiet = stats.sigma()
    stats.add_block(dict(a=[100.0, 80.0], b=[101.0, 101.2]))  # one disturbed run
    assert stats.sigma() < 2 * quiet


def test_disturbed_block_detection():
    blk = dict(a=[100.0, 80.0], b=[101.0, 100.5])
    assert not ttp.block_disturbed(blk, 0.005, 2)   # too few pairs to judge
    assert ttp.block_disturbed(blk, 0.005, 10)
    assert not ttp.block_disturbed(dict(a=[100.0, 100.4], b=[101.0, 100.5]), 0.005, 10)


def test_priors_cover_candidates():
    for cand in ttp.SETTING_CANDIDATES:
        assert cand["prior"] in ttp.PRIORS


def _args(**kw):
    base = dict(multi_gpus=None, optimizer="aurora", use_amp=True, use_bf16=False)
    base.update(kw)
    return base


def test_setting_applies():
    shapes = dict(attention=[dict(num_heads=12, q_head_dim=32, v_head_dim=32, fused_rope=True, qk_norm=False)],
                  swiglu=[(384, 1152)], flex=True)
    cands = {c["name"]: c for c in ttp.SETTING_CANDIDATES}
    # DDP-only settings need more than one GPU.
    assert not ttp.setting_applies(cands["KATAGO_MUON_GATHER_BF16_UPDATES"], _args(), shapes)
    assert ttp.setting_applies(cands["KATAGO_MUON_GATHER_BF16_UPDATES"], _args(multi_gpus="0,1"), shapes)
    assert not ttp.setting_applies(cands["KATAGO_MUON_GATHER_BF16_UPDATES"], _args(multi_gpus="0,1", optimizer="adam"), shapes)
    # The fused SwiGLU kernel only runs under fp16/bf16 autocast.
    assert ttp.setting_applies(cands["KATAGO_FUSED_SWIGLU_KERNEL"], _args(), shapes)
    assert not ttp.setting_applies(cands["KATAGO_FUSED_SWIGLU_KERNEL"], _args(use_amp=False), shapes)
    # Transformer-only settings do not apply to a convnet.
    conv = dict(attention=[], swiglu=[], flex=False)
    assert not ttp.setting_applies(cands["KATAGO_COMPILE_PER_BLOCK"], _args(), conv)
    assert ttp.setting_applies(cands["TORCHINDUCTOR_MAX_AUTOTUNE_GEMM"], _args(), conv)


def test_setting_candidates_are_known_settings():
    from katago.train import perf_config
    for cand in ttp.SETTING_CANDIDATES:
        assert cand["name"] in perf_config.SETTING_NAMES
        assert set(cand["tiers"]) <= {"quick", "standard", "thorough"}


def test_estimate_uses_noisy_candidates_own_spread():
    stats = ttp.Stats()
    for _ in range(6):
        stats.add_block(dict(a=[100.0, 100.2], b=[100.1, 100.0]))
    quiet = stats.sigma()
    # The candidate's two runs per block differ by about 4%, far more than the pooled noise.
    blocks = [dict(a=[100.0, 100.1], b=[104.0, 100.0]), dict(a=[100.1, 100.0], b=[100.0, 104.2])]
    for b in blocks:
        b["d"] = sum(b["b"]) / sum(b["a"]) - 1.0
    gain, se = ttp.estimate(blocks, stats)
    assert se > 5 * quiet / 2 ** 0.5


def test_only_current_config_outliers_exclude_a_block():
    sigma = 0.002
    erratic_candidate = dict(a=[100.0, 100.1], b=[100.0, 90.0])
    erratic_current = dict(a=[100.0, 90.0], b=[100.0, 100.1])
    assert not ttp.block_disturbed(erratic_candidate, sigma, n_pairs=10)
    assert ttp.block_disturbed(erratic_current, sigma, n_pairs=10)


def test_active_kernel_names():
    shapes = dict(attention=[dict(fused_rope=True)], swiglu=[(384, 1152)], flex=True, packed_tokens=True)
    assert ttp.active_kernel_names({}, shapes) == {"rope_fwd", "rope_bwd", "rope_qkn_bwd", "board_attn_varlen_fwd",
                                                   "board_attn_varlen_bwd", "swiglu_fwd", "swiglu_bwd"}
    unpacked = ttp.active_kernel_names({"KATAGO_PACKED_TOKENS": "0", "KATAGO_ATTENTION_KERNEL": "board"}, shapes)
    assert {"board_attn_fwd", "board_attn_bwd"} <= unpacked and "flex_head_dim_32" not in unpacked
    assert {"flex_head_dim_32", "flex_block_mask"} <= ttp.active_kernel_names({"KATAGO_PACKED_TOKENS": "0"}, shapes)
    persistent = ttp.active_kernel_names({"KATAGO_FUSED_SWIGLU_PERSISTENT": "1"}, shapes)
    assert {"swiglu_persistent_fwd", "swiglu_persistent_bwd"} <= persistent and "swiglu_fwd" not in persistent
    single_graph = ttp.active_kernel_names({"KATAGO_COMPILE_PER_BLOCK": "0"}, shapes)
    assert "rope_fwd" not in single_graph and "board_attn_varlen_fwd" not in single_graph
    assert "swiglu_fwd" not in ttp.active_kernel_names({"KATAGO_FUSED_SWIGLU_KERNEL": "0"}, shapes)

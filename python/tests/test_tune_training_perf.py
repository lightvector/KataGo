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
    assert se == pytest.approx(stats.sigma() / 2 ** 0.5)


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

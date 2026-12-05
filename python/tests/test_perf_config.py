"""
Tests for katago/train/perf_config.py: how a performance config file combines with environment variables and
code defaults. CPU only.
"""

import json

import pytest

from katago.train import perf_config


@pytest.fixture
def config_file(tmp_path, monkeypatch):
    """Write a config file, point KATAGO_PERF_CONFIG at it, and reset the module's cached config around the test."""
    def write(config):
        path = tmp_path / "perf.json"
        path.write_text(json.dumps(config))
        monkeypatch.setenv(perf_config.PERF_CONFIG_ENV, str(path))
        perf_config._loaded = None
        return path
    yield write
    perf_config._loaded = None


def test_no_config_means_environment_or_default(monkeypatch):
    monkeypatch.delenv(perf_config.PERF_CONFIG_ENV, raising=False)
    monkeypatch.delenv("KATAGO_FUSED_SWIGLU_KERNEL", raising=False)
    perf_config._loaded = None
    assert perf_config.get_setting("KATAGO_FUSED_SWIGLU_KERNEL") is None
    assert perf_config.kernel_config("rope_fwd", {"BLOCK_S": 32}) == {"BLOCK_S": 32}
    monkeypatch.setenv("KATAGO_FUSED_SWIGLU_KERNEL", "0")
    assert perf_config.get_setting("KATAGO_FUSED_SWIGLU_KERNEL") == "0"
    perf_config._loaded = None


def test_environment_overrides_config(config_file, monkeypatch):
    monkeypatch.delenv("KATAGO_FUSED_SWIGLU_KERNEL", raising=False)
    monkeypatch.delenv("KATAGO_MUON_NS_BATCH_SIZE", raising=False)
    config_file({"version": 1, "settings": {"KATAGO_FUSED_SWIGLU_KERNEL": "0", "KATAGO_MUON_NS_BATCH_SIZE": "16"}})
    assert perf_config.get_setting("KATAGO_FUSED_SWIGLU_KERNEL") == "0"
    assert perf_config.get_setting("KATAGO_MUON_NS_BATCH_SIZE") == "16"
    assert perf_config.get_setting("KATAGO_FLEX_ATTENTION") is None
    monkeypatch.setenv("KATAGO_FUSED_SWIGLU_KERNEL", "1")
    assert perf_config.get_setting("KATAGO_FUSED_SWIGLU_KERNEL") == "1"


def test_env_flag_reads_config_for_performance_toggles_only(config_file, monkeypatch):
    from katago.train.trainloop_helpers import env_flag
    monkeypatch.delenv("KATAGO_FUSED_SWIGLU_KERNEL", raising=False)
    config_file({"version": 1, "settings": {"KATAGO_FUSED_SWIGLU_KERNEL": "0"}})
    assert env_flag("KATAGO_FUSED_SWIGLU_KERNEL", default=True) is False
    # A flag outside SETTING_NAMES is only read from the environment.
    assert env_flag("KATAGO_MODEL_NORMS_ONLY_AT_PRINT", default=True) is True


def test_kernel_config_replaces_default(config_file):
    config_file({"version": 1, "kernel_configs": {"rope_fwd": {"BLOCK_S": 64, "num_warps": 8, "num_stages": 1}}})
    assert perf_config.kernel_config("rope_fwd", {"BLOCK_S": 32, "num_warps": 4, "num_stages": 2}) == \
        {"BLOCK_S": 64, "num_warps": 8, "num_stages": 1}
    assert perf_config.kernel_config("rope_bwd", {"BLOCK_S": 32}) == {"BLOCK_S": 32}


@pytest.mark.parametrize("config", [
    {"version": 2},
    {"version": 1, "settings": {"KATAGO_NOT_A_SETTING": "1"}},
    {"version": 1, "settings": {"KATAGO_FUSED_SWIGLU_KERNEL": 0}},
    {"version": 1, "kernel_configs": {"not_a_kernel": {}}},
])
def test_invalid_configs_are_rejected(config_file, config):
    config_file(config)
    with pytest.raises(ValueError):
        perf_config.get_setting("KATAGO_FUSED_SWIGLU_KERNEL")


def test_inductor_settings_are_applied(config_file, monkeypatch):
    import torch._inductor.config as inductor_config
    monkeypatch.delenv("TORCHINDUCTOR_MAX_AUTOTUNE_GEMM", raising=False)
    monkeypatch.setattr(inductor_config, "max_autotune_gemm", False)
    config_file({"version": 1, "settings": {"TORCHINDUCTOR_MAX_AUTOTUNE_GEMM": "1"}})
    perf_config.get_setting("KATAGO_FUSED_SWIGLU_KERNEL")
    assert inductor_config.max_autotune_gemm is True


def test_kernel_config_merges_onto_default_and_rejects_unknown_keys(config_file):
    config_file({"version": 1, "kernel_configs": {"rope_fwd": {"BLOCK_S": 64}, "rope_bwd": {"BLOCK_S": 64, "OLD_KEY": 1}}})
    assert perf_config.kernel_config("rope_fwd", {"BLOCK_S": 32, "num_warps": 4}) == {"BLOCK_S": 64, "num_warps": 4}
    with pytest.raises(ValueError, match="OLD_KEY"):
        perf_config.kernel_config("rope_bwd", {"BLOCK_S": 32, "num_warps": 4})

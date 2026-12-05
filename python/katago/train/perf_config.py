"""Per-setup performance configuration for training.

A performance config is a JSON file, normally written by tune_training_perf.py, that chooses performance
toggles and kernel launch configs for one hardware and training setup (GPU model and count, model config,
batch size, optimizer). It is selected with the environment variable KATAGO_PERF_CONFIG=<path>, so DDP worker
processes inherit it. For each toggle, an explicitly set environment variable takes precedence over the
config file, which takes precedence over the code default.

The settings only choose between implementations of the same computation. They change results at
floating point rounding level at most. tune_training_perf.py checks each config against a reference
before writing it.

File format:
  {
    "version": 1,
    "settings": {"KATAGO_FUSED_SWIGLU_KERNEL": "0", "TORCHINDUCTOR_MAX_AUTOTUNE_GEMM": "1", ...},
    "kernel_configs": {"<kernel name>": {<launch parameters>}, ...},
    "tuned_for": {...},
    "measurements": {...}
  }
"settings" values are strings, as they would be in the environment. "kernel_configs" entries replace the
code's default launch parameters for the named kernel (see KERNEL_CONFIG_NAMES). "tuned_for" and
"measurements" are informational: the hardware, software versions and training setup the config was
tuned on, and the tuner's results.
"""

import json
import logging
import os
from typing import Optional

PERF_CONFIG_ENV = "KATAGO_PERF_CONFIG"

# Toggles a config may set. Each is read through get_setting by the code that uses it.
SETTING_NAMES = {
    "KATAGO_FUSED_QKV_PROJ",
    "KATAGO_FUSED_SWIGLU_KERNEL",
    "KATAGO_FUSED_SWIGLU_PERSISTENT",
    "KATAGO_FUSED_ROPE_BACKWARD",
    "KATAGO_FUSED_QK_NORM",
    "KATAGO_FUSED_ROPE_PENALTY_NORMS",
    "KATAGO_FLEX_ATTENTION",
    "KATAGO_FLEX_KERNEL_OPTIONS",
    "KATAGO_ATTENTION_KERNEL",
    "KATAGO_PACKED_TOKENS",
    "KATAGO_COMPILE_MODE",
    "KATAGO_COMPILE_PER_BLOCK",
    "KATAGO_MUON_BATCHED_NS",
    "KATAGO_MUON_NS_BATCH_SIZE",
    "KATAGO_MUON_NS_COMPILE_MODE",
    "KATAGO_MUON_GATHER_BF16_UPDATES",
    "KATAGO_MUON_STACKED_WD",
    "KATAGO_DDP_STATIC_GRAPH",
    "KATAGO_DDP_GRADIENT_AS_BUCKET_VIEW",
    "KATAGO_DDP_BUCKET_CAP_MB",
    "KATAGO_PREFERRED_BLAS",
    "TORCHINDUCTOR_MAX_AUTOTUNE_GEMM",
    "TORCHINDUCTOR_COORDINATE_DESCENT_TUNING",
}

# torch reads its TORCHINDUCTOR_* environment variables once, when torch._inductor.config is imported, so
# config file values for them are applied to torch._inductor.config directly.
_INDUCTOR_SETTINGS = {
    "TORCHINDUCTOR_MAX_AUTOTUNE_GEMM": "max_autotune_gemm",
    "TORCHINDUCTOR_COORDINATE_DESCENT_TUNING": "coordinate_descent_tuning",
}

# Kernels whose launch parameters a config may replace, with the module that reads them.
KERNEL_CONFIG_NAMES = {
    "rope_fwd": "katago/train/fused_rope.py",
    "rope_bwd": "katago/train/fused_rope.py",
    "rope_qkn_bwd": "katago/train/fused_rope.py",
    "swiglu_fwd": "katago/train/fused_swiglu.py",
    "swiglu_bwd": "katago/train/fused_swiglu.py",
    "swiglu_persistent_fwd": "katago/train/fused_swiglu.py",
    "swiglu_persistent_bwd": "katago/train/fused_swiglu.py",
    "flex_head_dim_32": "katago/train/model_pytorch.py",
    "flex_block_mask": "katago/train/model_pytorch.py",
    "board_attn_fwd": "katago/train/board_attention.py",
    "board_attn_bwd": "katago/train/board_attention.py",
    "board_attn_varlen_fwd": "katago/train/board_attention.py",
    "board_attn_varlen_bwd": "katago/train/board_attention.py",
}

_loaded = None


def _load() -> dict:
    global _loaded
    if _loaded is not None:
        return _loaded
    path = os.environ.get(PERF_CONFIG_ENV)
    if not path:
        _loaded = {}
        return _loaded
    with open(path) as f:
        config = json.load(f)
    if config.get("version") != 1:
        raise ValueError(f"{path}: unsupported performance config version {config.get('version')!r}")
    unknown = set(config.get("settings", {})) - SETTING_NAMES
    if unknown:
        raise ValueError(f"{path}: unknown settings {sorted(unknown)}")
    unknown = set(config.get("kernel_configs", {})) - set(KERNEL_CONFIG_NAMES)
    if unknown:
        raise ValueError(f"{path}: unknown kernel configs {sorted(unknown)}")
    for name, value in config.get("settings", {}).items():
        if not isinstance(value, str):
            raise ValueError(f"{path}: setting {name} must be a string, got {value!r}")
    _loaded = config
    _apply_inductor_settings(config)
    return _loaded


def _apply_inductor_settings(config):
    import torch._inductor.config as inductor_config
    for name, attr in _INDUCTOR_SETTINGS.items():
        value = config.get("settings", {}).get(name)
        if value is None or name in os.environ:
            continue
        if value not in ("0", "1"):
            raise ValueError(f"Setting {name} must be '0' or '1', got {value!r}")
        setattr(inductor_config, attr, value == "1")


def get_setting(name: str) -> Optional[str]:
    """The value of toggle `name`: the environment variable if set, else the performance config's value,
    else None (meaning the code default)."""
    assert name in SETTING_NAMES, name
    value = os.environ.get(name)
    if value is not None:
        return value
    return _load().get("settings", {}).get(name)


def kernel_config(name: str, default: dict) -> dict:
    """Launch parameters for kernel `name`: `default` updated with the performance config's entry, if it has one.
    An entry with a parameter the code does not have (from a config written for another code version) is an
    error, since the kernel would otherwise run with a parameter silently ignored."""
    assert name in KERNEL_CONFIG_NAMES, name
    override = _load().get("kernel_configs", {}).get(name)
    if override is None:
        return dict(default)
    unknown = sorted(set(override) - set(default))
    if unknown:
        raise ValueError(f"Performance config {os.environ.get(PERF_CONFIG_ENV)}: kernel config {name!r} has unknown "
                         f"parameters {unknown} (known: {sorted(default)}). Was it written for another version of the "
                         "code? Rerun tune_training_perf.py.")
    return dict(default, **override)


def describe() -> str:
    """One line describing the active performance config, for training logs."""
    config = _load()
    path = os.environ.get(PERF_CONFIG_ENV)
    if not path:
        return "Performance config: none (code defaults)"
    tuned_for = config.get("tuned_for", {})
    return (f"Performance config {path}: tuned for {tuned_for.get('gpu_name', '?')} x{tuned_for.get('num_gpus', '?')}, "
            f"model {tuned_for.get('model_kind', '?')}, batch {tuned_for.get('batch_size', '?')}; "
            f"settings {config.get('settings', {})}; kernel configs {sorted(config.get('kernel_configs', {}))}")


def check_matches_setup(gpu_name: str, num_gpus: int, model_kind: str, batch_size: int):
    """Warn when the active config was tuned for a different setup. It still works, but may be slower than
    the defaults there."""
    tuned_for = _load().get("tuned_for", {})
    if not tuned_for:
        return
    current = {"gpu_name": gpu_name, "num_gpus": num_gpus, "model_kind": model_kind, "batch_size": batch_size}
    # None means unknown here (a resumed run without -model-kind, for example), not a mismatch.
    mismatched = {k: (tuned_for.get(k), v) for k, v in current.items() if v is not None and k in tuned_for and tuned_for[k] != v}
    try:
        import torch
        import triton
        versions = {"torch_version": torch.__version__, "triton_version": triton.__version__}
        mismatched.update({k: (tuned_for.get(k), v) for k, v in versions.items() if k in tuned_for and tuned_for[k] != v})
    except ImportError:
        pass
    if mismatched:
        logging.warning(
            "Performance config was tuned for a different setup (tuned value, current value): "
            + ", ".join(f"{k}: {a!r} vs {b!r}" for k, (a, b) in mismatched.items())
            + ". It may be slower than the defaults here; consider rerunning tune_training_perf.py."
        )

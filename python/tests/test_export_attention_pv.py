"""Exercise the CUDA MMA PV range check through the checkpoint exporter."""
from pathlib import Path
import subprocess
import sys

import pytest
import torch
from torch.optim.swa_utils import AveragedModel

from katago.train import modelconfigs
from katago.train.model_pytorch import Model, TransformerAttentionBlock


def make_model(tile_bound, q_dim=32, v_dim=32):
    config = dict(modelconfigs.config_of_name["b7c96h3tfrs"], trunk_num_channels=64,
                  transformer_heads=4, transformer_kv_heads=2,
                  attention_query_head_dim=q_dim, attention_value_head_dim=v_dim)
    config["block_kind"] = config["block_kind"][:1]
    model = Model(config, pos_len=19)
    model.initialize()
    block, = (b for b in model.modules() if isinstance(b, TransformerAttentionBlock))
    with torch.no_grad():
        block.q_proj.weight.zero_()
        block.k_proj.weight.zero_()
        block.norm1.weight.fill_(1.0)
        # An unused channel's large gamma must not inflate the bound. The last V row,
        # in the second KV head, has a weighted norm of 5 * scale from a 3-4-5 triangle.
        block.norm1.weight[:3] = torch.tensor([1000.0, -2.0, 0.5])
        block.v_proj.weight.zero_()
        scale = tile_bound / (64 * 8 * 5)
        block.v_proj.weight[-1, 1] = 1.5 * scale
        block.v_proj.weight[-1, 2] = 8.0 * scale
    return model


def run_export(tmp_path, model, *flags, swa=None):
    checkpoint = {"config": model.config, "model": model.state_dict()}
    if swa is not None:
        checkpoint["swa_model"] = AveragedModel(swa).state_dict()
    torch.save(checkpoint, tmp_path / "checkpoint.ckpt")
    exporter = Path(__file__).resolve().parents[1] / "export_model_pytorch.py"
    result = subprocess.run(
        [sys.executable, str(exporter), "-checkpoint", str(tmp_path / "checkpoint.ckpt"),
         "-export-dir", str(tmp_path), "-model-name", "pv-test", "-filename-prefix", "net", *flags],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False,
    )
    output = tmp_path / "net.bin"
    if result.returncode == 0:
        with output.open("rb") as f:
            assert f.readline() == b"pv-test\n"
    else:
        assert not output.exists()
    return result


@pytest.mark.parametrize("dim,bound,accept", [(32, 60000, True), (64, 60001, False)])
def test_pv_boundary(tmp_path, dim, bound, accept):
    result = run_export(tmp_path, make_model(bound, dim, dim))
    assert (result.returncode == 0) == accept, result.stdout
    assert f"attn1={bound}" in result.stdout


def test_qk_override_does_not_bypass_pv_check(tmp_path):
    result = run_export(tmp_path, make_model(131072), "-ignore-attn-logit-bound")
    assert result.returncode != 0 and "exceeds the PV tile limit" in result.stdout, result.stdout


def test_explicit_pv_override(tmp_path):
    result = run_export(tmp_path, make_model(131072), "-ignore-attn-pv-bound")
    assert result.returncode == 0 and "WARNING (-ignore-attn-pv-bound)" in result.stdout, result.stdout


def test_pv_override_does_not_bypass_qk_check(tmp_path):
    model = make_model(60000)
    block, = (b for b in model.modules() if isinstance(b, TransformerAttentionBlock))
    with torch.no_grad():
        block.q_proj.weight[0, 0] = block.k_proj.weight[0, 0] = 1.0
    result = run_export(tmp_path, model, "-ignore-attn-pv-bound")
    assert result.returncode != 0 and "exceeding the export limit 7500" in result.stdout, result.stdout


@pytest.mark.parametrize("bad", [float("inf"), float("nan")])
def test_nonfinite_pv_bound(tmp_path, bad):
    result = run_export(tmp_path, make_model(bad), "-ignore-attn-pv-bound")
    assert result.returncode != 0 and "Nonfinite PV tile bound" in result.stdout, result.stdout


@pytest.mark.parametrize("q_dim,v_dim", [(32, 16), (16, 16)])
def test_non_mma_shape(tmp_path, q_dim, v_dim):
    result = run_export(tmp_path, make_model(131072, q_dim, v_dim))
    assert result.returncode == 0, result.stdout


@pytest.mark.parametrize("base,swa,accept", [(131072, 60000, True), (60000, 131072, False)])
def test_pv_uses_selected_swa_weights(tmp_path, base, swa, accept):
    result = run_export(tmp_path, make_model(base), "-use-swa", swa=make_model(swa))
    assert (result.returncode == 0) == accept, result.stdout
    assert f"attn1={swa}" in result.stdout

"""Run with KATAGO_EXE=/path/to/eigen/katago pytest python/tests/test_writetrainingdata.py."""

import os
from pathlib import Path
import subprocess

import numpy as np
import pytest


@pytest.fixture
def convert(tmp_path):
    engine = os.environ.get("KATAGO_EXE")
    if not engine:
        pytest.skip("Set KATAGO_EXE to an Eigen build with libzip")
    root = Path(__file__).resolve().parents[2]
    model = root / "cpp/tests/models/g170-b6c96-s175395328-d26788732.bin.gz"
    sgf = root / "python/testdata/near_end_aga.sgf"
    config = tmp_path / "training.cfg"
    config.write_text(
        "dataBoardLen = 9\nallowedBoardSizes = 9-9\nmaxApproxRowsPerTrainFile = 160\n"
        "nnMaxBatchSize = 8\nnnCacheSizePowerOfTwo = 10\nnnRandomize = false\n"
    )
    users = tmp_path / "empty.txt"
    users.touch()

    def run(visits):
        return subprocess.run(
            [engine, "writetrainingdata", "-model", model, "-config", config,
             "-what-data-source", "ogs", "-sgfdir", sgf, "-output-dir", tmp_path / "data",
             "-no-train-users-file", users, "-no-game-users-file", users, "-is-bot-users-file", users,
             "-max-visits", str(visits)],
            capture_output=True, text=True, timeout=120,
        )

    return run


@pytest.mark.parametrize("visits", [1, 2])
def test_cleanup_policy_targets(convert, tmp_path, visits):
    result = convert(visits)
    assert result.returncode == 0, result.stdout + result.stderr
    archive, = (tmp_path / "data").glob("*.npz")
    # Require actual cleanup rows beyond the SGF, not just a successful conversion.
    sgf_moves = 70
    with np.load(archive) as data:
        targets = data["globalTargetsNC"][sgf_moves:]
        policy = data["policyTargetsNCMove"][sgf_moves:, 0, :]
        assert len(policy) == len(targets) > 0
        assert np.all(targets[:, 26] == 1)  # Current-move policy has training weight.
        assert np.all(policy.sum(axis=1) > 0)


def test_reject_zero_visits(convert):
    result = convert(0)
    assert result.returncode == 1
    assert "max-visits" in result.stderr and "at least 1" in result.stderr

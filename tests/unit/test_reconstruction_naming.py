"""Tests for human-readable reconstruction filenames."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from et_dflow.infrastructure.utils.reconstruction_naming import (
    build_reconstruction_stem,
    key_algorithm_params,
    resolve_marker,
    resolve_sample_name,
    write_descriptive_reconstruction_aliases,
)


def test_resolve_marker_prefers_sample_tag_then_angle():
    assert resolve_marker({"sample_tag": "S5"}) == "S5"
    assert resolve_marker({"dataset_id": "ceo2_s5_v1"}) == "S5"
    assert resolve_marker({"tilt_range": [-70.0, 70.0]}) == "a70"
    assert resolve_marker({"variant": "aligned_model_sm60"}) == "a60"


def test_build_stem_vesicle_tvm():
    stem = build_reconstruction_stem(
        dataset_key="resire_vesicle",
        algorithm="tvm",
        dataset_metadata={
            "variant": "resire_vesicle",
            "tilt_range": [-70.0, 70.0],
            "gt_shape": [64, 64, 64],
        },
        algorithm_config={"tvm_niter": 80, "tvm_tviter": 25, "tvm_alpha": 0.005},
        volume_shape=(64, 64, 64),
    )
    assert stem.startswith("resire_vesicle_a70_64x64x64_tvm_")
    assert "n80" in stem
    assert "tv25" in stem


def test_key_params_wucon_and_ddw():
    assert "mid50" in key_algorithm_params(
        "wucon", {"wucon_n_epochs_mid": 50, "wucon_n_epochs_all": 20, "wucon_recon_subset": False}
    )
    assert "full" in key_algorithm_params(
        "wucon", {"wucon_n_epochs_mid": 50, "wucon_n_epochs_all": 20, "wucon_recon_subset": False}
    )
    assert "ep200" in key_algorithm_params("deepdewedge", {"ddw_num_epochs": 200})


def test_write_aliases_copies_only_tif(tmp_path: Path):
    alg_dir = tmp_path / "data" / "resire_vesicle" / "wbp"
    alg_dir.mkdir(parents=True)
    # Shape comes from metadata gt_shape / tif when npy is paused.
    (alg_dir / "reconstruction.hspy").write_bytes(b"hspy-bytes")
    (alg_dir / "reconstruction.tif").write_bytes(b"tif-bytes")
    (alg_dir / "execution_metadata.json").write_text(
        json.dumps(
            {
                "algorithm": "wbp",
                "dataset_key": "resire_vesicle",
                "dataset_metadata": {
                    "variant": "resire_vesicle",
                    "tilt_range": [-70, 70],
                    "gt_shape": [64, 64, 64],
                },
                "config": {"filter_type": "ramp", "filter_cutoff": 1.0, "Nrecon": 64},
            }
        ),
        encoding="utf-8",
    )
    stem = write_descriptive_reconstruction_aliases(alg_dir)
    assert stem is not None
    assert "resire_vesicle_a70_64x64x64_wbp" in stem
    assert (alg_dir / f"{stem}.tif").is_file()
    assert not (alg_dir / f"{stem}.npy").exists()
    assert not (alg_dir / f"{stem}.hspy").exists()
    assert (alg_dir / "reconstruction.tif").is_file()
    assert (alg_dir / "reconstruction.hspy").is_file()
    assert not (alg_dir / "reconstruction.npy").exists()


def test_resolve_sample_name_strips_v1():
    assert resolve_sample_name("x", {"dataset_id": "resire_vesicle_v1"}) == "resire_vesicle"

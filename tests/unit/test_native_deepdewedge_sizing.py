"""Unit tests for DeepDeWedge subtomo sizing helpers (no hyperspy/ddw required)."""

from __future__ import annotations

import math

from et_dflow.infrastructure.algorithms.native_deepdewedge import (
    _ddw_enlarged_subtomo_size,
    _extract_larger_subtomos_for_volume,
    _subtomo_grid_count,
    _subtomo_size_for_volume,
)


def test_enlarged_subtomo_size_matches_ddw_sqrt2_even_ceil():
    # Official enlarge path: ceil_even(sqrt(2) * 64) == 92
    assert _ddw_enlarged_subtomo_size(64) == 92
    assert _ddw_enlarged_subtomo_size(96) == int(
        math.ceil((math.sqrt(2) * 96) / 2.0) * 2
    )


def test_vesicle_64_clamps_and_disables_enlarge():
    shape = (64, 64, 64)
    size = _subtomo_size_for_volume(shape, {})
    assert size == 64
    assert _extract_larger_subtomos_for_volume(shape, size, {}) is False
    assert _subtomo_grid_count(shape, size, size) == 1


def test_sm70_keeps_enlarge_for_default_96():
    shape = (512, 512, 512)
    size = _subtomo_size_for_volume(shape, {})
    assert size == 96
    assert _ddw_enlarged_subtomo_size(size) <= 512
    assert _extract_larger_subtomos_for_volume(shape, size, {}) is True


def test_extract_larger_override():
    shape = (64, 64, 64)
    assert (
        _extract_larger_subtomos_for_volume(
            shape, 64, {"ddw_extract_larger_subtomos_for_rotating": True}
        )
        is True
    )


def test_auto_stride_caps_subtomo_count_on_1024():
    from pathlib import Path

    from et_dflow.infrastructure.algorithms.native_deepdewedge import (
        _build_ddw_config_dict,
    )

    cfg = _build_ddw_config_dict(
        project_dir=Path("/tmp/ddw_proj"),
        tomo0=Path("/tmp/t0.mrc"),
        tomo1=Path("/tmp/t1.mrc"),
        mask_path=Path("/tmp/mask.mrc"),
        mw_angle=40,
        subtomo_size=64,
        num_epochs=10,
        standardize=False,
        volume_shape=(1024, 1024, 1024),
        config={},
    )
    strides = cfg["prepare_data"]["subtomo_extraction_strides"]
    assert strides[0] == strides[1] == strides[2]
    n = _subtomo_grid_count((1024, 1024, 1024), 64, strides[0])
    assert n <= 2048
    # Default ~43 stride would yield ≫10k cubes; auto-stride must raise it.
    assert strides[0] > max(8, round(64 * 2 / 3))


def test_parse_fitting_loss_from_ckpt_name():
    from pathlib import Path

    from et_dflow.infrastructure.algorithms.native_deepdewedge import (
        _parse_loss_from_ckpt_name,
    )

    p = Path("epoch=12-fitting_loss=0.00075.ckpt")
    assert _parse_loss_from_ckpt_name(p) == 0.00075
    assert _parse_loss_from_ckpt_name(Path("epoch=3-val_loss=1.2.ckpt")) == 1.2

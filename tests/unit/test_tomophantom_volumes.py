"""Voxel formulas for the TomoPhantom NumPy port (phi = 0)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "generate_tomophantom_volumes.py"
_spec = importlib.util.spec_from_file_location("generate_tomophantom_volumes", _SCRIPT)
assert _spec and _spec.loader
gen = importlib.util.module_from_spec(_spec)
sys.modules["generate_tomophantom_volumes"] = gen
_spec.loader.exec_module(gen)


def _at_origin(kind: str, n: int = 32, **axes: float) -> np.ndarray:
    obj = {
        "Obj": kind,
        "C0": 1.0,
        "x0": 0.0,
        "y0": 0.0,
        "z0": 0.0,
        "a": axes.get("a", 0.5),
        "b": axes.get("b", 0.5),
        "c": axes.get("c", 0.5),
        "phi1": 0.0,
    }
    return gen.rasterize([obj], n)


def test_ellipsoid_is_one_inside_and_zero_outside():
    volume = _at_origin("ellipsoid")
    # N=32, index 16 sits on the origin: x = -1 + 16 * (2/32) = 0.
    assert volume[16, 16, 16] == np.float32(1.0)
    assert volume[0, 16, 16] == np.float32(0.0)


def test_paraboloid_and_gaussian_peak_at_the_centre():
    para = _at_origin("paraboloid")
    gauss = _at_origin("gaussian")
    assert para[16, 16, 16] == np.float32(1.0)
    assert para[0, 16, 16] == np.float32(0.0)
    assert gauss[16, 16, 16] == np.float32(1.0)
    # Far outside the cutoff the gaussian contribution is dropped.
    assert gauss[0, 0, 0] == np.float32(0.0)


def test_cylinder_is_limited_along_z():
    volume = _at_origin("elliptical_cylinder", a=0.2, b=0.2, c=0.5)
    assert volume[16, 16, 16] == np.float32(1.0)
    # k=0 -> z=-1, outside |z| < 0.5, even though x=y=0 is inside the cross-section.
    assert volume[0, 16, 16] == np.float32(0.0)


def test_coreshell_adds_intensities():
    objects = [
        {"Obj": "ellipsoid", "C0": 0.5, "x0": 0, "y0": 0, "z0": 0, "a": 0.6, "b": 0.6, "c": 0.6, "phi1": 0},
        {"Obj": "ellipsoid", "C0": 0.5, "x0": 0, "y0": 0, "z0": 0, "a": 0.3, "b": 0.3, "c": 0.3, "phi1": 0},
    ]
    volume = gen.rasterize(objects, 32)
    assert volume[16, 16, 16] == np.float32(1.0)
    # Index 22 -> x = -1 + 22 * (2/32) = 0.375, inside the outer radius and outside the core.
    assert volume[16, 16, 22] == np.float32(0.5)


def test_sparse_grids_match_sm70():
    import importlib.util

    script = Path(__file__).resolve().parents[2] / "scripts" / "project_tomophantom_datasets.py"
    spec = importlib.util.spec_from_file_location("project_tomophantom_datasets", script)
    assert spec and spec.loader
    proj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(proj)

    angles = proj.full_angles()
    step2 = angles[proj.sparse_indices(angles, 70, 2)]
    step4 = angles[proj.sparse_indices(angles, 70, 4)]
    assert step2[0] == -70 and step2[-1] == 70 and step2.size == 71
    assert np.all(np.diff(step2) == 2)
    assert step4[0] == -70 and step4[-1] == 70 and step4.size == 36
    assert np.all(np.diff(step4) == 4)


def test_zero_degree_projection_sums_along_z_and_ninety_follows_wbp():
    import importlib.util

    script = Path(__file__).resolve().parents[2] / "scripts" / "project_tomophantom_datasets.py"
    spec = importlib.util.spec_from_file_location("project_tomophantom_datasets", script)
    assert spec and spec.loader
    proj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(proj)

    n = 16
    volume = np.zeros((n, n, n), dtype=np.float32)
    iz, iy, ix = n // 2 + 3, n // 2, n // 2 + 2
    volume[iz, iy, ix] = 1.0
    stack = proj.project_volume(volume, np.array([0.0, 90.0]))
    assert stack.shape == (2, n, n)
    assert stack[0, iy, ix] == np.float32(1.0)
    assert float(stack[0].sum()) == 1.0
    # t = -z at 90°, so the detector index is centre - 3.
    assert stack[1, iy, n // 2 - 3] == np.float32(1.0)


def test_foam_placement_is_seed_stable_and_non_overlapping():
    first = gen.place_foam(3601, "ellipsoid", n_objects=30, attempts=200)
    second = gen.place_foam(3601, "ellipsoid", n_objects=30, attempts=200)
    assert first == second
    # Object 0 is the upstream radius-1e-4 speck with z left at 0.
    assert first[0]["a"] == np.float32(0.0001)
    assert first[0]["z0"] == 0.0
    real = [obj for obj in first[1:] if obj["a"] > 0.001]
    for i, left in enumerate(real):
        for right in real[i + 1 :]:
            dist = np.sqrt(
                (left["x0"] - right["x0"]) ** 2
                + (left["y0"] - right["y0"]) ** 2
                + (left["z0"] - right["z0"]) ** 2
            )
            assert dist + 1e-5 >= left["a"] + right["a"]

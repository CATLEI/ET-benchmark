"""Generate six TomoPhantom ground-truth volumes (catalog rows 36–41).

Voxel values follow ``Core/TomoP3DModel_core.c`` for phi = 0:
ellipsoid, paraboloid, gaussian, and elliptical_cylinder.
Coordinates are the TomoPhantom grid on [-1, 1):

    x_i = -1 + i * (2 / N)

Foam placement follows ``tomophantom/generator.py`` ``foam3D`` and the
official demo ``Demos/RandomPhantoms/RandPhantGen.py`` (256^3, 300 objects,
centres in [-0.9, 0.9], C0 in [0.01, 1], radii in [0.01, 0.25], 2000
attempts). That function leaves object 0 as a radius-1e-4 speck at z = 0;
this script keeps that behaviour so a later C-library run with the same
NumPy seed matches.

No tilt series are written. Intensities add (``+=``), as in the C core.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

N = 256
FOAM_OBJECTS = 300
FOAM_ATTEMPTS = 2000
# exp(-4 ln2 * T) is ~1e-11 at T=9, below float32 noise on these volumes.
GAUSSIAN_T_CUT = np.float32(9.0)
C1 = np.float32(-4.0) * np.log(np.float32(2.0))

REPO = Path(__file__).resolve().parents[1]
OUT_ROOT = REPO / "data" / "datasets" / "simulated"

# Distinct seeds. foam3D draws from the global np.random stream.
FOAM_SPECS = (
    {
        "dataset_id": "tomophantom_foam_ellipsoid_v1",
        "name": "TomoPhantom foam (ellipsoid)",
        "kind": "ellipsoid",
        "seed": 3601,
    },
    {
        "dataset_id": "tomophantom_foam_paraboloid_v1",
        "name": "TomoPhantom foam (paraboloid)",
        "kind": "paraboloid",
        "seed": 3701,
    },
    {
        "dataset_id": "tomophantom_foam_gaussian_v1",
        "name": "TomoPhantom foam (gaussian)",
        "kind": "gaussian",
        "seed": 3801,
    },
)

GEOM_SPECS = (
    {
        "dataset_id": "tomophantom_sphere_v1",
        "name": "TomoPhantom sphere",
        "objects": [
            {
                "Obj": "ellipsoid",
                "C0": 1.0,
                "x0": 0.0,
                "y0": 0.0,
                "z0": 0.0,
                "a": 0.5,
                "b": 0.5,
                "c": 0.5,
                "phi1": 0.0,
            }
        ],
        "note": "One ellipsoid with a = b = c = 0.5, centred at the origin.",
    },
    {
        "dataset_id": "tomophantom_coreshell_v1",
        "name": "TomoPhantom core-shell",
        "objects": [
            {
                "Obj": "ellipsoid",
                "C0": 0.5,
                "x0": 0.0,
                "y0": 0.0,
                "z0": 0.0,
                "a": 0.6,
                "b": 0.6,
                "c": 0.6,
                "phi1": 0.0,
            },
            {
                "Obj": "ellipsoid",
                "C0": 0.5,
                "x0": 0.0,
                "y0": 0.0,
                "z0": 0.0,
                "a": 0.3,
                "b": 0.3,
                "c": 0.3,
                "phi1": 0.0,
            },
        ],
        "note": (
            "Two concentric ellipsoids. The C core adds intensities, so the "
            "shell is 0.5 and the core is 0.5 + 0.5 = 1.0."
        ),
    },
    {
        "dataset_id": "tomophantom_rod_v1",
        "name": "TomoPhantom rod",
        "objects": [
            {
                "Obj": "elliptical_cylinder",
                "C0": 1.0,
                "x0": 0.0,
                "y0": 0.0,
                "z0": 0.0,
                "a": 0.15,
                "b": 0.15,
                "c": 0.75,
                "phi1": 0.0,
            }
        ],
        "note": (
            "One elliptical cylinder along z. Cross-section radii a = b = 0.15; "
            "half-length c = 0.75 (|z - z0| < c). phi = 0."
        ),
    },
)


def _coords(n: int) -> np.ndarray:
    step = np.float32(2.0) / np.float32(n)
    return np.float32(-1.0) + np.arange(n, dtype=np.float32) * step


def _window(center: float, radius: float, coords: np.ndarray) -> tuple[int, int]:
    """Voxel window that covers |coord - center| <= radius."""
    inside = np.abs(coords - np.float32(center)) <= np.float32(radius) + np.float32(1e-6)
    idx = np.flatnonzero(inside)
    if idx.size == 0:
        return 0, 0
    return int(idx[0]), int(idx[-1]) + 1


def add_object(volume: np.ndarray, obj: dict, *, gaussian_t_cut: float = GAUSSIAN_T_CUT) -> None:
    """Add one phi=0 TomoPhantom object into ``volume`` (axis order z, y, x)."""
    kind = obj["Obj"]
    c0 = np.float32(obj["C0"])
    x0 = float(obj["x0"])
    y0 = float(obj["y0"])
    z0 = float(obj["z0"])
    a = float(obj["a"])
    b = float(obj["b"])
    c = float(obj["c"])
    if a <= 0.0 or b <= 0.0 or c <= 0.0:
        raise ValueError(f"non-positive axis in {obj}")

    n = volume.shape[0]
    coords = _coords(n)
    if kind == "gaussian":
        scale = float(np.sqrt(np.float32(gaussian_t_cut)))
        rx, ry, rz = a * scale, b * scale, c * scale
    else:
        rx, ry, rz = a, b, c
    i0, i1 = _window(x0, rx, coords)
    j0, j1 = _window(y0, ry, coords)
    k0, k1 = _window(z0, rz, coords)
    if i0 >= i1 or j0 >= j1 or k0 >= k1:
        return

    xs = coords[i0:i1] - np.float32(x0)
    ys = coords[j0:j1] - np.float32(y0)
    zs = coords[k0:k1] - np.float32(z0)
    xx = xs[None, None, :]
    yy = ys[None, :, None]
    zz = zs[:, None, None]
    a2 = np.float32(1.0 / (a * a))
    b2 = np.float32(1.0 / (b * b))
    c2 = np.float32(1.0 / (c * c))

    slab = volume[k0:k1, j0:j1, i0:i1]
    if kind == "elliptical_cylinder":
        t_xy = a2 * xx * xx + b2 * yy * yy
        add = np.where((np.abs(zz) < np.float32(c)) & (t_xy <= np.float32(1.0)), c0, np.float32(0.0))
    else:
        t = a2 * xx * xx + b2 * yy * yy + c2 * zz * zz
        if kind == "ellipsoid":
            add = np.where(t <= np.float32(1.0), c0, np.float32(0.0))
        elif kind == "paraboloid":
            add = np.where(t <= np.float32(1.0), c0 * (np.float32(1.0) - t), np.float32(0.0))
        elif kind == "gaussian":
            add = np.where(
                t <= np.float32(gaussian_t_cut),
                c0 * np.exp(C1 * t),
                np.float32(0.0),
            )
        else:
            raise ValueError(f"unsupported object type {kind}")
    slab += add.astype(np.float32, copy=False)


def rasterize(objects: list[dict], n: int = N) -> np.ndarray:
    volume = np.zeros((n, n, n), dtype=np.float32)
    for obj in objects:
        add_object(volume, obj)
    return volume


def place_foam(
    seed: int,
    kind: str,
    *,
    n_objects: int = FOAM_OBJECTS,
    attempts: int = FOAM_ATTEMPTS,
) -> list[dict]:
    """Non-overlapping foam, same control flow as ``generator.foam3D``."""
    if kind not in {"ellipsoid", "paraboloid", "gaussian"}:
        raise ValueError(kind)
    x0min, x0max = -0.9, 0.9
    y0min, y0max = -0.9, 0.9
    z0min, z0max = -0.9, 0.9
    c0min, c0max = 0.01, 1.0
    ab_min, ab_max = 0.01, 0.25

    state = np.random.get_state()
    np.random.seed(seed)
    try:
        x0s = np.float32(np.zeros(n_objects))
        y0s = np.float32(np.zeros(n_objects))
        z0s = np.float32(np.zeros(n_objects))
        ab = np.float32(np.zeros(n_objects))
        c0s = np.float32(np.zeros(n_objects))
        for i in range(n_objects):
            x0 = float(np.random.uniform(x0min, x0max))
            y0 = float(np.random.uniform(y0min, y0max))
            z0 = float(np.random.uniform(z0min, z0max))
            c0 = float(np.random.uniform(c0min, c0max))
            radius = float(np.random.uniform(ab_min, ab_max))
            if i > 0:
                breakj = False
                for _attempt in range(attempts):
                    if breakj:
                        x0 = float(np.random.uniform(x0min, x0max))
                        y0 = float(np.random.uniform(y0min, y0max))
                        z0 = float(np.random.uniform(z0min, z0max))
                        c0 = float(np.random.uniform(c0min, c0max))
                        radius = float(np.random.uniform(ab_min, ab_max))
                        breakj = False
                    else:
                        for prev in range(i):
                            dist = math.sqrt(
                                (float(x0s[prev]) - x0) ** 2
                                + (float(y0s[prev]) - y0) ** 2
                                + (float(z0s[prev]) - z0) ** 2
                            )
                            outside = (
                                (abs(x0) + radius) ** 2
                                + (abs(y0) + radius) ** 2
                                + (abs(z0) + radius) ** 2
                                > 1.0
                            )
                            if dist < (radius + float(ab[prev])) or outside:
                                breakj = True
                                break
                        if not breakj:
                            x0s[i] = x0
                            y0s[i] = y0
                            z0s[i] = z0
                            ab[i] = radius
                            c0s[i] = c0
                            break
            if float(ab[i]) == 0.0:
                # Matches generator.py: the first object, and any object that
                # never finds a free site, is stored without Z0 (stays 0).
                x0s[i] = x0
                y0s[i] = y0
                ab[i] = np.float32(0.0001)
                c0s[i] = c0
    finally:
        np.random.set_state(state)

    objects = []
    for i in range(n_objects):
        objects.append(
            {
                "Obj": kind,
                "C0": float(c0s[i]),
                "x0": float(x0s[i]),
                "y0": float(y0s[i]),
                "z0": float(z0s[i]),
                "a": float(ab[i]),
                "b": float(ab[i]),
                "c": float(ab[i]),
                "phi1": 0.0,
            }
        )
    return objects


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _save_slice(path: Path, slab: np.ndarray) -> None:
    lo, hi = np.percentile(slab, [1.0, 99.5])
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo, hi = float(slab.min()), float(max(slab.max(), lo) + 1.0)
    img = np.clip((slab - lo) / (hi - lo), 0.0, 1.0)
    png = (img * 255.0).astype(np.uint8)
    from PIL import Image

    Image.fromarray(png, mode="L").save(path)


def _save_previews(folder: Path, volume: np.ndarray) -> None:
    mid = volume.shape[0] // 2
    # z = 0 plane, and the y = 0 plane (shows the rod's long axis).
    _save_slice(folder / "preview_midplane.png", volume[mid])
    _save_slice(folder / "preview_side.png", volume[:, mid, :])


def _write_metadata(folder: Path, meta: dict, volume_path: Path) -> None:
    rel = volume_path.relative_to(REPO).as_posix()
    size_mb = volume_path.stat().st_size / (1024 * 1024)
    lines = [
        f"dataset_id: {meta['dataset_id']}",
        f"name: {json.dumps(meta['name'], ensure_ascii=False)}",
        "version: '1.0'",
        "type: simulated",
        "has_ground_truth: true",
        "projections_generated: false",
        "created_date: '2026-12-05'",
        "source: TomoPhantom (Kazantsev et al., SoftwareX 2018)",
        "citation: 'Kazantsev et al., SoftwareX 8, 1–8 (2018), doi:10.1016/j.softx.2018.05.003'",
        "generator: scripts/generate_tomophantom_volumes.py",
        "voxel_formula: Core/TomoP3DModel_core.c (phi = 0, intensities add)",
        "axis_order: [z, y, x]",
        "coordinate_range: '[-1, 1) with x_i = -1 + i * 2/N'",
        f"grid: [{meta['grid']}, {meta['grid']}, {meta['grid']}]",
        f"n_objects: {meta['n_objects']}",
        f"n_objects_radius_gt_0.001: {meta['n_real']}",
        f"seed: {meta['seed'] if meta['seed'] is not None else 'null'}",
        f"vmin: {meta['vmin']:.8g}",
        f"vmax: {meta['vmax']:.8g}",
        f"fraction_above_1e-4: {meta['fraction']:.8g}",
        "notes: >",
    ]
    for paragraph in meta["notes"].split("\n"):
        lines.append(f"  {paragraph}")
    lines.extend(
        [
            "data_files:",
            "  ground_truth:",
            "    available: true",
            f"    path: {rel}",
            "    format: npy",
            "    dtype: float32",
            f"    shape: [{meta['grid']}, {meta['grid']}, {meta['grid']}]",
            f"    size_mb: {size_mb:.3f}",
            f"    sha256: {_sha256(volume_path)}",
            "  tilt_series:",
            "    available: false",
        ]
    )
    (folder / "metadata.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _store(dataset_id: str, name: str, objects: list[dict], notes: str, seed: int | None) -> dict:
    folder = OUT_ROOT / dataset_id
    gt = folder / "ground_truth"
    gt.mkdir(parents=True, exist_ok=True)
    volume = rasterize(objects, N)
    volume_path = gt / "volume.npy"
    np.save(volume_path, volume)
    (folder / "objects.json").write_text(json.dumps(objects, indent=2) + "\n", encoding="utf-8")
    _save_previews(folder, volume)
    real = sum(1 for obj in objects if obj["a"] > 0.001)
    meta = {
        "dataset_id": dataset_id,
        "name": name,
        "grid": N,
        "n_objects": len(objects),
        "n_real": real,
        "seed": seed,
        "vmin": float(volume.min()),
        "vmax": float(volume.max()),
        "fraction": float(np.mean(volume > np.float32(1e-4))),
        "notes": notes,
    }
    _write_metadata(folder, meta, volume_path)
    print(
        f"{dataset_id}: shape={volume.shape} min={meta['vmin']:.4g} "
        f"max={meta['vmax']:.4g} frac>1e-4={meta['fraction']:.4f} real={real}"
    )
    return meta


def main() -> None:
    foam_note = (
        "foam3D placement from RandPhantGen.py: 256^3, 300 objects, "
        "centres [-0.9, 0.9], C0 [0.01, 1], radius [0.01, 0.25], "
        "non-overlapping, 2000 attempts. No porosity target. "
        "Object 0 is the upstream speck (radius 1e-4, z0 left at 0). "
        "Tilt series were not generated."
    )
    for spec in FOAM_SPECS:
        objects = place_foam(spec["seed"], spec["kind"])
        _store(spec["dataset_id"], spec["name"], objects, foam_note, spec["seed"])
    for spec in GEOM_SPECS:
        note = spec["note"] + " Tilt series were not generated."
        _store(spec["dataset_id"], spec["name"], spec["objects"], note, None)


if __name__ == "__main__":
    main()

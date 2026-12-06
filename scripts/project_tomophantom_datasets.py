"""Forward-project the six TomoPhantom volumes into tilt-series datasets.

Geometry is the adjoint of ``WBPAlgorithm`` (tilt about y, detector along x):

    t = x * cos(θ) - z * sin(θ)

with linear splatting onto detector bins centred at ``N // 2``. Angle 0 sums
along z. The stored ground truth is transposed to ``(y, z, x)``, which is the
array WBP returns for a stack shaped ``(n_angles, y, x)``.

Each phantom is projected once at 1° from −80° to +80° (161 frames). The
±70°, ±60°, ±50°, and ±40° datasets keep the frames with ``|θ|`` inside
that limit, matching the aligned-model SM_80…SM_40 conditions. The ±70°
stack is also subsampled at 2° (71 frames) and 4° (36 frames), matching
``aligned_model_sm70_step2_v1`` and ``aligned_model_sm70_step4_v1``.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
SIM = REPO / "data" / "datasets" / "simulated"
SITE_SAMPLES = REPO / "docs" / "benchmark-site" / "assets" / "samples"

LIMITS = (80, 70, 60, 50, 40)
FULL_LIMIT = 80
# Sparse-view axis, same as SM_70.
SPARSE = ((70, 2), (70, 4))

PHANTOMS = (
    {
        "source": "tomophantom_foam_ellipsoid_v1",
        "stem": "tomophantom_foam_ellipsoid",
        "title": "TomoPhantom ellipsoid foam",
        "preview": "preview_midplane.png",
        "site_preview": "tomophantom_foam_ellipsoid.png",
    },
    {
        "source": "tomophantom_foam_paraboloid_v1",
        "stem": "tomophantom_foam_paraboloid",
        "title": "TomoPhantom paraboloid foam",
        "preview": "preview_midplane.png",
        "site_preview": "tomophantom_foam_paraboloid.png",
    },
    {
        "source": "tomophantom_foam_gaussian_v1",
        "stem": "tomophantom_foam_gaussian",
        "title": "TomoPhantom gaussian foam",
        "preview": "preview_midplane.png",
        "site_preview": "tomophantom_foam_gaussian.png",
    },
    {
        "source": "tomophantom_sphere_v1",
        "stem": "tomophantom_sphere",
        "title": "TomoPhantom sphere",
        "preview": "preview_midplane.png",
        "site_preview": "tomophantom_sphere.png",
    },
    {
        "source": "tomophantom_coreshell_v1",
        "stem": "tomophantom_coreshell",
        "title": "TomoPhantom core-shell",
        "preview": "preview_midplane.png",
        "site_preview": "tomophantom_coreshell.png",
    },
    {
        "source": "tomophantom_rod_v1",
        "stem": "tomophantom_rod",
        "title": "TomoPhantom rod",
        "preview": "preview_side.png",
        "site_preview": "tomophantom_rod.png",
    },
)


def project_volume(volume_zyx: np.ndarray, angles_deg: np.ndarray) -> np.ndarray:
    """Parallel projections, shape ``(n_angles, y, x)``."""
    volume = np.asarray(volume_zyx, dtype=np.float64)
    if volume.ndim != 3:
        raise ValueError(f"expected (z, y, x), got {volume.shape}")
    nz, ny, nx = volume.shape
    if nz != nx:
        raise ValueError("detector length is the x size, so nz must equal nx")
    z = np.arange(nz, dtype=np.float64) - (nz // 2)
    x = np.arange(nx, dtype=np.float64) - (nx // 2)
    y_index = np.arange(ny)[:, None]
    angles = np.asarray(angles_deg, dtype=np.float64).reshape(-1)
    stack = np.empty((angles.size, ny, nx), dtype=np.float32)
    for i_angle, angle in enumerate(angles):
        theta = np.deg2rad(angle)
        cosine = np.cos(theta)
        sine = np.sin(theta)
        projection = np.zeros((ny, nx), dtype=np.float64)
        for iz in range(nz):
            position = x * cosine - z[iz] * sine + (nx // 2)
            i0 = np.floor(position).astype(np.int32)
            frac = position - i0
            i1 = i0 + 1
            weight0 = np.where((i0 >= 0) & (i0 < nx), 1.0 - frac, 0.0)
            weight1 = np.where((i1 >= 0) & (i1 < nx), frac, 0.0)
            slab = volume[iz]
            np.add.at(
                projection,
                (y_index, np.clip(i0, 0, nx - 1)[None, :]),
                slab * weight0,
            )
            np.add.at(
                projection,
                (y_index, np.clip(i1, 0, nx - 1)[None, :]),
                slab * weight1,
            )
        stack[i_angle] = projection
        if i_angle % 40 == 0:
            print(f"  angle {i_angle + 1}/{angles.size} ({angle:.0f}°)", flush=True)
    return stack


def full_angles(limit: int = FULL_LIMIT) -> np.ndarray:
    return np.arange(-limit, limit + 1, 1, dtype=np.float64)


def sparse_indices(angles: np.ndarray, limit: float, step: float) -> np.ndarray:
    """Indices of a ±limit grid at ``step`` degrees, including both endpoints."""
    target = np.arange(-limit, limit + 0.5 * step, step, dtype=np.float64)
    if abs(float(target[-1]) - limit) > 1e-6:
        target = np.append(target, limit)
    chosen = []
    for value in target:
        index = int(np.argmin(np.abs(angles - value)))
        if abs(float(angles[index]) - float(value)) > 1e-3:
            raise ValueError(f"no frame within 0.001° of {value}")
        if index not in chosen:
            chosen.append(index)
    return np.asarray(chosen, dtype=np.int64)


def _write_hspy(path: Path, data: np.ndarray, title: str, angles: np.ndarray | None) -> None:
    import hyperspy.api as hs

    signal = hs.signals.Signal2D(np.asarray(data, dtype=np.float32))
    signal.metadata.set_item("General.title", title)
    signal.metadata.set_item("Signal.quantity", "Intensity")
    if angles is not None:
        signal.metadata.set_item(
            "Acquisition_instrument.TEM.tilt_series",
            np.asarray(angles, dtype=np.float64).tolist(),
        )
        try:
            signal.axes_manager.navigation_axes[0].name = "Tilt"
            signal.axes_manager.navigation_axes[0].units = "degrees"
        except (AttributeError, IndexError, TypeError):
            pass
    else:
        try:
            signal.axes_manager.navigation_axes[0].name = "Y"
            signal.axes_manager.signal_axes[0].name = "Z"
            signal.axes_manager.signal_axes[1].name = "X"
        except (AttributeError, IndexError, TypeError):
            pass
    path.parent.mkdir(parents=True, exist_ok=True)
    signal.save(str(path), overwrite=True)


def _write_condition(
    folder: Path,
    *,
    stem: str,
    title: str,
    limit: int,
    projections: np.ndarray,
    angles: np.ndarray,
    gt_yxz: np.ndarray,
    source_rel: str,
    step_deg: float = 1.0,
    condition_label: str | None = None,
) -> None:
    raw = folder / "raw"
    gt_dir = folder / "ground_truth"
    existing = raw / "tilt_series.hspy"
    if existing.is_file() and (folder / "metadata.yaml").is_file():
        print(f"[skip] {folder.name}", flush=True)
        return
    raw.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)
    _write_hspy(raw / "tilt_series.hspy", projections, f"{title} ±{limit}°", angles)
    (raw / "tilt_angles.txt").write_text(
        "\n".join(f"{float(a):.6f}" for a in angles) + "\n",
        encoding="utf-8",
    )
    gt_path = gt_dir / "volume.hspy"
    if not gt_path.is_file():
        _write_hspy(gt_path, gt_yxz, f"{title} ground truth", None)
    wedge = float(180 - 2 * limit)
    metadata = {
        "dataset_id": folder.name,
        "name": f"{title} {condition_label or f'±{limit}°'}",
        "condition_label": condition_label or f"±{limit}°",
        "version": "1.0",
        "type": "simulated",
        "has_ground_truth": True,
        "projections_generated": True,
        "created_date": "2026-12-05",
        "source": "TomoPhantom (Kazantsev et al., SoftwareX 2018), local generation",
        "citation": "Kazantsev et al., SoftwareX 8, 1–8 (2018), doi:10.1016/j.softx.2018.05.003",
        "source_volume": source_rel,
        "projection_geometry": (
            "parallel beam, tilt about y, 1 degree step, "
            "linear-interpolation adjoint of et_dflow WBP"
        ),
        "axis_order_projections": ["angle", "y", "x"],
        "axis_order_volume": ["y", "z", "x"],
        "tilt_range": [-float(limit), float(limit)],
        "missing_wedge_angle": float(limit),
        "missing_wedge_deg": wedge,
        "angular_step_deg": float(step_deg),
        "num_projections": int(angles.size),
        "projection_shape": [int(v) for v in projections.shape],
        "ground_truth_shape": [int(v) for v in gt_yxz.shape],
        "paths": {
            "tilt_series": "raw/tilt_series.hspy",
            "tilt_angles": "raw/tilt_angles.txt",
            "ground_truth": "ground_truth/volume.hspy",
        },
    }
    (folder / "metadata.yaml").write_text(
        yaml.safe_dump(metadata, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    print(
        f"[ok] {folder.name} n={angles.size} "
        f"proj={tuple(projections.shape)} wedge={wedge:.0f}°",
        flush=True,
    )


def project_phantom(spec: dict) -> None:
    source = SIM / spec["source"]
    volume_path = source / "ground_truth" / "volume.npy"
    volume_zyx = np.load(volume_path)
    angles = full_angles()
    cache = source / "projections_pm80.npy"
    if cache.is_file():
        stack = np.load(cache)
        print(f"[cache] {spec['stem']} {stack.shape}", flush=True)
    else:
        print(f"[project] {spec['stem']} {volume_zyx.shape}", flush=True)
        stack = project_volume(volume_zyx, angles)
        np.save(cache, stack)
    # 0° frame is the middle of the ±80 stack.
    zero = stack[angles.size // 2]
    from PIL import Image

    lo, hi = np.percentile(zero, [1.0, 99.5])
    if hi <= lo:
        hi = lo + 1.0
    preview = np.clip((zero - lo) / (hi - lo), 0.0, 1.0)
    Image.fromarray((preview * 255).astype(np.uint8), mode="L").save(source / "preview_0deg.png")
    gt_yxz = np.transpose(volume_zyx, (1, 0, 2))
    source_rel = str(volume_path.relative_to(REPO))
    for limit in LIMITS:
        keep = np.abs(angles) <= limit + 1e-9
        folder = SIM / f"{spec['stem']}_pm{limit}_v1"
        _write_condition(
            folder,
            stem=spec["stem"],
            title=spec["title"],
            limit=limit,
            projections=stack[keep],
            angles=angles[keep],
            gt_yxz=gt_yxz,
            source_rel=source_rel,
        )
    for limit, step in SPARSE:
        chosen = sparse_indices(angles, limit, step)
        folder = SIM / f"{spec['stem']}_pm{limit}_step{int(step)}_v1"
        label = f"±{limit}° · {int(step)}°"
        _write_condition(
            folder,
            stem=spec["stem"],
            title=spec["title"],
            limit=limit,
            projections=stack[chosen],
            angles=angles[chosen],
            gt_yxz=gt_yxz,
            source_rel=source_rel,
            step_deg=float(step),
            condition_label=label,
        )
    site_src = source / spec["preview"]
    if site_src.is_file():
        SITE_SAMPLES.mkdir(parents=True, exist_ok=True)
        shutil.copy2(site_src, SITE_SAMPLES / spec["site_preview"])


def refresh_site_cards() -> None:
    """Rebuild dataset cards and sample families. Leave leaderboard rows."""
    import importlib.util
    import sys

    script = REPO / "scripts" / "export_leaderboard_site.py"
    spec = importlib.util.spec_from_file_location("export_leaderboard_site", script)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["export_leaderboard_site"] = mod
    spec.loader.exec_module(mod)

    cohorts_path = REPO / "docs" / "benchmark-site" / "data" / "cohorts.json"
    cohorts = json.loads(cohorts_path.read_text(encoding="utf-8"))
    n_rows = len(cohorts.get("rows") or [])
    menu_ids = [item.get("id") for item in cohorts.get("dataset_menu") or []]
    cards = mod.load_dataset_cards(REPO / "data" / "datasets")
    for card in cards:
        family = mod.sample_family_id(str(card.get("id") or ""), str(card.get("path") or ""))
        card["sample_family"] = family
        if family == "aligned_model" and card.get("tilt_max") is not None:
            card["dataset"] = mod.dataset_id_from_tilt(int(abs(float(card["tilt_max"]))))
        elif card.get("dataset_id"):
            card["dataset"] = card["dataset_id"]
        else:
            card.setdefault("dataset", family)
    profiles = cohorts.get("dataset_profiles") or {}
    cohorts["datasets"] = cards
    cohorts["sample_families"] = mod.build_sample_families(cards, profiles)
    if len(cohorts.get("rows") or []) != n_rows:
        raise RuntimeError("refusing to change leaderboard rows")
    if [item.get("id") for item in cohorts.get("dataset_menu") or []] != menu_ids:
        raise RuntimeError("refusing to change the leaderboard dataset menu")
    cohorts_path.write_text(
        json.dumps(cohorts, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    families = [f["id"] for f in cohorts["sample_families"] if str(f["id"]).startswith("tomophantom")]
    print(f"[ok] site cards {len(cards)} families {families}", flush=True)


def main() -> None:
    for spec in PHANTOMS:
        project_phantom(spec)
    refresh_site_cards()


if __name__ == "__main__":
    main()

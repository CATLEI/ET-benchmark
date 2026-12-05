"""
Human-readable reconstruction filenames beside stable ``reconstruction.*``.

Pattern:
  ``{sample}_{marker}_{size}_{algorithm}_{params}``

Examples:
  ``resire_vesicle_a70_64x64x64_tvm_n80-tv25-a0p005``
  ``ceo2_S5_1024x1024x1024_wbp_ramp-c1``
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple


_SAFE = re.compile(r"[^A-Za-z0-9._-]+")

# Pause large ``reconstruction.npy`` sidecars (1024³ ≈ 4 GiB each).
# Keep ``.hspy`` (pipeline) + ``.tif`` (browse / ImageJ). Flip to True to restore.
WRITE_RECONSTRUCTION_NPY = False

# Marker returned in the legacy ``reconstruction_npy`` dflow artifact slot when npy is off.
NPY_SKIP_MARKER_NAME = "reconstruction.npy.skipped"


def _sanitize(token: str, *, max_len: int = 80) -> str:
    s = str(token).strip().replace(" ", "-")
    s = s.replace(".", "p")
    s = _SAFE.sub("-", s)
    s = re.sub(r"-{2,}", "-", s).strip("-._")
    return (s or "x")[:max_len]


def _as_mapping(value: Any) -> Dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def resolve_sample_name(
    dataset_key: str,
    metadata: Optional[Mapping[str, Any]] = None,
) -> str:
    meta = _as_mapping(metadata)
    for key in ("variant", "dataset_id", "name", "sample_name"):
        raw = meta.get(key)
        if raw:
            return _sanitize(str(raw).replace("_v1", "").replace(" ", "_"), max_len=48)
    return _sanitize(dataset_key or "dataset", max_len=48)


def resolve_marker(
    metadata: Optional[Mapping[str, Any]] = None,
    *,
    algorithm_config: Optional[Mapping[str, Any]] = None,
) -> str:
    """Prefer sample id (S5 / S1); else tilt abs-max as ``a70``."""
    meta = _as_mapping(metadata)
    cfg = _as_mapping(algorithm_config)

    for key in ("sample_tag", "sample_id", "specimen_id", "run_id"):
        raw = meta.get(key)
        if raw is not None and str(raw).strip():
            return _sanitize(str(raw).strip().upper(), max_len=24)

    sample = _as_mapping(meta.get("sample"))
    for key in ("tag", "id", "label", "code"):
        raw = sample.get(key)
        if raw is not None and str(raw).strip():
            return _sanitize(str(raw).strip().upper(), max_len=24)

    # ceo2_s5 / aligned_model_sm70 style ids
    for blob in (meta.get("dataset_id"), meta.get("variant")):
        if not blob:
            continue
        text = str(blob)
        # Underscore is a word char, so avoid \\b after digits (ceo2_s5_v1).
        m = re.search(r"(?i)(?:^|[_-])(s\d+)(?:[_-]|$)", text)
        if m:
            return _sanitize(m.group(1).upper(), max_len=24)
        m = re.search(r"(?i)(?:^|[_-])sm(\d+)(?:[_-]|$)", text)
        if m:
            return f"a{int(m.group(1))}"

    tilt = meta.get("tilt_range") or cfg.get("tilt_range")
    if isinstance(tilt, (list, tuple)) and len(tilt) >= 2:
        try:
            ang = int(round(max(abs(float(tilt[0])), abs(float(tilt[1])))))
            return f"a{ang}"
        except (TypeError, ValueError):
            pass

    for key in ("missing_wedge_angle", "tilt_max"):
        raw = meta.get(key)
        if raw is not None:
            try:
                return f"a{int(round(abs(float(raw))))}"
            except (TypeError, ValueError):
                pass
    return "na"


def format_size_token(shape: Optional[Sequence[int]]) -> str:
    if not shape:
        return "sizeNA"
    dims = [int(x) for x in list(shape)[:3]]
    if not dims:
        return "sizeNA"
    return "x".join(str(d) for d in dims)


def _fmt_float(value: Any, *, digits: int = 4) -> str:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return _sanitize(str(value), max_len=16)
    text = f"{x:.{digits}g}"
    return _sanitize(text, max_len=16)


def key_algorithm_params(
    algorithm: str,
    config: Optional[Mapping[str, Any]] = None,
) -> str:
    """Compact algorithm-specific token; empty if nothing useful."""
    cfg = _as_mapping(config)
    name = (algorithm or "").lower()
    parts = []

    def _get(*keys: str, default: Any = None) -> Any:
        for k in keys:
            if k in cfg and cfg[k] is not None:
                return cfg[k]
        return default

    if name == "wbp":
        parts.append(_sanitize(str(_get("filter_type", default="ramp"))))
        cut = _get("filter_cutoff")
        if cut is not None:
            parts.append(f"c{_fmt_float(cut)}")
        nrecon = _get("Nrecon", "nrecon")
        if nrecon is not None:
            parts.append(f"N{int(nrecon)}")
    elif name in {"sirt", "astra_sirt", "tigre_sirt"}:
        niter = _get("iterations", "astra_niter", "tigre_niter", "niter", default=50)
        parts.append(f"n{int(niter)}")
        rf = _get("relaxation_factor")
        if rf is not None:
            parts.append(f"r{_fmt_float(rf)}")
    elif name == "astra_fbp":
        parts.append(_sanitize(str(_get("filter_type", default="ram-lak"))))
        alg = _get("astra_algorithm")
        if alg:
            parts.append(_sanitize(str(alg).replace("_CUDA", "")))
    elif name == "tvm":
        parts.append(f"n{int(_get('tvm_niter', 'niter', default=50))}")
        parts.append(f"tv{int(_get('tvm_tviter', 'tviter', default=10))}")
        alpha = _get("tvm_alpha", "alpha")
        if alpha is not None:
            parts.append(f"a{_fmt_float(alpha)}")
    elif name == "dart":
        parts.append(f"out{int(_get('dart_outer_iters', default=30))}")
        parts.append(f"in{int(_get('dart_inner_iters', default=5))}")
    elif name in {"tvr_dart", "tvr-dart"}:
        parts.append(f"n{int(_get('tvr_niter', default=80))}")
    elif name == "genfire":
        parts.append(f"n{int(_get('genfire_num_iterations', default=100))}")
    elif name == "deepdewedge":
        parts.append(f"ep{int(_get('ddw_num_epochs', default=5))}")
        sub = _get("ddw_subtomo_size")
        if sub is not None:
            parts.append(f"st{int(sub)}")
    elif name == "isonet":
        parts.append(f"it{int(_get('isonet_iterations', default=5))}")
        nsub = _get("isonet_number_subtomos")
        if nsub is not None:
            parts.append(f"ns{int(nsub)}")
    elif name == "wucon":
        parts.append(f"mid{int(_get('wucon_n_epochs_mid', default=50))}")
        parts.append(f"all{int(_get('wucon_n_epochs_all', default=20))}")
        if bool(_get("wucon_recon_subset", default=True)):
            parts.append("subset")
        else:
            parts.append("full")
    else:
        # Generic: first few scalar-ish knobs
        for key in ("iterations", "niter", "num_epochs", "filter_type"):
            if key in cfg and cfg[key] is not None:
                parts.append(_sanitize(f"{key}-{cfg[key]}", max_len=24))
            if len(parts) >= 2:
                break

    return "-".join(p for p in parts if p) or "default"


def build_reconstruction_stem(
    *,
    dataset_key: str,
    algorithm: str,
    dataset_metadata: Optional[Mapping[str, Any]] = None,
    algorithm_config: Optional[Mapping[str, Any]] = None,
    volume_shape: Optional[Sequence[int]] = None,
) -> str:
    meta = _as_mapping(dataset_metadata)
    cfg = _as_mapping(algorithm_config)
    shape = volume_shape
    if shape is None:
        gt = meta.get("gt_shape") or meta.get("projection_shape")
        if isinstance(gt, (list, tuple)):
            shape = gt
    sample = resolve_sample_name(dataset_key, meta)
    marker = resolve_marker(meta, algorithm_config=cfg)
    size = format_size_token(shape)
    alg = _sanitize(algorithm or "alg", max_len=32)
    params = key_algorithm_params(algorithm, cfg)
    stem = "_".join([sample, marker, size, alg, params])
    return _sanitize(stem, max_len=180)


def load_naming_context_from_alg_dir(
    alg_dir: Path,
) -> Tuple[str, str, Dict[str, Any], Dict[str, Any], Optional[Tuple[int, ...]]]:
    """Read dataset/algorithm/config/shape hints from a result directory."""
    ds_key = alg_dir.parent.name if alg_dir.parent else "dataset"
    alg_name = alg_dir.name
    meta: Dict[str, Any] = {}
    cfg: Dict[str, Any] = {}
    shape: Optional[Tuple[int, ...]] = None

    exec_path = alg_dir / "execution_metadata.json"
    if exec_path.is_file():
        try:
            payload = json.loads(exec_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            payload = {}
        if isinstance(payload, dict):
            ds_key = str(payload.get("dataset_key") or ds_key)
            alg_name = str(payload.get("algorithm") or alg_name)
            meta = _as_mapping(payload.get("dataset_metadata"))
            cfg = _as_mapping(payload.get("config"))

    if shape is None:
        shape = _probe_volume_shape(alg_dir)

    return ds_key, alg_name, meta, cfg, shape


def _probe_volume_shape(alg_dir: Path) -> Optional[Tuple[int, ...]]:
    """Prefer .tif / .hspy shape; fall back to .npy if present."""
    tif = alg_dir / "reconstruction.tif"
    if tif.is_file():
        try:
            import tifffile

            with tifffile.TiffFile(str(tif)) as tf:
                arr = tf.asarray()
            return tuple(int(x) for x in arr.shape[:3])
        except Exception:
            pass

    hspy = alg_dir / "reconstruction.hspy"
    if hspy.is_file():
        try:
            import hyperspy.api as hs

            sig = hs.load(str(hspy))
            data = getattr(sig, "data", None)
            if data is not None:
                return tuple(int(x) for x in data.shape[:3])
        except Exception:
            pass

    npy = alg_dir / "reconstruction.npy"
    if npy.is_file():
        try:
            import numpy as np

            arr = np.load(str(npy), mmap_mode="r")
            return tuple(int(x) for x in arr.shape[:3])
        except Exception:
            pass
    return None


def write_descriptive_reconstruction_aliases(alg_dir: Path) -> Optional[str]:
    """
    Give ``reconstruction.tif`` a descriptive basename (copy once for browsing).

    ``reconstruction.hspy`` stays as the stable pipeline name; ``.npy`` is optional
    (see ``WRITE_RECONSTRUCTION_NPY``). No extra copies of the large array formats.
    Returns the stem used, or ``None`` if there is no ``reconstruction.tif``.
    """
    alg_dir = Path(alg_dir)
    src = alg_dir / "reconstruction.tif"
    if not src.is_file():
        return None

    ds_key, alg_name, meta, cfg, shape = load_naming_context_from_alg_dir(alg_dir)
    stem = build_reconstruction_stem(
        dataset_key=ds_key,
        algorithm=alg_name,
        dataset_metadata=meta,
        algorithm_config=cfg,
        volume_shape=shape,
    )

    import shutil

    dest = alg_dir / f"{stem}.tif"
    if dest.resolve() != src.resolve():
        shutil.copy2(src, dest)
    return stem

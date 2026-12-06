#!/usr/bin/env python3
"""Download + convert public materials ET datasets (aligned projections).

Order (recommended):
  1. Levin SciData Co2P (Figshare; may be geo-blocked)
  2. UCLA FePt (aligned mats)
  3. MPEA-2 / PtNi Measured_data / BaTiO3 / Pd@Pt
  4. PhaseT3M Co3O4

Examples:
  PYTHONPATH=. python scripts/ingest_public_et_datasets.py --dataset fept
  PYTHONPATH=. python scripts/ingest_public_et_datasets.py --all
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import zipfile
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import yaml

import hyperspy.api as hs

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "datasets" / "raw_downloads"
PUBLIC = ROOT / "data" / "datasets" / "experimental" / "public"


def _curl(url: str, dest: Path, *, retries: int = 8) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        print(f"[skip] exists {dest} ({dest.stat().st_size/1e6:.1f} MB)", flush=True)
        return dest
    tmp = Path(str(dest) + ".partial")
    cmd = [
        "curl",
        "-L",
        "--fail",
        "--retry",
        str(retries),
        "--retry-delay",
        "5",
        "--retry-all-errors",
        "-C",
        "-",
        "-A",
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (ET-benchmark ingest)",
        "-o",
        str(tmp),
        url,
    ]
    print(f"[curl] {url}", flush=True)
    # Prefer direct connection (local proxy often 403s Zenodo/Figshare).
    env = dict(**{k: v for k, v in __import__("os").environ.items()
                  if k.lower() not in {
                      "http_proxy", "https_proxy", "all_proxy",
                      "socks_proxy", "socks5_proxy",
                      "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY",
                      "SOCKS_PROXY", "SOCKS5_PROXY",
                  }})
    subprocess.run(cmd, check=True, env=env)
    tmp.replace(dest)
    print(f"[ok] {dest} ({dest.stat().st_size/1e6:.1f} MB)", flush=True)
    return dest


def _imread_stack(path: Path) -> np.ndarray:
    try:
        import tifffile

        return np.asarray(tifffile.imread(str(path)))
    except Exception:
        pass
    import imageio.v3 as iio

    return np.asarray(iio.imread(str(path)))


def _ensure_nhw(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim != 3:
        raise ValueError(f"Expected 3D stack, got {a.shape}")
    # Prefer NHW: put smallest or angle-like axis first when H≈W.
    if a.shape[0] == a.shape[1] and a.shape[2] < a.shape[0]:
        a = np.moveaxis(a, -1, 0)
    elif a.shape[1] == a.shape[2]:
        pass
    else:
        n_axis = int(np.argmin(a.shape))
        if n_axis != 0:
            a = np.moveaxis(a, n_axis, 0)
    return np.ascontiguousarray(a, dtype=np.float32)


def _write_tilt_hspy(proj: np.ndarray, angles: np.ndarray, out: Path) -> None:
    sig = hs.signals.Signal2D(np.asarray(proj, dtype=np.float32))
    sig.metadata.set_item("General.title", "Aligned experimental tilt series")
    sig.metadata.set_item("Signal.quantity", "Intensity")
    sig.metadata.set_item("Acquisition_instrument.TEM.tilt_series", angles.tolist())
    try:
        if sig.axes_manager.navigation_dimension > 0:
            sig.axes_manager.navigation_axes[0].name = "Tilt"
            sig.axes_manager.navigation_axes[0].units = "degrees"
    except (AttributeError, IndexError, TypeError):
        pass
    out.parent.mkdir(parents=True, exist_ok=True)
    sig.save(str(out), overwrite=True)


def _write_volume_hspy(vol: np.ndarray, out: Path, title: str) -> None:
    sig = hs.signals.Signal2D(np.asarray(vol, dtype=np.float32))
    sig.metadata.set_item("General.title", title)
    out.parent.mkdir(parents=True, exist_ok=True)
    sig.save(str(out), overwrite=True)


def _write_dataset(
    *,
    out: Path,
    dataset_id: str,
    name: str,
    proj: np.ndarray,
    angles: np.ndarray,
    source: str,
    citation: str,
    material: str,
    sample_type: str,
    description: str,
    reference_recon: Optional[np.ndarray] = None,
) -> Path:
    tilt_min = float(np.min(angles))
    tilt_max = float(np.max(angles))
    if len(angles) >= 2:
        step = float(np.median(np.abs(np.diff(np.sort(np.asarray(angles, dtype=np.float64))))))
    else:
        step = 0.0
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    tilt_path = raw / "tilt_series.hspy"
    _write_tilt_hspy(proj, angles, tilt_path)
    (raw / "tilt_angles.txt").write_text(
        "\n".join(f"{a:.6f}" for a in angles) + "\n", encoding="utf-8"
    )
    has_ref = reference_recon is not None
    if has_ref:
        ref_dir = out / "reference_recon"
        _write_volume_hspy(
            reference_recon, ref_dir / "volume.hspy", title=f"{name} reference recon"
        )

    today = date.today().isoformat()
    size_mb = tilt_path.stat().st_size / (1024 * 1024)
    meta: Dict[str, Any] = {
        "dataset_id": dataset_id,
        "name": name,
        "version": "1.0",
        "type": "experimental",
        "has_ground_truth": False,
        "has_reference_reconstruction": has_ref,
        "created_date": today,
        "last_updated": today,
        "source": source,
        "citation": citation,
        "tilt_range": [tilt_min, tilt_max],
        "missing_wedge_angle": float(max(abs(tilt_min), abs(tilt_max))),
        "missing_wedge_deg": float(180.0 - (tilt_max - tilt_min)),
        "angular_step_deg": step,
        "num_projections": int(proj.shape[0]),
        "projection_shape": list(proj.shape),
        "data_files": {
            "tilt_series": {
                "path": "raw/tilt_series.hspy",
                "format": "hyperspy",
                "size_mb": round(size_mb, 3),
                "shape": list(proj.shape),
                "dtype": "float32",
            },
            "ground_truth": {"available": False},
            "tilt_angles": {"path": "raw/tilt_angles.txt", "format": "txt"},
        },
        "experimental_parameters": {
            "tilt_range": [tilt_min, tilt_max],
            "tilt_step": step,
            "num_projections": int(proj.shape[0]),
            "tilt_axis": "single",
            "aligned_source": True,
        },
        "sample": {
            "type": sample_type,
            "material": material,
            "description": description,
        },
        "paths": {
            "tilt_series": "raw/tilt_series.hspy",
            "tilt_angles": "raw/tilt_angles.txt",
            "ground_truth": None,
            "reference_recon": "reference_recon/volume.hspy" if has_ref else None,
        },
        "created": {"date": today, "source": source},
    }
    if has_ref:
        meta["data_files"]["reference_recon"] = {
            "available": True,
            "path": "reference_recon/volume.hspy",
            "format": "hyperspy",
            "shape": list(reference_recon.shape),
            "note": "Author-provided reconstruction (not voxel GT).",
        }
    (out / "metadata.yaml").write_text(
        yaml.safe_dump(meta, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    (out / "README.md").write_text(
        "\n".join(
            [
                f"# {name}",
                "",
                f"- **dataset_id**: `{dataset_id}`",
                "- **type**: experimental",
                "- **has_ground_truth**: false",
                f"- **aligned_source**: true",
                f"- **reference_recon**: {str(has_ref).lower()}",
                f"- **source**: {source}",
                f"- **citation**: {citation}",
                f"- **tilt**: [{tilt_min:.3f}, {tilt_max:.3f}] deg "
                f"({proj.shape[0]} frames, step ≈ {step:.4f}°)",
                f"- **shape**: `{list(proj.shape)}`",
                "",
                description,
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(
        f"[ok] {out} shape={proj.shape} angles=[{angles[0]:.2f},{angles[-1]:.2f}] "
        f"ref={'yes' if has_ref else 'no'}",
        flush=True,
    )
    return out


# ---------------------------------------------------------------------------
# 1) Levin SciData Co2P
# ---------------------------------------------------------------------------

def _figshare_article_files(article_id: int) -> List[Dict[str, Any]]:
    api = f"https://api.figshare.com/v2/articles/{article_id}"
    dest = RAW / "levin_scidata" / f"article_{article_id}.json"
    _curl(api, dest)
    return json.loads(dest.read_text(encoding="utf-8")).get("files", [])


def _figshare_download_named(article_id: int, name_substr: str, dest: Path) -> Path:
    files = _figshare_article_files(article_id)
    for f in files:
        if name_substr.lower() in str(f.get("name", "")).lower():
            return _curl(f["download_url"], dest)
    raise FileNotFoundError(
        f"No file matching {name_substr!r} in figshare article {article_id}; "
        f"got {[f.get('name') for f in files]}"
    )


def ingest_co2p() -> Path:
    """Levin SciData Tom_1: aligned Co2P tilt series + SIRT recon."""
    # Figshare article IDs from collection 2185342 (SciData 2016).
    # tiltser / recon articles discovered via API titles.
    raw_dir = RAW / "levin_scidata"
    # Collection listing to discover IDs if hardcoded ones drift.
    coll = raw_dir / "collection_articles.json"
    _curl("https://api.figshare.com/v2/collections/2185342/articles", coll)
    articles = json.loads(coll.read_text(encoding="utf-8"))
    tilt_id = recon_id = None
    for a in articles:
        title = (a.get("title") or "").lower()
        if "tiltser_co2p" in title or (
            "co2p" in title and "tilt" in title and "recon" not in title
        ):
            tilt_id = int(a["id"])
        if "recon_co2p" in title or (
            "co2p" in title and ("recon" in title or "reconstruction" in title)
        ):
            recon_id = int(a["id"])
    if tilt_id is None:
        # Fallback known DOI article ids (may need update).
        tilt_id = 3113251
    print(f"[co2p] tilt article={tilt_id} recon article={recon_id}", flush=True)

    tilt_tif = _figshare_download_named(tilt_id, ".tif", raw_dir / "tiltser_Co2P.tif")
    recon = None
    if recon_id is not None:
        try:
            recon_tif = _figshare_download_named(
                recon_id, ".tif", raw_dir / "recon_Co2P.tif"
            )
            recon = _ensure_nhw(_imread_stack(recon_tif))
            # recon is a volume (Z,Y,X) not NHW tilt — if 3D square-ish keep as is
            if recon.shape[0] < min(recon.shape[1], recon.shape[2]) // 2:
                pass
            else:
                # likely already ZYX volume
                recon = np.asarray(_imread_stack(recon_tif), dtype=np.float32)
        except Exception as exc:
            print(f"[co2p] recon skip: {exc}", flush=True)
            recon = None

    proj = _ensure_nhw(_imread_stack(tilt_tif))
    # SciData: 76 frames, 2° over 146° (~150° range). Use linspace matching n.
    # Paper: 150° range at 2° → typically -74..+72 or similar; use centered span.
    n = proj.shape[0]
    # Table: Angle Range 146°, step 2°, 76 images → span = 75*2 = 150? 
    # Use: start = -((n-1)/2)*2
    half = (n - 1) / 2.0
    angles = np.arange(-half, half + 0.1, 1.0) * 2.0
    if len(angles) != n:
        angles = np.linspace(-half * 2.0, half * 2.0, n)

    out = PUBLIC / "levin_co2p_v1"
    return _write_dataset(
        out=out,
        dataset_id="levin_co2p_v1",
        name="Co2P star nanoparticle",
        proj=proj,
        angles=angles.astype(np.float64),
        source="Levin et al. SciData 2016 / Figshare collection 2185342",
        citation="Levin et al., Sci Data 3, 160041 (2016); 10.1038/sdata.2016.41",
        material="Co2P",
        sample_type="nanocrystal",
        description=(
            "Aligned STEM tomography tilt series of a hyperbranched Co2P "
            "nanocrystal (SciData Tom_1). ~2° steps over ~150°; author SIRT "
            "reconstruction stored as reference_recon when available."
        ),
        reference_recon=recon,
    )


# ---------------------------------------------------------------------------
# 2) UCLA FePt aligned
# ---------------------------------------------------------------------------

def _load_mat_proj_angles(mat_path: Path) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    from scipy.io import loadmat

    d = loadmat(str(mat_path), squeeze_me=False)
    keys = {k: np.asarray(v) for k, v in d.items() if not k.startswith("__")}
    print(f"[mat] {mat_path.name} keys={ {k: tuple(np.asarray(v).shape) for k,v in keys.items()} }", flush=True)
    proj = None
    angles = None
    for k, v in sorted(keys.items(), key=lambda kv: np.asarray(kv[1]).size, reverse=True):
        a = np.asarray(v)
        if a.ndim == 3 and min(a.shape) >= 8 and proj is None:
            proj = _ensure_nhw(a)
            print(f"[mat] proj key={k} shape={proj.shape}", flush=True)
    if proj is None:
        raise RuntimeError(f"No 3D projections in {mat_path}")
    for k, v in keys.items():
        a = np.squeeze(np.asarray(v))
        if a.ndim == 1 and a.size == proj.shape[0]:
            angles = a.astype(np.float64)
            break
        if a.ndim == 2 and a.shape[0] == proj.shape[0] and a.shape[1] >= 1:
            angles = (a[:, 1] if a.shape[1] >= 2 else a[:, 0]).astype(np.float64)
            break
        if a.ndim == 2 and a.shape[1] == proj.shape[0]:
            angles = (a[1] if a.shape[0] >= 2 else a[0]).astype(np.float64)
            break
    return proj, angles


def _zenodo_download(record_id: int, key: str, dest: Path) -> Path:
    """Download one file from a Zenodo record by key name."""
    meta = dest.parent / f"zenodo_{record_id}.json"
    _curl(f"https://zenodo.org/api/records/{record_id}", meta)
    rec = json.loads(meta.read_text(encoding="utf-8"))
    files = {f["key"]: f for f in rec.get("files", [])}
    if key not in files:
        raise FileNotFoundError(f"Zenodo {record_id} missing {key}; have {list(files)}")
    f = files[key]
    url = (
        f.get("links", {}).get("content")
        or f.get("links", {}).get("self")
        or f.get("links", {}).get("download")
    )
    if not url:
        url = f"https://zenodo.org/records/{record_id}/files/{key}?download=1"
    return _curl(url, dest)


def ingest_fept() -> Path:
    """UCLA FePt: denoised+aligned projections + final angles (+ optional recon)."""
    raw_dir = RAW / "fept_ucla"
    base = "http://www.physics.ucla.edu/research/imaging/FePt/Data"
    proj_mat = _curl(f"{base}/FePt_Denoised_Projections.mat", raw_dir / "FePt_Denoised_Projections.mat")
    ang_mat = _curl(f"{base}/FePt_final_Angles.mat", raw_dir / "FePt_final_Angles.mat")

    from scipy.io import loadmat

    proj, _ = _load_mat_proj_angles(proj_mat)
    ad = loadmat(str(ang_mat), squeeze_me=False)
    angles = None
    for k, v in ad.items():
        if k.startswith("__"):
            continue
        a = np.asarray(v, dtype=np.float64)
        # UCLA FePt_final_Angles: shape (3, N) — row0 = tilt, row1≈beta residual, row2=0
        if a.ndim == 2 and a.shape[1] == proj.shape[0]:
            row = int(np.argmax([np.ptp(a[i]) for i in range(a.shape[0])]))
            angles = a[row].astype(np.float64)
            print(
                f"[fept] angles key={k} row={row} range=[{angles.min():.2f},{angles.max():.2f}]",
                flush=True,
            )
            break
        if a.ndim == 2 and a.shape[0] == proj.shape[0]:
            col = int(np.argmax([np.ptp(a[:, i]) for i in range(a.shape[1])]))
            angles = a[:, col].astype(np.float64)
            break
        a1 = np.squeeze(a)
        if a1.ndim == 1 and a1.size == proj.shape[0]:
            angles = a1.astype(np.float64)
            break
    if angles is None:
        angles = np.linspace(-72.0, 72.0, proj.shape[0], dtype=np.float64)
        print("[fept] WARNING: using linspace fallback angles", flush=True)

    recon = None
    rmat_path = raw_dir / "FePt_reconstruction_volume.mat"
    if rmat_path.is_file() and rmat_path.stat().st_size > 1_000_000:
        try:
            rd = loadmat(str(rmat_path), squeeze_me=False)
            for k, v in rd.items():
                if k.startswith("__"):
                    continue
                a = np.asarray(v)
                if a.ndim == 3:
                    recon = np.asarray(a, dtype=np.float32)
                    print(f"[fept] recon key={k} shape={recon.shape}", flush=True)
                    break
        except Exception as exc:
            print(f"[fept] recon skip: {exc}", flush=True)
    else:
        print("[fept] recon not present (optional); continuing", flush=True)

    out = PUBLIC / "ucla_fept_v1"
    return _write_dataset(
        out=out,
        dataset_id="ucla_fept_v1",
        name="FePt nanoparticle",
        proj=proj,
        angles=np.asarray(angles, dtype=np.float64),
        source="UCLA Miao lab FePt AET (Yang et al. Nature 2017)",
        citation="Yang et al., Nature 542, 75–79 (2017)",
        material="FePt",
        sample_type="nanoparticle",
        description=(
            "Denoised and aligned ADF-STEM projections of an FePt nanoparticle "
            "(UCLA AET release). No voxel GT; author GENFIRE volume as reference_recon."
        ),
        reference_recon=recon,
    )


# ---------------------------------------------------------------------------
# 3) MPEA-2 (smaller than full PtNi zip)
# ---------------------------------------------------------------------------

def ingest_mpea2() -> Path:
    raw_dir = RAW / "mpea2"
    mat_path = _zenodo_download(17310133, "MPEA2_projs_angles.mat", raw_dir / "MPEA2_projs_angles.mat")
    proj, angles = _load_mat_proj_angles(mat_path)
    if angles is None:
        angles = np.linspace(-70, 70, proj.shape[0])
        print("[mpea2] WARNING: linspace fallback angles", flush=True)

    recon = None
    rpath = raw_dir / "MPEA2_final_recon.mat"
    # Optional ~680MB; only load if already fully downloaded (do not block ingest).
    if rpath.is_file() and rpath.stat().st_size > 500_000_000:
        try:
            from scipy.io import loadmat

            rd = loadmat(str(rpath), squeeze_me=False)
            for k, v in rd.items():
                if k.startswith("__"):
                    continue
                a = np.asarray(v)
                if a.ndim == 3:
                    recon = np.asarray(a, dtype=np.float32)
                    break
        except Exception as exc:
            print(f"[mpea2] recon skip: {exc}", flush=True)
    else:
        print("[mpea2] recon not present (optional); continuing", flush=True)

    out = PUBLIC / "mpea2_v1"
    return _write_dataset(
        out=out,
        dataset_id="mpea2_v1",
        name="MPEA-2 nanoparticle",
        proj=proj,
        angles=np.asarray(angles, dtype=np.float64),
        source="Zenodo 10.5281/zenodo.17310133",
        citation="Huang et al.; Zenodo 10.5281/zenodo.17310133",
        material="MPEA",
        sample_type="nanoparticle",
        description=(
            "Refined HAADF-STEM projections + angles for MPEA-2 nanoparticle "
            "(atomic ET). Author reconstruction optional as reference_recon."
        ),
        reference_recon=recon,
    )


def _ingest_zenodo_measured_zip(
    *,
    record_id: int,
    zip_key: str,
    raw_subdir: str,
    dataset_id: str,
    name: str,
    source: str,
    citation: str,
    material: str,
    sample_type: str,
    description: str,
    particle_prefer: Sequence[str] = ("Particle1", "particle1", "Particle_1"),
) -> Path:
    """Generic: Zenodo Measured_data.zip → first particle aligned projections."""
    raw_dir = RAW / raw_subdir
    zpath = _zenodo_download(record_id, zip_key, raw_dir / zip_key)
    extract = raw_dir / "measured_extracted"
    if extract.exists():
        shutil.rmtree(extract)
    extract.mkdir(parents=True)
    with zipfile.ZipFile(zpath, "r") as zf:
        zf.extractall(extract)

    mats = list(extract.rglob("*.mat"))
    tifs = list(extract.rglob("*.tif")) + list(extract.rglob("*.tiff"))
    print(f"[{dataset_id}] mats={len(mats)} tifs={len(tifs)} under {extract}", flush=True)

    # Prefer particle-named folders; ignore angle-only / zero-proj mats for stacking
    proj_mats = [
        m
        for m in mats
        if not m.name.startswith("._")
        and "angle" not in m.name.lower()
        and "zero" not in m.name.lower()
    ]
    chosen_mats = proj_mats
    for pref in particle_prefer:
        hit = [m for m in proj_mats if pref in str(m)]
        if hit:
            chosen_mats = hit
            break

    def _angles_from_sibling(proj_mat: Path, n_proj: int) -> Optional[np.ndarray]:
        """Load Angles.mat / angles.mat next to projections (common in Yang-lab zips)."""
        from scipy.io import loadmat

        cands = []
        for name in ("Angles.mat", "angles.mat", "AnglesNew.mat"):
            p = proj_mat.parent / name
            if p.is_file():
                cands.append(p)
        cands.extend(
            sorted(
                p
                for p in proj_mat.parent.glob("*[Aa]ngle*.mat")
                if not p.name.startswith("._")
            )
        )
        for ap in cands:
            d = loadmat(str(ap), squeeze_me=False)
            for k, v in d.items():
                if k.startswith("__"):
                    continue
                a = np.asarray(v, dtype=np.float64)
                if a.ndim == 2 and a.shape[0] == n_proj:
                    # (N, 3) Euler-like — take column with largest span (usually col0)
                    col = int(np.argmax([np.ptp(a[:, i]) for i in range(a.shape[1])]))
                    ang = a[:, col].astype(np.float64)
                    print(
                        f"[{dataset_id}] sibling angles {ap.name}:{k} col={col} "
                        f"[{ang.min():.2f},{ang.max():.2f}]",
                        flush=True,
                    )
                    return ang
                if a.ndim == 2 and a.shape[1] == n_proj:
                    row = int(np.argmax([np.ptp(a[i]) for i in range(a.shape[0])]))
                    ang = a[row].astype(np.float64)
                    print(
                        f"[{dataset_id}] sibling angles {ap.name}:{k} row={row} "
                        f"[{ang.min():.2f},{ang.max():.2f}]",
                        flush=True,
                    )
                    return ang
                a1 = np.squeeze(a)
                if a1.ndim == 1 and a1.size == n_proj:
                    return a1.astype(np.float64)
        return None

    proj = angles = None
    last_err = None
    for m in sorted(chosen_mats, key=lambda p: p.stat().st_size, reverse=True):
        try:
            proj, angles = _load_mat_proj_angles(m)
            if angles is None:
                angles = _angles_from_sibling(m, proj.shape[0])
            print(f"[{dataset_id}] using {m.relative_to(extract)}", flush=True)
            break
        except Exception as exc:
            last_err = exc
            proj = None
    if proj is None and tifs:
        # multipage or folder stack near a preferred particle
        candidates = tifs
        for pref in particle_prefer:
            hit = [t for t in tifs if pref in str(t)]
            if hit:
                candidates = hit
                break
        multi = []
        for t in candidates:
            try:
                a = _imread_stack(t)
                if a.ndim == 3:
                    multi.append(t)
            except Exception:
                pass
        if multi:
            proj = _ensure_nhw(_imread_stack(multi[0]))
        else:
            # many 2D tiffs
            twod = []
            for t in sorted(candidates):
                a = _imread_stack(t)
                if a.ndim == 2:
                    twod.append(a)
            if twod:
                proj = _ensure_nhw(np.stack(twod, axis=0))
    if proj is None:
        raise RuntimeError(f"{dataset_id}: no projections found ({last_err})")
    if angles is None:
        angles = np.linspace(-70, 70, proj.shape[0], dtype=np.float64)
        print(f"[{dataset_id}] WARNING: linspace fallback angles", flush=True)

    out = PUBLIC / dataset_id
    return _write_dataset(
        out=out,
        dataset_id=dataset_id,
        name=name,
        proj=proj,
        angles=np.asarray(angles, dtype=np.float64),
        source=source,
        citation=citation,
        material=material,
        sample_type=sample_type,
        description=description,
    )


def ingest_ptni() -> Path:
    return _ingest_zenodo_measured_zip(
        record_id=15201029,
        zip_key="2_Measured_data.zip",
        raw_subdir="ptni_aet",
        dataset_id="ptni_measured_v1",
        name="PtNi nanocatalyst (Measured)",
        source="Zenodo 10.5281/zenodo.15201029",
        citation="AET-Nanocatalysts / Zenodo 15201029",
        material="PtNi",
        sample_type="nanocatalyst",
        description=(
            "Aligned measured ADF-STEM projections from Pt alloy nanocatalyst "
            "AET release (first particle preferred). No voxel GT."
        ),
    )


def ingest_batio3() -> Path:
    return _ingest_zenodo_measured_zip(
        record_id=11138186,
        zip_key="2_Measured_data.zip",
        raw_subdir="batio3_polar",
        dataset_id="batio3_measured_v1",
        name="BaTiO3 nanoparticle (polar topology)",
        source="Zenodo 10.5281/zenodo.11138186",
        citation="PolarOrder3D / Zenodo 11138186",
        material="BaTiO3",
        sample_type="nanoparticle",
        description=(
            "Aligned measured projections for BaTiO3 nanoparticle polar topology "
            "AET (Particle1 preferred). No voxel GT."
        ),
        particle_prefer=("Particle 1", "Particle1", "particle1"),
    )


def ingest_pdpt() -> Path:
    """Pd@Pt core-shell Zenodo DataAndCode.zip (~97MB)."""
    raw_dir = RAW / "pdpt_coreshell"
    zpath = _zenodo_download(7733503, "DataAndCode.zip", raw_dir / "DataAndCode.zip")
    extract = raw_dir / "extracted"
    if extract.exists():
        shutil.rmtree(extract)
    extract.mkdir(parents=True)
    with zipfile.ZipFile(zpath, "r") as zf:
        zf.extractall(extract)

    mats = list(extract.rglob("*.mat"))
    print(f"[pdpt] mats={len(mats)}", flush=True)
    # Prefer aligned / denoised / proj names
    ranked = sorted(
        mats,
        key=lambda p: (
            0
            if any(s in p.name.lower() for s in ("align", "denois", "proj"))
            else 1,
            -p.stat().st_size,
        ),
    )
    proj = angles = None
    for m in ranked:
        try:
            proj, angles = _load_mat_proj_angles(m)
            print(f"[pdpt] using {m}", flush=True)
            break
        except Exception:
            proj = None
    if proj is None:
        raise RuntimeError(f"Pd@Pt: no 3D projections in {extract}")
    if angles is None:
        angles = np.linspace(-70, 70, proj.shape[0], dtype=np.float64)
        print("[pdpt] WARNING: linspace fallback angles", flush=True)

    out = PUBLIC / "pdpt_coreshell_v1"
    return _write_dataset(
        out=out,
        dataset_id="pdpt_coreshell_v1",
        name="Pd@Pt core-shell nanoparticle",
        proj=proj,
        angles=np.asarray(angles, dtype=np.float64),
        source="Zenodo 10.5281/zenodo.7733503",
        citation="Zenodo 10.5281/zenodo.7733503 (Pd@Pt core-shell AET)",
        material="Pd@Pt",
        sample_type="core-shell nanoparticle",
        description=(
            "Denoised/aligned projections from Pd@Pt core-shell AET deposit "
            "(DataAndCode.zip). No voxel GT."
        ),
    )


# ---------------------------------------------------------------------------
# 4) Co3O4 PhaseT3M
# ---------------------------------------------------------------------------

def ingest_co3o4() -> Path:
    raw_dir = RAW / "co3o4_phaset3m"
    zpath = _zenodo_download(17336678, "raw_tilt_data.zip", raw_dir / "raw_tilt_data.zip")
    extract = raw_dir / "extracted"
    if extract.exists():
        shutil.rmtree(extract)
    extract.mkdir(parents=True)
    if zipfile.is_zipfile(zpath):
        with zipfile.ZipFile(zpath, "r") as zf:
            zf.extractall(extract)
    else:
        shutil.copy2(zpath, extract / zpath.name)

    # Find Co3O4 h5 (skip macOS AppleDouble ._ files)
    h5s = [
        p
        for p in extract.rglob("*.h5")
        if p.is_file() and not p.name.startswith("._") and "co3o4" in p.name.lower()
    ]
    if not h5s:
        h5s = [
            p
            for p in extract.rglob("*.h5")
            if p.is_file() and not p.name.startswith("._") and "hiv" not in p.name.lower()
        ]
    if not h5s:
        raise FileNotFoundError(f"Co3O4 h5 not found under {extract}")
    h5 = h5s[0]
    print(f"[co3o4] using {h5}", flush=True)

    import h5py

    with h5py.File(h5, "r") as f:
        def walk(name, obj):
            if isinstance(obj, h5py.Dataset):
                print(f"[co3o4] {name} {obj.shape} {obj.dtype}", flush=True)

        f.visititems(walk)
        proj = None
        angles = None
        # Prefer named datasets when present
        if "tilt_series" in f and "tilt_angle_list" in f:
            ts = np.asarray(f["tilt_series"][()], dtype=np.float32)
            angles = np.asarray(f["tilt_angle_list"][()], dtype=np.float64).reshape(-1)
            # PhaseT3M Co3O4: (N, n_defocus, H, W) — take middle defocus plane
            if ts.ndim == 4:
                mid = ts.shape[1] // 2
                proj = np.ascontiguousarray(ts[:, mid, :, :], dtype=np.float32)
                print(f"[co3o4] 4D tilt_series -> mid-defocus {mid} shape={proj.shape}", flush=True)
            elif ts.ndim == 3:
                proj = _ensure_nhw(ts)
            else:
                raise RuntimeError(f"Unexpected tilt_series ndim={ts.ndim}")
            if angles.size != proj.shape[0]:
                print(
                    f"[co3o4] WARNING angles {angles.size} != nproj {proj.shape[0]}",
                    flush=True,
                )
                angles = None
        else:
            candidates = []

            def collect(name, obj):
                if isinstance(obj, h5py.Dataset) and obj.ndim >= 2:
                    candidates.append((name, obj[()]))

            f.visititems(collect)
            for name, arr in sorted(
                candidates, key=lambda x: np.asarray(x[1]).size, reverse=True
            ):
                a = np.asarray(arr)
                if a.ndim == 4 and proj is None:
                    mid = a.shape[1] // 2
                    proj = np.ascontiguousarray(a[:, mid, :, :], dtype=np.float32)
                    print(f"[co3o4] using 4D {name} mid={mid} {proj.shape}", flush=True)
                elif a.ndim == 3 and proj is None:
                    proj = _ensure_nhw(a)
                    print(f"[co3o4] using proj {name} {proj.shape}", flush=True)
            for name, arr in candidates:
                a = np.squeeze(np.asarray(arr))
                if proj is not None and a.ndim == 1 and a.size == proj.shape[0]:
                    angles = a.astype(np.float64)
                    print(f"[co3o4] using angles {name}", flush=True)
                    break

    if proj is None:
        raise RuntimeError("No tilt array in Co3O4 h5")
    if angles is None:
        angles = np.linspace(-70, 70, proj.shape[0])
        print("[co3o4] WARNING: linspace fallback angles", flush=True)

    out = PUBLIC / "phaset3m_co3o4_v1"
    return _write_dataset(
        out=out,
        dataset_id="phaset3m_co3o4_v1",
        name="Co3O4 nanoparticle",
        proj=proj,
        angles=np.asarray(angles, dtype=np.float64),
        source="PhaseT3M Zenodo 10.5281/zenodo.17336678",
        citation="PhaseT3M; Zenodo 10.5281/zenodo.17336678 (motion-corrected, tilt-aligned)",
        material="Co3O4",
        sample_type="nanoparticle",
        description=(
            "Motion-corrected and tilt-aligned Co3O4 nanoparticle tilt series "
            "from PhaseT3M deposit."
        ),
    )


def _angles_from_nx3(arr: np.ndarray, n_proj: int) -> Optional[np.ndarray]:
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 2 and a.shape[0] == n_proj:
        col = int(np.argmax([np.ptp(a[:, i]) for i in range(a.shape[1])]))
        return a[:, col].astype(np.float64)
    if a.ndim == 2 and a.shape[1] == n_proj:
        row = int(np.argmax([np.ptp(a[i]) for i in range(a.shape[0])]))
        return a[row].astype(np.float64)
    a1 = np.squeeze(a)
    if a1.ndim == 1 and a1.size == n_proj:
        return a1.astype(np.float64)
    return None


def ingest_metallic_glass() -> Path:
    """AET metallic glass: GitHub Measured_data Projections+Angles."""
    raw_dir = (
        RAW / "github_aet" / "MetallicGlass" / "1_Measured_data"
    )
    proj_mat = raw_dir / "Projections.mat"
    ang_mat = raw_dir / "Angles.mat"
    if not proj_mat.is_file():
        # fallback download
        base = "https://github.com/AET-MetallicGlass/Supplementary-Data-Codes/raw/master/1_Measured_data"
        proj_mat = _curl(f"{base}/Projections.mat", raw_dir / "Projections.mat")
        ang_mat = _curl(f"{base}/Angles.mat", raw_dir / "Angles.mat")

    proj, _ = _load_mat_proj_angles(proj_mat)
    from scipy.io import loadmat

    ad = loadmat(str(ang_mat), squeeze_me=False)
    angles = None
    for k, v in ad.items():
        if k.startswith("__"):
            continue
        angles = _angles_from_nx3(v, proj.shape[0])
        if angles is not None:
            print(
                f"[metallic_glass] angles key={k} [{angles.min():.2f},{angles.max():.2f}]",
                flush=True,
            )
            break
    if angles is None:
        angles = np.linspace(-70, 70, proj.shape[0], dtype=np.float64)
        print("[metallic_glass] WARNING: linspace fallback angles", flush=True)

    out = PUBLIC / "metallic_glass_v1"
    return _write_dataset(
        out=out,
        dataset_id="metallic_glass_v1",
        name="Metallic glass nanoparticle",
        proj=proj,
        angles=np.asarray(angles, dtype=np.float64),
        source="GitHub AET-MetallicGlass/Supplementary-Data-Codes",
        citation="AET Metallic Glass Supplementary-Data-Codes (Measured_data)",
        material="metallic_glass",
        sample_type="nanoparticle",
        description=(
            "Refined/aligned ADF-STEM projections of a metallic glass nanoparticle "
            "(55 frames). No voxel GT."
        ),
    )


def ingest_mea1() -> Path:
    """MEA-1 nanoparticle from AET-MEA-HEA Measured_data."""
    raw = RAW / "mea_hea"
    proj_mat = raw / "exp_proj" / "proj_MEA1.mat"
    ang_mat = raw / "exp_angle" / "angle_MEA1.mat"
    base = "https://github.com/AET-MEA-HEA/Supplementary-Data-Codes/raw/main/1_Measured_data"
    if not proj_mat.is_file():
        proj_mat = _curl(f"{base}/exp_proj/proj_MEA1.mat", proj_mat)
    if not ang_mat.is_file():
        ang_mat = _curl(f"{base}/exp_angle/angle_MEA1.mat", ang_mat)

    proj, _ = _load_mat_proj_angles(proj_mat)
    from scipy.io import loadmat

    ad = loadmat(str(ang_mat), squeeze_me=False)
    angles = None
    for k, v in ad.items():
        if k.startswith("__"):
            continue
        angles = _angles_from_nx3(v, proj.shape[0])
        if angles is not None:
            print(f"[mea1] angles key={k} [{angles.min():.2f},{angles.max():.2f}]", flush=True)
            break
    if angles is None:
        angles = np.linspace(-70, 70, proj.shape[0], dtype=np.float64)
        print("[mea1] WARNING: linspace fallback angles", flush=True)

    out = PUBLIC / "mea1_v1"
    return _write_dataset(
        out=out,
        dataset_id="mea1_v1",
        name="MEA-1 medium-entropy alloy nanoparticle",
        proj=proj,
        angles=np.asarray(angles, dtype=np.float64),
        source="GitHub AET-MEA-HEA/Supplementary-Data-Codes",
        citation="AET-MEA-HEA Supplementary-Data-Codes (Measured_data MEA1)",
        material="MEA",
        sample_type="nanoparticle",
        description=(
            "Aligned experimental projections for MEA-1 medium-entropy alloy "
            "nanoparticle. No voxel GT."
        ),
    )


def ingest_hea1() -> Path:
    """HEA-1 nanoparticle from AET-MEA-HEA Measured_data."""
    raw = RAW / "mea_hea"
    proj_mat = raw / "exp_proj" / "proj_HEA1.mat"
    ang_mat = raw / "exp_angle" / "angle_HEA1.mat"
    base = "https://github.com/AET-MEA-HEA/Supplementary-Data-Codes/raw/main/1_Measured_data"
    if not proj_mat.is_file():
        proj_mat = _curl(f"{base}/exp_proj/proj_HEA1.mat", proj_mat)
    if not ang_mat.is_file():
        ang_mat = _curl(f"{base}/exp_angle/angle_HEA1.mat", ang_mat)

    proj, _ = _load_mat_proj_angles(proj_mat)
    from scipy.io import loadmat

    ad = loadmat(str(ang_mat), squeeze_me=False)
    angles = None
    for k, v in ad.items():
        if k.startswith("__"):
            continue
        angles = _angles_from_nx3(v, proj.shape[0])
        if angles is not None:
            print(f"[hea1] angles key={k} [{angles.min():.2f},{angles.max():.2f}]", flush=True)
            break
    if angles is None:
        angles = np.linspace(-70, 70, proj.shape[0], dtype=np.float64)
        print("[hea1] WARNING: linspace fallback angles", flush=True)

    out = PUBLIC / "hea1_v1"
    return _write_dataset(
        out=out,
        dataset_id="hea1_v1",
        name="HEA-1 high-entropy alloy nanoparticle",
        proj=proj,
        angles=np.asarray(angles, dtype=np.float64),
        source="GitHub AET-MEA-HEA/Supplementary-Data-Codes",
        citation="AET-MEA-HEA Supplementary-Data-Codes (Measured_data HEA1)",
        material="HEA",
        sample_type="nanoparticle",
        description=(
            "Aligned experimental projections for HEA-1 high-entropy alloy "
            "nanoparticle. No voxel GT."
        ),
    )


def ingest_zeolite() -> Path:
    """Kreuz zeolite 360° ET Zenodo package — extract first usable aligned tilt stack."""
    raw_dir = RAW / "zeolite_kreuz"
    zpath = raw_dir / "Kreuz_CSHM_Data_and_Code.zip"
    if not zpath.is_file():
        zpath = _zenodo_download(
            10640758, "Kreuz_CSHM_Data_and_Code.zip", zpath
        )
    extract = raw_dir / "extracted"
    if not extract.exists():
        extract.mkdir(parents=True)
        with zipfile.ZipFile(zpath, "r") as zf:
            zf.extractall(extract)

    # Prefer tilt / projection / aligned stacks
    candidates = []
    for pat in ("*.mat", "*.tif", "*.tiff", "*.mrc", "*.h5", "*.npy"):
        candidates.extend(
            p for p in extract.rglob(pat) if p.is_file() and not p.name.startswith("._")
        )
    print(f"[zeolite] files={len(candidates)} under {extract}", flush=True)

    def _zeolite_rank(p: Path) -> tuple:
        n = p.name.lower()
        parts = {x.lower() for x in p.parts}
        # Prefer experimental Zeolite MRC over Simulated_Phantom / Cu_Lattice
        if "zeolite" in parts and p.suffix.lower() == ".mrc":
            pri = 0
        elif any(s in n for s in ("tilt", "proj", "align", "sinogram", "stack", "serie")):
            pri = 1
        else:
            pri = 2
        return (pri, -p.stat().st_size)

    ranked = sorted(candidates, key=_zeolite_rank)
    proj = angles = None
    last_err = None
    for p in ranked[:40]:
        try:
            if p.suffix.lower() == ".mat":
                proj, angles = _load_mat_proj_angles(p)
            elif p.suffix.lower() in {".tif", ".tiff"}:
                a = _imread_stack(p)
                if a.ndim != 3:
                    continue
                proj = _ensure_nhw(a)
            elif p.suffix.lower() == ".npy":
                a = np.load(str(p))
                if a.ndim != 3:
                    continue
                proj = _ensure_nhw(a)
            elif p.suffix.lower() == ".mrc":
                try:
                    import mrcfile

                    with mrcfile.open(str(p), permissive=True) as mrc:
                        a = np.asarray(mrc.data)
                    if a.ndim != 3:
                        continue
                    proj = _ensure_nhw(a)
                except Exception as exc:
                    last_err = exc
                    continue
            else:
                continue
            print(f"[zeolite] using {p.relative_to(extract)} shape={proj.shape}", flush=True)
            break
        except Exception as exc:
            last_err = exc
            proj = None
    if proj is None:
        raise RuntimeError(f"zeolite: no tilt stack found ({last_err})")
    if angles is None:
        # README: on-axis 360°-ET, tilt range 180° @ 1° step (~180 projections).
        # Stack may be N=181; use inclusive 0..180° linspace matching frame count.
        angles = np.linspace(0.0, 180.0, proj.shape[0], dtype=np.float64)
        print(
            f"[zeolite] WARNING: angles missing; using 0..180° linspace "
            f"(n={proj.shape[0]}) per deposit README",
            flush=True,
        )

    out = PUBLIC / "zeolite_kreuz_v1"
    return _write_dataset(
        out=out,
        dataset_id="zeolite_kreuz_v1",
        name="Zeolite 360° ET (Kreuz)",
        proj=proj,
        angles=np.asarray(angles, dtype=np.float64),
        source="Zenodo 10.5281/zenodo.10640758",
        citation="Kreuz et al.; Zenodo 10.5281/zenodo.10640758",
        material="zeolite",
        sample_type="porous material",
        description=(
            "Zeolite nanotomography package (Kreuz). Prefer aligned/tilt stack from "
            "deposit; angles fall back to uniform 360° if not packaged."
        ),
    )


DATASETS = {
    "co2p": ingest_co2p,
    "fept": ingest_fept,
    "mpea2": ingest_mpea2,
    "ptni": ingest_ptni,
    "batio3": ingest_batio3,
    "pdpt": ingest_pdpt,
    "co3o4": ingest_co3o4,
    "metallic_glass": ingest_metallic_glass,
    "mea1": ingest_mea1,
    "hea1": ingest_hea1,
    "zeolite": ingest_zeolite,
}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--dataset",
        choices=list(DATASETS) + ["all"],
        default="co2p",
    )
    p.add_argument("--all", action="store_true")
    args = p.parse_args()
    keys = list(DATASETS) if (args.all or args.dataset == "all") else [args.dataset]
    for k in keys:
        print(f"\n===== ingest {k} =====", flush=True)
        DATASETS[k]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

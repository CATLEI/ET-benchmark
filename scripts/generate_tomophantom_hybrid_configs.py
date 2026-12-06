"""Write hybrid benchmark YAMLs for the TomoPhantom tilt series.

One file per phantom, laid out like ``configs/hybrid/aligned_model_sm70.yaml``:
the same algorithm roster and workflow block, with every SM-matched condition
(±80/70/60/50/40° at 1°, plus ±70° at 2° and 4°) as its own dataset entry.

Geometry is 256³. The SM70 ``output_to_gt`` axis flips were calibrated on the
512³ aligned model and are not copied.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

REPO = Path(__file__).resolve().parents[1]
OUT_DIR = REPO / "configs" / "hybrid"
N = 256

# (suffix, tilt_abs, step_deg, n_proj, protocol_axis)
CONDITIONS: List[Tuple[str, int, int, int, str]] = [
    ("pm80", 80, 1, 161, "W"),
    ("pm70", 70, 1, 141, "W"),
    ("pm60", 60, 1, 121, "W"),
    ("pm50", 50, 1, 101, "W"),
    ("pm40", 40, 1, 81, "W"),
    ("pm70_step2", 70, 2, 71, "S"),
    ("pm70_step4", 70, 4, 36, "S"),
]

# Discrete grey levels only where the ground truth actually takes those values.
PHANTOMS: List[Dict[str, Any]] = [
    {
        "stem": "tomophantom_foam_ellipsoid",
        "title": "TomoPhantom ellipsoid foam",
        "dart": None,
    },
    {
        "stem": "tomophantom_foam_paraboloid",
        "title": "TomoPhantom paraboloid foam",
        "dart": None,
    },
    {
        "stem": "tomophantom_foam_gaussian",
        "title": "TomoPhantom gaussian foam",
        "dart": None,
    },
    {
        "stem": "tomophantom_sphere",
        "title": "TomoPhantom sphere",
        "dart": {"levels": [0.0, 1.0], "n_gray": 2},
    },
    {
        "stem": "tomophantom_coreshell",
        "title": "TomoPhantom core-shell",
        "dart": {"levels": [0.0, 0.5, 1.0], "n_gray": 3},
    },
    {
        "stem": "tomophantom_rod",
        "title": "TomoPhantom rod",
        "dart": {"levels": [0.0, 1.0], "n_gray": 2},
    },
]


def _resources(cpu: int, memory: str, scass: str, gpu: bool = False) -> Dict[str, Any]:
    block: Dict[str, Any] = {
        "cpu": cpu,
        "memory": memory,
        "gpu": 1 if gpu else False,
        "scass_type": scass,
    }
    return block


def _algorithms(dart: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    tilt = [-80, 80]
    shape = [N, N, N]
    discrete = dart is not None
    levels = (dart or {}).get("levels", [0.0, 1.0])
    n_gray = (dart or {}).get("n_gray", 2)
    return {
        "wbp": {
            "enabled": True,
            "docker_image": "registry.dp.tech/dptech/dp/native/prod-23359/wbp:20261019v1",
            "parameters": {
                "filter_type": "ramp",
                "filter_cutoff": 1.0,
                "Nrecon": N,
                "tilt_range": tilt,
            },
            "resources": _resources(4, "16Gi", "c8_m32_cpu"),
        },
        "astra_fbp": {
            "enabled": True,
            "docker_image": "registry.dp.tech/dptech/dp/native/prod-23359/astra:20261017",
            "parameters": {
                "use_native": True,
                "allow_placeholder": False,
                "astra_algorithm": "FBP_CUDA",
                "filter_type": "ram-lak",
                "tilt_range": tilt,
            },
            "resources": _resources(8, "32Gi", "c16_m62_1 * NVIDIA T4", gpu=True),
        },
        "astra_sirt": {
            "enabled": True,
            "docker_image": "registry.dp.tech/dptech/dp/native/prod-23359/astra:20261017",
            "parameters": {
                "use_native": True,
                "allow_placeholder": False,
                "astra_algorithm": "SIRT3D_CUDA",
                "astra_algorithm_fallbacks": [],
                "astra_niter": 50,
                "astra_vol_shape": shape,
                "tilt_range": tilt,
            },
            "resources": _resources(8, "32Gi", "c16_m62_1 * NVIDIA T4", gpu=True),
        },
        "tigre_sirt": {
            "enabled": True,
            "docker_image": "registry.dp.tech/dptech/dp/native/prod-23359/tigre:20261027",
            "parameters": {
                "use_native": True,
                "allow_placeholder": False,
                "tigre_algorithm": "sirt",
                "tigre_niter": 50,
                "nVoxel": shape,
                "tilt_range": tilt,
            },
            "resources": _resources(8, "32Gi", "c16_m62_1 * NVIDIA T4", gpu=True),
        },
        "tvm": {
            "enabled": True,
            "docker_image": "registry.dp.tech/dptech/dp/native/prod-23359/tvm:20261107",
            "parameters": {
                "use_native": True,
                "allow_placeholder": False,
                "tvm_niter": 50,
                "tvm_tviter": 10,
                "tvm_alpha": 0.001,
                "nVoxel": shape,
                "tilt_range": tilt,
            },
            "resources": _resources(8, "32Gi", "c16_m62_1 * NVIDIA T4", gpu=True),
        },
        "dart": {
            "enabled": discrete,
            "docker_image": "registry.dp.tech/dptech/dp/native/prod-23359/discrete:20261107",
            "parameters": {
                "use_native": True,
                "allow_placeholder": False,
                "discrete_method": "dart",
                "dart_gray_levels": levels,
                "dart_algebraic": "SIRT_CUDA",
                "dart_init_iters": 80,
                "dart_outer_iters": 30,
                "dart_inner_iters": 5,
                "dart_connectivity": 8,
                "dart_random": 0.1,
                "dart_seed": 0,
                "dart_smooth_sigma": 0.5,
                "tilt_range": tilt,
            },
            "resources": _resources(8, "32Gi", "c16_m62_1 * NVIDIA T4", gpu=True),
        },
        "tvr_dart": {
            "enabled": discrete,
            "docker_image": "registry.dp.tech/dptech/dp/native/prod-23359/discrete:20261107",
            "parameters": {
                "use_native": True,
                "allow_placeholder": False,
                "discrete_method": "tvr_dart",
                "tvr_n_gray": n_gray,
                "tvr_lambda": 5,
                "tvr_huber_epsilon": 1.0e-4,
                "tvr_init_sirt_iters": 80,
                "tvr_estimate_iters": 30,
                "tvr_niter": 80,
                "tvr_sharpness": 2,
                "tilt_range": tilt,
            },
            "resources": _resources(8, "32Gi", "c16_m62_1 * NVIDIA T4", gpu=True),
        },
        "genfire": {
            "enabled": True,
            "docker_image": "registry.dp.tech/dptech/dp/native/prod-23359/genfire:20261111",
            "parameters": {
                "use_native": True,
                "allow_placeholder": False,
                "genfire_num_iterations": 100,
                "genfire_oversampling_ratio": 2,
                "genfire_gridding_method": "FFT",
                "tilt_range": tilt,
            },
            "resources": _resources(16, "32Gi", "c16_m32_cpu"),
        },
        "deepdewedge": {
            "enabled": True,
            "docker_image": "registry.dp.tech/dptech/dp/native/prod-23359/deepdewedge:20261124",
            "parameters": {
                "use_native": True,
                "allow_placeholder": False,
                "ddw_pipeline": True,
                "ddw_num_epochs": 1000,
                "tilt_range": tilt,
            },
            "resources": _resources(8, "64Gi", "1 * NVIDIA L20_48g", gpu=True),
        },
        "isonet": {
            "enabled": True,
            "docker_image": "registry.dp.tech/dptech/dp/native/prod-23359/isonet:20261111",
            "parameters": {
                "use_native": True,
                "allow_placeholder": False,
                "isonet_pipeline": True,
                "isonet_pixel_size": 10.0,
                "isonet_iterations": 5,
                "isonet_number_subtomos": 100,
                "tilt_range": tilt,
            },
            "resources": _resources(8, "64Gi", "1 * NVIDIA L20_48g", gpu=True),
        },
        "wucon": {
            "enabled": True,
            "docker_image": "registry.dp.tech/dptech/dp/native/prod-23359/wucon:20261124",
            "parameters": {
                "use_native": True,
                "allow_placeholder": False,
                "wucon_pipeline": True,
                "wucon_recon_subset": False,
                "wucon_n_epochs_mid": 50,
                "wucon_n_epochs_all": 20,
                "wucon_case_id": 90,
                "tilt_range": tilt,
            },
            "resources": _resources(8, "64Gi", "1 * NVIDIA L20_48g", gpu=True),
        },
    }


def _datasets(stem: str) -> Dict[str, Any]:
    datasets: Dict[str, Any] = {}
    for suffix, alpha, step, n_proj, axis in CONDITIONS:
        folder = f"{stem}_{suffix}_v1"
        key = f"{stem}_{suffix}"
        datasets[key] = {
            "enabled": True,
            "path": f"./data/datasets/simulated/{folder}/raw/tilt_series.hspy",
            "format": "hyperspy",
            "ground_truth_path": f"./data/datasets/simulated/{folder}/ground_truth/volume.hspy",
            "metadata": {
                "variant": key,
                "dataset_id": folder,
                "type": "simulated",
                "has_ground_truth": True,
                "protocol_axis": axis,
                "tilt_range": [-alpha, alpha],
                "missing_wedge_angle": alpha,
                "missing_wedge_deg": 180 - 2 * alpha,
                "angular_step_deg": step,
                "num_projections": n_proj,
                "projection_shape": [n_proj, N, N],
                "gt_shape": [N, N, N],
                "source": "TomoPhantom (Kazantsev et al., SoftwareX 2018)",
            },
        }
    return datasets


def _config(phantom: Dict[str, Any]) -> Dict[str, Any]:
    stem = phantom["stem"]
    return {
        "datasets": _datasets(stem),
        "algorithms": _algorithms(phantom["dart"]),
        "evaluation": {
            "metrics": [
                "psnr",
                "ssim",
                "mse",
                "r2",
                "elongation",
                "fsc_resolution_px",
                "edge_rise_px",
                "dice",
                "hausdorff95_px",
                "porosity_abs_error",
                "psd_wasserstein_px",
                "ssa_rel_error",
                "void_cc_fraction_abs_error",
                "percolation_mismatch",
            ],
            "align_reconstruction": False,
            "align_target_shape": [N, N, N],
        },
        "workflow": {
            "name": f"{stem.replace('_', '-')}-protocol",
            "type": "baseline_benchmark",
            "output_dir": "./results",
            "execution_mode": "hybrid",
            "parallelism": 11,
            "continue_on_algorithm_failure": True,
        },
        "runtime_profiles": {
            "cpu_sirt_default": {
                "backend": "cpu_sirt",
                "threads": 16,
                "iterations": 30,
                "dtype": "float32",
            }
        },
        "dataset_profiles": {
            "S": {"runtime_profile": "cpu_sirt_default"},
            "M": {"runtime_profile": "cpu_sirt_default"},
            "L": {"runtime_profile": "cpu_sirt_default"},
        },
        "policy": {
            "default_runtime_profile": "cpu_sirt_default",
            "execution_policy": {
                "max_retries": 0,
                "oom_fallback_backend": "cpu_sirt",
                "oom_fallback_overrides": {"use_native": False},
            },
        },
        "dflow": {
            "mode": "remote",
            "host": "https://workflows.deepmodeling.com",
            "k8s_api_server": "https://workflows.deepmodeling.com",
            "namespace": "argo",
            "token": "",
            "s3_repo_key": "oss-bohrium",
            "s3_repo_type": "oss",
            "s3_repo": {"oss": {}},
            "s3_storage_client": "dflow.plugins.bohrium.TiefblueClient",
            "bohrium_username": "",
            "bohrium_password": "",
            "bohrium_project_id": "3407188",
            "s3_access_key": "",
            "bohrium_job_group": True,
            "force_scass_for_all_algorithms": True,
            "default_scass_type": "c16_m32_cpu",
        },
    }


def _header(phantom: Dict[str, Any]) -> str:
    stem = phantom["stem"]
    discrete = (
        "DART / TVR-DART enabled; grey levels match this phantom's ground truth."
        if phantom["dart"]
        else "DART / TVR-DART disabled: ground truth is continuous, not a few grey levels."
    )
    return (
        f"# {phantom['title']} — hybrid benchmark, SM condition set\n"
        "# --------------------------------------------------------------------------\n"
        "# Same layout as configs/hybrid/aligned_model_sm70.yaml.\n"
        "# Conditions: ±80/70/60/50/40° at 1° (axis W) and ±70° at 2°/4° (axis S).\n"
        "# Angles at runtime come from each tilt series' HyperSpy TEM.tilt_series.\n"
        "# Algorithm tilt_range [-80, 80] is only the fallback.\n"
        "# Grid is 256³. SM70 output_to_gt flips are not copied.\n"
        f"# {discrete}\n"
        "#\n"
        f"# Usage:\n"
        f"#   et-dflow benchmark configs/hybrid/{stem}.yaml --output-dir ./results\n"
        "\n"
    )


def write_all() -> List[Path]:
    written: List[Path] = []
    for phantom in PHANTOMS:
        path = OUT_DIR / f"{phantom['stem']}.yaml"
        body = yaml.safe_dump(_config(phantom), sort_keys=False, allow_unicode=True)
        path.write_text(_header(phantom) + body, encoding="utf-8")
        written.append(path)
    return written


def main() -> None:
    for path in write_all():
        print(f"[ok] {path.relative_to(REPO)}", flush=True)


if __name__ == "__main__":
    main()

"""
dflow workflow for baseline benchmark.

Executes multiple algorithms in parallel Docker containers and evaluates results.
Supports multiple datasets in one Workflow.submit() (dataset × algorithm fan-out).
"""

import json
import re
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from dflow import Workflow, Step, Steps, upload_artifact
from dflow.python import OPIO
from dflow.plugins.dispatcher import PythonOPTemplate
from et_dflow.infrastructure.workflows.ops.data_preparation_op import DataPreparationOP
from et_dflow.infrastructure.workflows.ops.algorithm_execution_op import AlgorithmExecutionOP
from et_dflow.infrastructure.workflows.ops.evaluation_op import EvaluationOP
from et_dflow.infrastructure.workflows.ops.comparison_op import ComparisonOP
from et_dflow.infrastructure.workflows.ops.export_results_op import ExportResultsOP
from et_dflow.infrastructure.workflows.ops.preprocessing_evaluation_op import PreprocessingEvaluationOP
from et_dflow.infrastructure.workflows.dflow_config import configure_dflow
from et_dflow.infrastructure.workflows.dflow_repo_stub import bohr_workflow_kwargs



def _sanitize_step_segment(name: str) -> str:
    # Argo step names are stricter than file paths: use only lowercase
    # alphanumerics and '-'.
    s = str(name).lower()
    s = re.sub(r"[^a-z0-9-]+", "-", s)
    s = s.strip("-") or "x"
    return s[:80]


def _scass_type(resources: Dict[str, Any]) -> str:
    return str((resources or {}).get("scass_type") or "").strip()


def _disk_size_gb(resources: Dict[str, Any]) -> Optional[int]:
    """Bohrium container system-disk size in GB (``disk_size`` / ``disk_gb``).

    Platform FAQ: system disk stores packages + typical ``/tmp`` work; max ~100 GB.
    """
    raw = (resources or {}).get("disk_size")
    if raw is None:
        raw = (resources or {}).get("disk_gb")
    if raw is None or str(raw).strip() == "":
        return None
    try:
        value = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "resources.disk_size/disk_gb must be an integer GB, got %r" % (raw,)
        ) from exc
    if value <= 0:
        raise ValueError("resources.disk_size/disk_gb must be > 0, got %s" % value)
    return value


def _dflow_section(config: Dict[str, Any]) -> Dict[str, Any]:
    section = config.get("dflow") or {}
    return section if isinstance(section, dict) else {}


def _bohrium_job_group_enabled(config: Dict[str, Any]) -> bool:
    """Default true: one Bohrium job group per benchmark submit when using scass."""
    val = _dflow_section(config).get("bohrium_job_group", True)
    if isinstance(val, str):
        return val.strip().lower() not in ("0", "false", "no", "off")
    return bool(val)


def _force_scass_for_all_algorithms(config: Dict[str, Any]) -> bool:
    """Default true: fill missing scass_type so CPU algorithms join the job group."""
    val = _dflow_section(config).get("force_scass_for_all_algorithms", True)
    if isinstance(val, str):
        return val.strip().lower() not in ("0", "false", "no", "off")
    return bool(val)


def _default_scass_type(config: Dict[str, Any]) -> str:
    raw = _dflow_section(config).get("default_scass_type") or "c16_m32_cpu"
    return str(raw).strip() or "c16_m32_cpu"


def _resources_with_scass(
    resources: Optional[Dict[str, Any]],
    config: Dict[str, Any],
) -> Dict[str, Any]:
    """Copy resources; optionally fill scass_type from dflow.default_scass_type."""
    out = dict(resources or {})
    if _scass_type(out):
        return out
    if not _force_scass_for_all_algorithms(config):
        return out
    out["scass_type"] = _default_scass_type(config)
    return out


def _bohrium_job_name(workflow_name: str, ds_key: str, alg_name: str) -> str:
    """Readable Bohrium job_name; keep underscores (unlike Argo step names)."""

    def _seg(raw: str) -> str:
        s = str(raw).strip().lower()
        s = re.sub(r"[^a-z0-9_-]+", "-", s)
        return s.strip("-_") or "x"

    parts = [_seg(workflow_name), _seg(ds_key), _seg(alg_name)]
    return "-".join(p for p in parts if p)[:120]


def _create_bohrium_job_group(group_name: str, config: Dict[str, Any]) -> int:
    """Create one Bohrium job group on the submitter; return numeric groupId."""
    project_id = _bohrium_project_id(config)
    # Ensure AccessKey is resolvable before create_job_group (uses bohrium.config).
    access_key = _bohrium_access_key()
    from dflow.plugins import bohrium as bohrium_plugin
    from et_dflow.infrastructure.workflows.dflow_config import ensure_argo_auth_headers

    if not bohrium_plugin.config.get("access_key"):
        bohrium_plugin.config["access_key"] = access_key
    bohrium_plugin.config["project_id"] = str(project_id)
    group_id = bohrium_plugin.create_job_group(group_name)
    # dflow may use the ticket only for this POST; persist onto Argo http_headers.
    ensure_argo_auth_headers(require=False)
    return int(group_id)


def _algorithm_container_resources(
    resources: Dict[str, Any],
) -> Tuple[Optional[Dict[str, str]], Optional[Dict[str, str]]]:
    """Map algorithm resources to the pod spec.

    A Bohrium ``scass_type`` is sent by :func:`_bohrium_machine_executor` and
    selects the machine, including GPU. cpu, memory, and ``nvidia.com/gpu``
    are omitted in that case. Bohrium rejects ``nvidia.com/gpu``
    (``The specified parameter Gpu is not valid``).
    """
    if not resources or _scass_type(resources):
        return None, None
    req: Dict[str, str] = {
        "cpu": str(resources.get("cpu", 2)),
        "memory": str(resources.get("memory", "4Gi")),
    }
    gpu = resources.get("gpu", 0)
    if isinstance(gpu, str) and gpu.strip().isdigit():
        gpu_count = int(gpu.strip())
    elif isinstance(gpu, bool):
        gpu_count = int(gpu)
    elif isinstance(gpu, int):
        gpu_count = gpu
    else:
        gpu_count = 0
    if gpu_count > 0:
        req["nvidia.com/gpu"] = str(gpu_count)
    return req, dict(req)


def _access_key_from_mapping(value: Any) -> str:
    if isinstance(value, dict):
        for name in ("access_key", "accessKey", "ACCESS_KEY"):
            found = value.get(name)
            if isinstance(found, str) and found.strip():
                return found.strip()
        for child in value.values():
            found = _access_key_from_mapping(child)
            if found:
                return found
    return ""


def _access_key_from_file(path: Path) -> str:
    if not path.is_file():
        return ""
    text = path.read_text(encoding="utf-8", errors="replace")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        data = None
    if data is None:
        try:
            import yaml
        except ImportError:
            return ""
        data = yaml.safe_load(text)
    return _access_key_from_mapping(data)


def _bohrium_access_key() -> str:
    """AccessKey from the submitter. The dispatcher pod has no Bohrium login."""
    import os

    try:
        from dflow.plugins.bohrium import config as bohrium_config
    except ImportError:
        bohrium_config = {}
    candidates = [
        bohrium_config.get("access_key") if isinstance(bohrium_config, dict) else None,
        os.getenv("BOHRIUM_ACCESS_KEY"),
        os.getenv("ACCESS_KEY"),
    ]
    for value in candidates:
        if isinstance(value, str) and value.strip():
            return value.strip()
    home = Path.home()
    for path in (
        home / ".bohr-cli" / "config.yaml",
        home / ".bohriumconfig",
        home / ".bohrium" / "config.yaml",
    ):
        found = _access_key_from_file(path)
        if found:
            return found
    raise ValueError(
        "Bohrium AccessKey is required when resources.scass_type is set. "
        "Export BOHRIUM_ACCESS_KEY on the submitter. "
        "Create the key at https://bohrium.dp.tech/settings ."
    )


def _bohrium_project_id(config: Dict[str, Any]) -> str:
    """Resolve project id: YAML → env → bohrium.config (non-empty wins)."""
    import os

    dflow_section = _dflow_section(config)
    candidates = [
        dflow_section.get("bohrium_project_id"),
        os.getenv("BOHRIUM_PROJECT_ID"),
    ]
    try:
        from dflow.plugins.bohrium import config as bohrium_config

        if isinstance(bohrium_config, dict):
            candidates.append(bohrium_config.get("project_id"))
    except ImportError:
        pass
    for value in candidates:
        if value is None:
            continue
        text = str(value).strip()
        if text:
            return text
    raise ValueError(
        "dflow.bohrium_project_id (or env BOHRIUM_PROJECT_ID) is required "
        "to create a Bohrium job group / submit scass jobs"
    )


def _bohrium_machine_executor(
    docker_image: str,
    resources: Dict[str, Any],
    project_id: Any,
    *,
    job_group_id: Optional[int] = None,
    job_name: Optional[str] = None,
) -> Any:
    """Dispatcher that submits one Bohrium job during ``workflow.submit()``.

    ``machine_type`` is the yaml ``scass_type`` and becomes the job ``scassType``.
    When ``job_group_id`` is set, all jobs in one benchmark share that group.
    """
    scass_type = _scass_type(resources)
    if not scass_type:
        return None
    if project_id is None or str(project_id).strip() == "":
        raise ValueError(
            "dflow.bohrium_project_id is required when resources.scass_type is set"
        )
    access_key = _bohrium_access_key()
    # Without private_key_file, this dflow build always adds a hostPath volume
    # at private_key_host_path. OpenAPI jobs do not use the key.
    key_path = Path(tempfile.gettempdir()) / "et-dflow-dispatcher-placeholder.key"
    key_path.write_text("placeholder\n", encoding="utf-8")
    from dflow.plugins.dispatcher import DispatcherExecutor

    return _construct_dispatcher_executor(
        DispatcherExecutor,
        _dispatcher_executor_arguments(
            docker_image=docker_image,
            scass_type=scass_type,
            project_id=int(project_id),
            access_key=access_key,
            private_key_file=str(key_path),
            job_group_id=job_group_id,
            job_name=job_name,
            disk_size=_disk_size_gb(resources),
        ),
        access_key=access_key,
        project_id=int(project_id),
    )


def _bohriumconfig_preamble(access_key: str, project_id: int) -> str:
    """Python that runs before Machine.load_from_dict inside the dispatcher pod.

    That image's OpenAPI context calls ``Client()`` with no arguments. The SDK
    then reads ``~/.bohriumconfig`` with ``configparser``. The file it writes
    itself is INI, not JSON::

        [Credentials]
        accessKey=...

    A missing file makes it call ``input()``. A JSON file raises
    ``MissingSectionHeaderError``. The access_key in the machine dict is ignored.
    ``project_id`` stays in the machine dict; this file only carries the key.

    The same image's ``write_home_file`` then opens
    ``~/.dpdispatcher/dp_cloud_server/<hash>.json`` without creating the
    directory.
    """
    del project_id  # machine_dict carries the project; this SDK file does not
    ini = (
        "[Credentials]\n"
        "baseUrl=https://openapi.dp.tech\n"
        "accessKey=%s\n"
    ) % access_key
    return (
        "import os as _et_os\n"
        "_et_cfg = %s\n"
        "_et_home = _et_os.path.expanduser('~')\n"
        "_et_os.makedirs(_et_home, exist_ok=True)\n"
        "_et_os.makedirs(_et_os.path.join(_et_home, '.dpdispatcher', 'dp_cloud_server'), exist_ok=True)\n"
        "for _et_name in ('.bohriumconfig', '.brmconfig'):\n"
        "    with open(_et_os.path.join(_et_home, _et_name), 'w', encoding='utf-8') as _et_f:\n"
        "        _et_f.write(_et_cfg)\n"
    ) % json.dumps(ini)


def _dispatcher_executor_arguments(
    docker_image: str,
    scass_type: str,
    project_id: int,
    access_key: str,
    private_key_file: str,
    job_group_id: Optional[int] = None,
    job_name: Optional[str] = None,
    disk_size: Optional[int] = None,
) -> Dict[str, Any]:
    """Arguments for DispatcherExecutor. ``pre_script`` is optional on old dflow."""
    remote_profile: Dict[str, Any] = {
        "project_id": project_id,
        "machine_type": scass_type,
        "image_address": docker_image,
        "platform": "ali",
        "access_key": access_key,
    }
    if job_name:
        remote_profile["job_name"] = str(job_name)
    if job_group_id is not None:
        # Web 任务组 id from create_job_group. OpenAPI job.create sends it as
        # bohrGroupId. jobGroupId is a different CLI id and does not group the UI.
        remote_profile["bohr_job_group_id"] = int(job_group_id)
        remote_profile["job_group_id"] = int(job_group_id)
    if disk_size is not None:
        # Bohrium Job.insert ``disk_size`` (GB). Upstream OpenAPI wrapper may
        # omit it; ``_et_patch_job_group`` injects it on insert.
        remote_profile["disk_size"] = int(disk_size)
    return {
        "private_key_file": private_key_file,
        "pre_script": _bohriumconfig_preamble(access_key, project_id),
        "machine_dict": {
            "batch_type": "OpenAPI",
            "context_type": "OpenAPI",
            "remote_profile": remote_profile,
        },
    }


_JOB_GROUP_PATCH = """
def _et_patch_job_group(machine):
    rp = getattr(machine, "remote_profile", None) or {}
    if not isinstance(rp, dict):
        rp = {}
    gid = rp.get("bohr_job_group_id") or rp.get("job_group_id")
    disk_size = rp.get("disk_size")
    if not gid and disk_size is None:
        return machine
    if gid:
        gid = int(gid)

    def _bind(job):
        if job is None or getattr(job, "_et_grouped", False):
            return
        if gid and hasattr(job, "create"):
            _orig_create = job.create
            def _create(*_a, **_kw):
                _kw = dict(_kw)
                # upload_job may pass group_id positionally; keep only project_id, name.
                if len(_a) >= 3:
                    _a = tuple(_a[:2])
                # SDK Job.create maps group_id -> bohrGroupId (web 任务组).
                _kw["group_id"] = gid
                return _orig_create(*_a, **_kw)
            job.create = _create
        if hasattr(job, "insert") and (gid or disk_size is not None):
            _orig_insert = job.insert
            def _insert(*_a, **_kw):
                _kw = dict(_kw)
                if gid:
                    # camelized to bohrJobGroupId. Do not send jobGroupId.
                    _kw["bohr_job_group_id"] = gid
                if disk_size is not None and "disk_size" not in _kw:
                    _kw["disk_size"] = int(disk_size)
                return _orig_insert(*_a, **_kw)
            job.insert = _insert
        try:
            job._et_grouped = True
        except Exception:
            pass

    ctx = getattr(machine, "context", None)
    if ctx is not None:
        if gid:
            try:
                ctx.jgid = gid
            except Exception:
                pass
        _bind(getattr(ctx, "job", None))
    _bind(getattr(machine, "job", None))
    return machine
"""


def _inject_job_group_patch(script: str) -> str:
    """After Machine.load_from_dict, attach jobs to the pre-created web 任务组.

    OpenAPI ``upload_job`` calls ``context.job.create(group_id=context.jgid)``.
    ``jgid`` starts unset, so each algorithm pod creates its own 任务组 named
    after ``job_name``. ``Job.insert(job_group_id=...)`` runs later and does
    not move that group.
    """
    if "_et_patch_job_group" in script:
        return script
    marker = "machine = Machine.load_from_dict"
    idx = script.find(marker)
    if idx < 0:
        return script
    line_end = script.find("\n", idx)
    if line_end < 0:
        line_end = len(script)
    load_line = script[idx:line_end]
    patched_load = (
        _JOB_GROUP_PATCH
        + "\n"
        + load_line
        + "\nmachine = _et_patch_job_group(machine)"
    )
    return script[:idx] + patched_load + script[line_end:]


def _with_bohriumconfig_render(executor_cls: Any) -> Any:
    """Prepend the config write to whatever script dflow's render produces.

    Older builds store ``pre_script`` but never insert it, so ``Client()`` still
    runs before the file exists. Also bind OpenAPI job.create to the shared 任务组.
    """

    class BohriumJobExecutor(executor_cls):
        def render(self, template):
            rendered = super().render(template)
            preamble = _bohriumconfig_preamble(
                self._et_access_key,
                self._et_project_id,
            )
            script = getattr(rendered, "script", None) or ""
            if "_et_cfg = " not in script:
                script = preamble + script
            script = _inject_job_group_patch(script)
            rendered.script = script
            return rendered

    BohriumJobExecutor.__name__ = executor_cls.__name__
    return BohriumJobExecutor


def _construct_dispatcher_executor(
    executor_cls: Any,
    arguments: Dict[str, Any],
    access_key: str,
    project_id: int,
) -> Any:
    """Call executor_cls with only parameters that this dflow build accepts."""
    import inspect

    bound = _with_bohriumconfig_render(executor_cls)
    params = inspect.signature(executor_cls).parameters
    accepts_var_kw = any(
        item.kind == inspect.Parameter.VAR_KEYWORD for item in params.values()
    )
    supported = arguments if accepts_var_kw else {
        key: value for key, value in arguments.items() if key in params
    }
    executor = bound(**supported)
    executor._et_access_key = access_key
    executor._et_project_id = project_id
    return executor


def _volume_host_path(volume: Any) -> Any:
    host_path = getattr(volume, "host_path", None)
    if host_path is None and isinstance(volume, dict):
        host_path = volume.get("hostPath") or volume.get("host_path")
    return host_path


def _strip_host_path_volumes(template: Any) -> None:
    """Drop hostPath volumes. Virtual-kubelet rejects that parameter."""
    volumes = getattr(template, "volumes", None)
    if not volumes:
        return
    removed_names = set()
    kept = []
    for volume in volumes:
        if _volume_host_path(volume):
            name = getattr(volume, "name", None)
            if name is None and isinstance(volume, dict):
                name = volume.get("name")
            if name:
                removed_names.add(name)
            continue
        kept.append(volume)
    template.volumes = kept
    if not removed_names:
        return
    mounts = getattr(template, "mounts", None)
    if not mounts:
        return
    template.mounts = [
        mount for mount in mounts
        if getattr(mount, "name", None) not in removed_names
        and not (isinstance(mount, dict) and mount.get("name") in removed_names)
    ]


def _echo_container_log(alg_dir: Path, ds_key: str, alg_name: str) -> None:
    """Print the container log so the CLI tee copies it into benchmark.log."""
    text = ""
    log_path = alg_dir / "algorithm.log"
    if log_path.is_file():
        text = log_path.read_text(encoding="utf-8", errors="replace")
    else:
        meta_path = alg_dir / "execution_metadata.json"
        if meta_path.is_file():
            try:
                data = json.loads(meta_path.read_text(encoding="utf-8"))
                text = str(data.get("algorithm_log") or "")
            except (OSError, json.JSONDecodeError, TypeError):
                text = ""
    label = f"{ds_key}/{alg_name}"
    if not text.strip():
        print(f"[et-dflow] {label}: no container log in downloaded artifacts")
        return
    print(f"[et-dflow] ===== container log {label} =====")
    print(text.rstrip())
    print(f"[et-dflow] ===== end container log {label} =====")


def _echo_logs_under(root: Path) -> None:
    seen: set[Path] = set()
    for log_path in sorted(root.rglob("algorithm.log")):
        seen.add(log_path.parent.resolve())
        rel = log_path.parent.relative_to(root)
        _echo_container_log(log_path.parent, str(rel), log_path.parent.name)
    for meta_path in sorted(root.rglob("execution_metadata.json")):
        if meta_path.parent.resolve() in seen:
            continue
        rel = meta_path.parent.relative_to(root)
        _echo_container_log(meta_path.parent, str(rel), meta_path.parent.name)


def _step_text_fields(step) -> str:
    chunks: List[str] = []
    for attr in ("message", "msg", "error"):
        val = getattr(step, attr, None)
        if isinstance(val, str) and val.strip():
            chunks.append(val.rstrip())
    getter = getattr(step, "get", None)
    if callable(getter):
        for key in ("message", "msg", "error"):
            try:
                val = getter(key)
            except Exception:
                continue
            if isinstance(val, str) and val.strip() and val.rstrip() not in chunks:
                chunks.append(val.rstrip())
    outputs = getattr(step, "outputs", None)
    params = getattr(outputs, "parameters", None) if outputs is not None else None
    if isinstance(params, dict):
        for key in ("message", "error", "dflow_exception"):
            val = params.get(key)
            text = getattr(val, "value", val)
            if isinstance(text, str) and text.strip() and text.rstrip() not in chunks:
                chunks.append(text.rstrip())
    return "\n".join(chunks)


def _download_failed_step_logs(step, dest: Path) -> None:
    """Download algorithm.log from a failed step when dflow saved it before the raise."""
    import shutil
    from tempfile import TemporaryDirectory

    outputs = getattr(step, "outputs", None)
    artifacts = getattr(outputs, "artifacts", None) if outputs is not None else None
    if not isinstance(artifacts, dict):
        print("[et-dflow] failed step has no output artifacts")
        return
    print("[et-dflow] failed step artifact keys: %s" % sorted(artifacts))
    try:
        from dflow import download_artifact
    except Exception as exc:
        print(f"[et-dflow] cannot import download_artifact: {exc}")
        return
    dest.mkdir(parents=True, exist_ok=True)
    for key, target_name in (
        ("algorithm_log", "algorithm.log"),
        ("execution_metadata", "execution_metadata.json"),
    ):
        if key not in artifacts:
            continue
        try:
            with TemporaryDirectory() as tmp:
                downloaded = download_artifact(artifacts[key], path=tmp)
                if not downloaded:
                    print(f"[et-dflow] failed-step download returned nothing for {key}")
                    continue
                path = Path(downloaded[0])
                if path.is_file():
                    shutil.copy2(path, dest / target_name)
                elif path.is_dir():
                    suffix = ".json" if key == "execution_metadata" else ".log"
                    copied = False
                    for child in path.rglob("*"):
                        if child.is_file() and child.suffix.lower() in {suffix, ".txt"}:
                            shutil.copy2(child, dest / target_name)
                            copied = True
                            break
                    if not copied:
                        print(f"[et-dflow] no {suffix} file under failed-step artifact {key}")
        except Exception as exc:
            print(f"[et-dflow] download failed-step {key} failed: {exc}")
    _echo_container_log(dest, "failed", dest.name)


def _report_failed_steps(workflow, run_dir: Optional[Path] = None) -> None:
    """Surface failed remote steps into the master log (benchmark.log)."""
    for phase in ("Failed", "Error"):
        try:
            steps = workflow.query_step(phase=phase) or []
        except Exception as exc:
            print(f"[et-dflow] query_step phase={phase} failed: {exc}")
            continue
        for step in steps:
            name = _step_display_name(step)
            print(
                f"[et-dflow] Step failed: {name} phase={phase} "
                f"type={getattr(step, 'type', None)} id={getattr(step, 'id', None)}"
            )
            text = _step_text_fields(step)
            if text:
                print(text)
            else:
                print("[et-dflow] failed step has no message field")
            if run_dir is not None:
                safe = re.sub(r"[^A-Za-z0-9._-]+", "-", name or "unknown-step")[:120]
                _download_failed_step_logs(step, Path(run_dir) / "failed_steps" / safe)


def _hybrid_data_root(run_dir: Path) -> Path:
    """Hybrid run layout root: ``<run_dir>/data`` (per-dataset tree lives here)."""
    return run_dir / "data"


def _hybrid_prepared_data_dir(run_dir: Path, ds_key: str) -> Path:
    """``<run_dir>/data/<dataset>/prepared_data/`` — prepared + GT mirrors."""
    return _hybrid_data_root(run_dir) / _sanitize_step_segment(ds_key) / "prepared_data"


def _hybrid_dataset_alg_dir(run_dir: Path, ds_key: str, alg_name: str) -> Path:
    """``<run_dir>/data/<dataset>/<algorithm>/`` — reconstructions, eval, metadata."""
    return (
        _hybrid_data_root(run_dir)
        / _sanitize_step_segment(ds_key)
        / _sanitize_step_segment(alg_name)
    )


def _algorithm_step_name(ds_key: str, alg_name: str) -> str:
    return f"algorithm-{_sanitize_step_segment(ds_key)}-{_sanitize_step_segment(alg_name)}"


def _step_display_name(step: Any) -> str:
    return str(getattr(step, "displayName", None) or getattr(step, "name", None) or "")


def _match_expected_step_display(expected: str, step: Any) -> bool:
    """
    Match dflow/Argo step displayName to our constructed algorithm step name.

    Primary path uses query_step(name=expected); some clusters expose a prefixed
    or dotted displayName, so we fall back to the same rules as dflow's match()
    plus a few safe suffix/segment patterns.
    """
    dn = _step_display_name(step)
    if not dn:
        return False
    if dn == expected:
        return True
    if dn.find(expected + "(") == 0:
        return True
    if dn.endswith(expected):
        return True
    if "." in dn and dn.split(".")[-1] == expected:
        return True
    return False


def _pick_algorithm_pod_step(candidates: List[Any]) -> Any:
    if len(candidates) == 1:
        return candidates[0]
    pods = [s for s in candidates if getattr(s, "type", None) == "Pod"]
    if len(pods) == 1:
        return pods[0]
    return candidates[-1]


def _derive_reconstruction_npy_tif_from_hspy(alg_dir: Path) -> None:
    """
    After hybrid download, ensure .tif (and optionally .npy) beside reconstruction.hspy.

    ``WRITE_RECONSTRUCTION_NPY`` defaults False — keep .hspy + .tif only.
    TIFF: 2D → single page; 3D+ → ImageJ hyperstack (Z,Y,X) for Fiji/ImageJ.
    """
    from et_dflow.infrastructure.utils.reconstruction_naming import WRITE_RECONSTRUCTION_NPY

    hspy_path = alg_dir / "reconstruction.hspy"
    if not hspy_path.is_file():
        return
    npy_path = alg_dir / "reconstruction.npy"
    tif_path = alg_dir / "reconstruction.tif"
    need_npy = WRITE_RECONSTRUCTION_NPY and not npy_path.is_file()
    need_tif = not tif_path.is_file()
    if not need_npy and not need_tif:
        return
    try:
        import numpy as np
        import tifffile

        if npy_path.is_file() and WRITE_RECONSTRUCTION_NPY:
            data = np.load(str(npy_path))
        else:
            import hyperspy.api as hs

            sig = hs.load(str(hspy_path))
            data = np.asarray(sig.data, dtype=np.float32)
            if need_npy:
                np.save(str(npy_path), data)
                print(
                    f"[et-dflow] Wrote {npy_path.name} from {hspy_path.name} "
                    "(derived locally; use artifact copy when available)."
                )
        if need_tif:
            if data.ndim == 2:
                tifffile.imwrite(str(tif_path), data)
                print(f"[et-dflow] Wrote {tif_path.name} (2D, shape={data.shape}).")
            elif data.ndim == 3:
                # ImageJ-compatible stack: one slice per page (Z, Y, X).
                tifffile.imwrite(str(tif_path), data, imagej=True)
                print(
                    f"[et-dflow] Wrote {tif_path.name} (3D stack Z×Y×X={data.shape}, ImageJ hyperstack)."
                )
            elif data.ndim == 4:
                # e.g. (tilt, z, y, x) — write as 3D by taking first index or flatten
                vol = np.asarray(data[0], dtype=np.float32)
                tifffile.imwrite(str(tif_path), vol, imagej=True)
                print(
                    f"[et-dflow] Wrote {tif_path.name} (used first 4D index, 3D volume shape={vol.shape})."
                )
            else:
                print("[et-dflow] Skip reconstruction.tif: unsupported array ndim.")
    except Exception as e:
        print(f"[et-dflow] Could not derive .tif/.npy from reconstruction.hspy: {e}")


def _write_descriptive_reconstruction_aliases(alg_dir: Path) -> None:
    """Copy reconstruction.tif to sample_marker_size_alg_params.tif for browsing."""
    try:
        from et_dflow.infrastructure.utils.reconstruction_naming import (
            write_descriptive_reconstruction_aliases,
        )

        stem = write_descriptive_reconstruction_aliases(alg_dir)
        if stem:
            print(f"[et-dflow] Descriptive TIFF alias: {stem}.tif")
    except Exception as exc:
        print(f"[et-dflow] Could not write descriptive TIFF name: {exc!r}")


class BaselineBenchmarkWorkflow:
    """
    Baseline benchmark workflow using dflow.

    Remote: per-dataset data prep → (optional) preprocessing eval → algorithm × dataset →
    evaluation × (dataset, algorithm) → comparison → export.
    Hybrid: local prep for each dataset, remote algorithm steps only; local eval/comparison.
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        workflow_config = config.get("workflow", {})
        output_dir = workflow_config.get("output_dir", "./results")
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self._base_run_output_dir = Path(output_dir).resolve() / timestamp
        self._run_output_dir = self._base_run_output_dir
        self._run_output_dir.mkdir(parents=True, exist_ok=True)
        self._hybrid = (workflow_config.get("execution_mode") or "remote").lower() == "hybrid"
        self._algorithm_names_list: List[str] = []
        self._local_prepared_data_path: Optional[str] = None
        self._local_ground_truth_path: Optional[str] = None
        self._hybrid_pairs: List[Tuple[str, str]] = []
        self._hybrid_local_by_ds: Dict[str, Tuple[str, Optional[str]]] = {}
        self._hybrid_dataset_cfgs: Dict[str, Dict[str, Any]] = {}
        self._submitted_workflow = None
        self._submitted_workflow_id: Optional[str] = None
        self._submitted_workflow_ids: List[str] = []
        self._active_dataset_keys: Optional[List[str]] = None
        self._remote_pairs: List[Tuple[str, str]] = []
        self._hybrid_downloaded_pairs: set[Tuple[str, str]] = set()
        self._bohrium_job_group_id: Optional[int] = None
        dflow_section = config.get("dflow") or {}
        configure_dflow(
            dflow_section=dflow_section,
            workflow_output_dir=output_dir,
            run_dir=None,
        )

    @property
    def enabled_algorithm_names(self) -> List[str]:
        """Labels for enabled (dataset, algorithm) rows after ``build_workflow`` / ``submit``."""
        return list(self._algorithm_names_list)

    def _enabled_dataset_items(self) -> List[Tuple[str, Dict[str, Any]]]:
        datasets = self.config.get("datasets", {})
        out: List[Tuple[str, Dict[str, Any]]] = []
        for ds_key, ds_cfg in datasets.items():
            if ds_cfg.get("enabled", True) is False:
                continue
            if self._active_dataset_keys is not None and ds_key not in self._active_dataset_keys:
                continue
            out.append((ds_key, ds_cfg))
        return out

    def _enabled_algorithms(self) -> List[Tuple[str, Dict[str, Any]]]:
        algorithms = self.config.get("algorithms", {})
        return [(n, c) for n, c in algorithms.items() if c.get("enabled", True) is not False]

    def _workflow_steps_parallelism(self) -> Optional[int]:
        """Cap concurrent pods per ``Steps`` group (``workflow`` / ``benchmark_suite`` ``parallelism``)."""
        wf = self.config.get("workflow") or {}
        suite = self.config.get("benchmark_suite") or {}
        for src in (wf, suite):
            for key in ("parallelism", "steps_parallelism"):
                val = src.get(key)
                if val is None:
                    continue
                try:
                    n = int(val)
                    return n if n > 0 else None
                except (TypeError, ValueError):
                    continue
        return None

    def _continue_on_algorithm_failure(self) -> bool:
        """If True, one failed algorithm must not block remaining parallel algorithms."""
        wf = self.config.get("workflow") or {}
        suite = self.config.get("benchmark_suite") or {}
        for src in (wf, suite):
            if "continue_on_algorithm_failure" in src:
                return bool(src.get("continue_on_algorithm_failure"))
            # fail_fast: false → keep going (inverse of Argo failFast).
            if "fail_fast" in src:
                return not bool(src.get("fail_fast"))
        return False

    @staticmethod
    def _steps_with_optional_fail_fast(
        name: str,
        step_rows: List[Union[Step, List[Step]]],
        parallelism: Optional[int],
        *,
        fail_fast: Optional[bool] = None,
    ) -> Steps:
        """Build ``Steps``; when ``fail_fast`` is False, force Argo ``failFast: false``."""
        steps = Steps(name=name, steps=step_rows, parallelism=parallelism)
        if fail_fast is None:
            return steps
        original = steps.convert_to_argo

        def _convert_to_argo(*args, **kwargs):
            tmpl, templates = original(*args, **kwargs)
            # Argo OpenAPI client may expose fail_fast and/or set via setattr.
            for attr in ("fail_fast", "failFast"):
                try:
                    setattr(tmpl, attr, fail_fast)
                except Exception:
                    pass
            # Some client versions only serialize known local_vars_configuration fields.
            try:
                if hasattr(tmpl, "swagger_types") and "fail_fast" in getattr(
                    tmpl, "swagger_types", {}
                ):
                    tmpl.fail_fast = fail_fast
            except Exception:
                pass
            print(
                f"[et-dflow] Steps.convert_to_argo fail_fast={getattr(tmpl, 'fail_fast', 'unset')}",
                flush=True,
            )
            return tmpl, templates

        steps.convert_to_argo = _convert_to_argo  # type: ignore[method-assign]
        return steps

    @staticmethod
    def _count_steps_in_rows(rows: List[Union[Step, List[Step]]]) -> int:
        n = 0
        for item in rows:
            if isinstance(item, list):
                n += len(item)
            else:
                n += 1
        return n

    def _classify_dataset_size(self, ds_cfg: Dict[str, Any]) -> str:
        md = ds_cfg.get("metadata") or {}
        dims = md.get("recon_shape") or md.get("reconstruction_shape") or []
        proj_shape = md.get("projection_shape") or []
        num_proj = md.get("num_projections")
        score = 0
        try:
            if isinstance(dims, list) and len(dims) >= 3:
                score += int(dims[0]) * int(dims[1]) * int(dims[2])
            if isinstance(proj_shape, list) and len(proj_shape) >= 2:
                score += int(proj_shape[0]) * int(proj_shape[1]) * 8
            if num_proj is not None:
                score += int(num_proj) * 100000
        except Exception:
            score = 0
        if score >= 2_500_000_000:
            return "L"
        if score >= 600_000_000:
            return "M"
        return "S"

    def _resolve_runtime_profile(
        self,
        ds_key: str,
        ds_cfg: Dict[str, Any],
        alg_name: str,
        alg_cfg: Dict[str, Any],
    ) -> Tuple[Dict[str, Any], str]:
        runtime_profiles = self.config.get("runtime_profiles") or {}
        dataset_profiles = self.config.get("dataset_profiles") or {}
        policy = self.config.get("policy") or {}
        params = alg_cfg.get("parameters") or {}
        selected_name = params.get("runtime_profile")
        size_class = self._classify_dataset_size(ds_cfg)
        if not selected_name:
            ds_profile = dataset_profiles.get(size_class) or {}
            selected_name = ds_profile.get("runtime_profile")
        if not selected_name:
            selected_name = policy.get("default_runtime_profile")
        selected = runtime_profiles.get(selected_name, {}) if selected_name else {}
        if selected_name:
            print(
                f"[et-dflow] runtime profile selected for {ds_key}/{alg_name}: "
                f"{selected_name} (size_class={size_class})"
            )
        return dict(selected or {}), size_class

    def _run_local_data_preparation(
        self,
        dataset_path: str,
        ground_truth_path: Optional[str],
        dataset_format: str,
        preprocessing_steps: Optional[List],
        preprocessing_evaluation_config: Optional[Dict[str, Any]],
        metadata: dict,
        prepared_output_path: Optional[str] = None,
    ) -> Tuple[str, Optional[str]]:
        """Run data preparation on the master node; return (prepared_data_path, ground_truth_path or None)."""
        prep_dir = self._run_output_dir / "_local_prep"
        prep_dir.mkdir(parents=True, exist_ok=True)
        out_path = prepared_output_path or str(prep_dir / "prepared_data.hspy")
        op_in = OPIO({
            "dataset_path": str(dataset_path),
            "dataset_format": dataset_format,
            "preprocessing_steps": preprocessing_steps,
            "preprocessing_evaluation_config": preprocessing_evaluation_config or {},
            "metadata": metadata or {},
            "prepared_data": str(out_path),
        })
        if ground_truth_path:
            op_in["ground_truth_path"] = str(ground_truth_path)
        op = DataPreparationOP()
        out = op.execute(op_in)
        gt_path = out.get("ground_truth")
        return (out["prepared_data"], gt_path if gt_path else None)

    def _machine_executor(
        self,
        docker_image: str,
        resources: Dict[str, Any],
        *,
        job_name: Optional[str] = None,
    ) -> Any:
        project_id = _bohrium_project_id(self.config)
        return _bohrium_machine_executor(
            docker_image,
            resources,
            project_id,
            job_group_id=self._bohrium_job_group_id,
            job_name=job_name,
        )

    def _ensure_bohrium_job_group(
        self,
        workflow_name: str,
        algorithms_items: List[Tuple[str, Dict[str, Any]]],
    ) -> None:
        """Create one Bohrium job group for this submit when any algorithm uses scass."""
        self._bohrium_job_group_id = None
        if not _bohrium_job_group_enabled(self.config):
            return
        needs_group = False
        for _name, alg_cfg in algorithms_items:
            resources = _resources_with_scass(alg_cfg.get("resources"), self.config)
            if _scass_type(resources):
                needs_group = True
                break
        if not needs_group:
            return
        run_stamp = self._run_output_dir.name
        group_name = f"{workflow_name}-{run_stamp}"[:120]
        group_id = _create_bohrium_job_group(group_name, self.config)
        self._bohrium_job_group_id = group_id
        meta_path = self._run_output_dir / "bohrium_job_group.json"
        meta_path.write_text(
            json.dumps(
                {
                    "job_group_id": group_id,
                    "job_group_name": group_name,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(
            f"[et-dflow] Bohrium job group created: name={group_name} "
            f"groupId={group_id}"
        )

    def build_workflow(self) -> Workflow:
        datasets_items = self._enabled_dataset_items()
        algorithms_items = self._enabled_algorithms()
        eval_config = self.config.get("evaluation", {})
        workflow_config = self.config.get("workflow", {})

        if not datasets_items:
            raise ValueError("No enabled datasets in configuration.")
        if not algorithms_items:
            raise ValueError("No enabled algorithms found in configuration.")

        multi_dataset = len(datasets_items) > 1
        self._algorithm_names_list = []
        self._hybrid_pairs = []
        self._remote_pairs = []
        self._hybrid_local_by_ds = {}
        self._hybrid_dataset_cfgs = {}
        self._hybrid_downloaded_pairs = set()

        workflow_name = workflow_config.get("name", "baseline-benchmark")
        self._ensure_bohrium_job_group(workflow_name, algorithms_items)

        if self._hybrid:
            return self._build_workflow_hybrid(
                datasets_items,
                algorithms_items,
                eval_config,
                workflow_config,
                multi_dataset,
            )
        return self._build_workflow_remote(
            datasets_items,
            algorithms_items,
            eval_config,
            workflow_config,
            multi_dataset,
        )

    def _build_workflow_hybrid(
        self,
        datasets_items: List[Tuple[str, Dict[str, Any]]],
        algorithms_items: List[Tuple[str, Dict[str, Any]]],
        eval_config: Dict[str, Any],
        workflow_config: Dict[str, Any],
        multi_dataset: bool,
    ) -> Workflow:
        algorithm_steps = []
        workflow_name = workflow_config.get("name", "baseline-benchmark")
        for ds_key, ds_cfg in datasets_items:
            self._hybrid_dataset_cfgs[ds_key] = ds_cfg
            dataset_path = ds_cfg.get("path")
            if not dataset_path:
                raise ValueError(f"Dataset {ds_key} missing path in config")
            ground_truth_path = ds_cfg.get("ground_truth_path") or eval_config.get("ground_truth_path")
            san_ds = _sanitize_step_segment(ds_key)
            print(
                f"[et-dflow] Preparing dataset locally for hybrid mode: {ds_key} "
                f"(input={dataset_path}, ground_truth={'yes' if ground_truth_path else 'no'})"
            )
            if ground_truth_path:
                print(
                    f"[et-dflow] Hybrid mode defers GT loading to local evaluation: {ds_key} "
                    f"(ground_truth_path={ground_truth_path})"
                )
            prep_file = self._run_output_dir / "_local_prep" / f"{san_ds}_prepared.hspy"
            prepared, _ = self._run_local_data_preparation(
                dataset_path=dataset_path,
                ground_truth_path=None,
                dataset_format=ds_cfg.get("format", "hyperspy"),
                preprocessing_steps=ds_cfg.get("preprocessing_steps"),
                preprocessing_evaluation_config=ds_cfg.get("preprocessing_evaluation"),
                metadata=ds_cfg.get("metadata", {}),
                prepared_output_path=str(prep_file),
            )
            self._hybrid_local_by_ds[ds_key] = (prepared, ground_truth_path if ground_truth_path else None)
            print(f"[et-dflow] Uploading prepared artifact for dataset: {ds_key}")
            prepared_artifact = upload_artifact(prepared)
            print(f"[et-dflow] Prepared artifact upload finished for dataset: {ds_key}")

            for alg_name, alg_config in algorithms_items:
                docker_image = alg_config.get("docker_image")
                if not docker_image:
                    raise ValueError(f"Algorithm {alg_name} missing docker_image in config")
                resources = _resources_with_scass(alg_config.get("resources"), self.config)
                requests, limits = _algorithm_container_resources(resources)
                job_name = _bohrium_job_name(workflow_name, ds_key, alg_name)
                executor = self._machine_executor(
                    docker_image, resources, job_name=job_name
                )
                if executor is not None:
                    print(
                        "[et-dflow] %s Bohrium scass_type=%s via DispatcherExecutor"
                        " (job_name=%s groupId=%s)"
                        % (
                            alg_name,
                            resources.get("scass_type"),
                            job_name,
                            self._bohrium_job_group_id,
                        )
                    )
                elif requests and "nvidia.com/gpu" in requests:
                    print(
                        "[et-dflow] %s requests nvidia.com/gpu=%s"
                        % (alg_name, requests["nvidia.com/gpu"])
                    )
                alg_op = AlgorithmExecutionOP()
                alg_template = PythonOPTemplate(
                    alg_op,
                    image=docker_image,
                    requests=requests,
                    limits=limits,
                )
                _strip_host_path_volumes(alg_template)
                step_name = f"algorithm-{_sanitize_step_segment(ds_key)}-{_sanitize_step_segment(alg_name)}"
                compat_algorithm_config = {
                    **(alg_config.get("parameters", {}) or {}),
                    "_et_dflow_dataset_key": ds_key,
                    "_et_dflow_dataset_metadata": ds_cfg.get("metadata", {}),
                }
                runtime_profile_cfg, size_class = self._resolve_runtime_profile(
                    ds_key=ds_key,
                    ds_cfg=ds_cfg,
                    alg_name=alg_name,
                    alg_cfg=alg_config,
                )
                if runtime_profile_cfg:
                    compat_algorithm_config["runtime_profile"] = runtime_profile_cfg
                compat_algorithm_config.setdefault(
                    "execution_policy",
                    dict((self.config.get("policy") or {}).get("execution_policy") or {}),
                )
                compat_algorithm_config["_et_dflow_size_class"] = size_class
                # dataset_key / metadata live in algorithm_config (_et_dflow_*); do not pass as
                # separate Step parameters — older cluster et_dflow OP signatures without those
                # keys would raise KeyError in the generated staging script.
                step_kwargs: Dict[str, Any] = {}
                if executor is not None:
                    step_kwargs["executor"] = executor
                if self._continue_on_algorithm_failure():
                    # failed = nonzero exit; error = infra/OOM kill paths Argo marks Error.
                    step_kwargs["continue_on_failed"] = True
                    step_kwargs["continue_on_error"] = True
                alg_step = Step(
                    name=step_name,
                    template=alg_template,
                    parameters={
                        "algorithm_name": alg_name,
                        "algorithm_config": compat_algorithm_config,
                        "docker_image": docker_image,
                        "resources": resources,
                    },
                    artifacts={"prepared_data": prepared_artifact},
                    **step_kwargs,
                )
                algorithm_steps.append(alg_step)
                self._hybrid_pairs.append((ds_key, alg_name))
                self._algorithm_names_list.append(f"{ds_key}/{alg_name}" if multi_dataset else alg_name)

        if len(datasets_items) == 1:
            dk0 = datasets_items[0][0]
            p, g = self._hybrid_local_by_ds[dk0]
            self._local_prepared_data_path = p
            self._local_ground_truth_path = g
        else:
            self._local_prepared_data_path = None
            self._local_ground_truth_path = None

        para = self._workflow_steps_parallelism()
        step_rows: List[Union[Step, List[Step]]] = [algorithm_steps]
        cont = self._continue_on_algorithm_failure()
        return Workflow(
            **bohr_workflow_kwargs(
                name=workflow_name,
                steps=self._steps_with_optional_fail_fast(
                    workflow_name + "-steps",
                    step_rows,
                    para,
                    fail_fast=False if cont else None,
                ),
            )
        )

    def _build_workflow_remote(
        self,
        datasets_items: List[Tuple[str, Dict[str, Any]]],
        algorithms_items: List[Tuple[str, Dict[str, Any]]],
        eval_config: Dict[str, Any],
        workflow_config: Dict[str, Any],
        multi_dataset: bool,
    ) -> Workflow:
        runner_image = workflow_config.get("runner_image") or workflow_config.get("default_image")
        if not runner_image:
            raise ValueError(
                "workflow.runner_image (or workflow.default_image) is required in remote cluster mode. "
                "Use execution_mode: hybrid to run data prep and evaluation on the master node and omit runner_image."
            )

        data_prep_steps: Dict[str, Step] = {}
        preprocessing_eval_steps: Dict[str, Step] = {}

        for ds_key, ds_cfg in datasets_items:
            dataset_path = ds_cfg.get("path")
            if not dataset_path:
                raise ValueError(f"Dataset {ds_key} missing path in config")
            ground_truth_path = ds_cfg.get("ground_truth_path") or eval_config.get("ground_truth_path")
            san_ds = _sanitize_step_segment(ds_key)

            print(
                f"[et-dflow] Uploading input dataset artifact: {ds_key} "
                f"(path={dataset_path})"
            )
            dataset_artifact = upload_artifact(dataset_path)
            print(f"[et-dflow] Dataset artifact upload finished: {ds_key}")
            if ground_truth_path:
                print(
                    f"[et-dflow] Uploading ground truth artifact: {ds_key} "
                    f"(path={ground_truth_path})"
                )
            ground_truth_artifact = upload_artifact(ground_truth_path) if ground_truth_path else None
            if ground_truth_path:
                print(f"[et-dflow] Ground truth artifact upload finished: {ds_key}")

            prep_steps = ds_cfg.get("preprocessing_steps")
            prep_eval_cfg = ds_cfg.get("preprocessing_evaluation") or {}
            prep_config_artifact = None
            if prep_steps is not None or prep_eval_cfg:
                prep_config_path = self._run_output_dir / f"_prep_config_{san_ds}.json"
                with open(prep_config_path, "w", encoding="utf-8") as f:
                    json.dump({
                        "preprocessing_steps": prep_steps,
                        "preprocessing_evaluation_config": prep_eval_cfg,
                    }, f, ensure_ascii=False)
                print(f"[et-dflow] Uploading preprocessing config artifact: {ds_key}")
                prep_config_artifact = upload_artifact(str(prep_config_path))
                print(f"[et-dflow] Preprocessing config upload finished: {ds_key}")

            data_prep_artifacts: Dict[str, Any] = {"dataset_path": dataset_artifact}
            if ground_truth_artifact is not None:
                data_prep_artifacts["ground_truth_path"] = ground_truth_artifact
            if prep_config_artifact is not None:
                data_prep_artifacts["preprocessing_config"] = prep_config_artifact

            _prep_params = {
                "dataset_format": ds_cfg.get("format", "hyperspy"),
                "prepared_data": "/tmp/prepared_data.hspy",
                "preprocessing_steps": None,
                "preprocessing_evaluation_config": {},
                "metadata": ds_cfg.get("metadata", {}),
            }

            data_prep_op = DataPreparationOP()
            data_prep_template = PythonOPTemplate(data_prep_op, image=runner_image)
            dp_step = Step(
                name=f"data-prep-{san_ds}",
                template=data_prep_template,
                parameters=_prep_params,
                artifacts=data_prep_artifacts,
            )
            data_prep_steps[ds_key] = dp_step

            if prep_eval_cfg:
                prep_eval_op = PreprocessingEvaluationOP()
                prep_eval_template = PythonOPTemplate(prep_eval_op, image=runner_image)
                pe_artifacts = {
                    "alignment_output": dp_step.outputs.artifacts.get("alignment_output"),
                    "denoising_output": dp_step.outputs.artifacts.get("denoising_output"),
                }
                pe_artifacts = {k: v for k, v in pe_artifacts.items() if v is not None}
                if pe_artifacts:
                    preprocessing_eval_steps[ds_key] = Step(
                        name=f"preprocessing-evaluation-{san_ds}",
                        template=prep_eval_template,
                        parameters={
                            "alignment_metrics": prep_eval_cfg.get(
                                "alignment_metrics", ["shift_stability", "cross_correlation_peak"]
                            ),
                            "denoising_metrics": prep_eval_cfg.get(
                                "denoising_metrics", ["snr_estimate", "local_variance"]
                            ),
                            "metrics_output": f"/tmp/preprocessing_metrics_{san_ds}.json",
                        },
                        artifacts=pe_artifacts,
                    )

        algorithm_steps: List[Step] = []
        algorithm_meta: List[Tuple[str, str, Step]] = []
        ds_cfg_by_key: Dict[str, Dict[str, Any]] = dict(datasets_items)

        workflow_name = workflow_config.get("name", "baseline-benchmark")
        for ds_key, ds_cfg in datasets_items:
            san_ds = _sanitize_step_segment(ds_key)
            dp_step = data_prep_steps[ds_key]
            for alg_name, alg_config in algorithms_items:
                docker_image = alg_config.get("docker_image")
                if not docker_image:
                    raise ValueError(f"Algorithm {alg_name} missing docker_image in config")
                resources = _resources_with_scass(alg_config.get("resources"), self.config)
                requests, limits = _algorithm_container_resources(resources)
                job_name = _bohrium_job_name(workflow_name, ds_key, alg_name)
                executor = self._machine_executor(
                    docker_image, resources, job_name=job_name
                )
                if executor is not None:
                    print(
                        "[et-dflow] %s Bohrium scass_type=%s via DispatcherExecutor"
                        " (job_name=%s groupId=%s)"
                        % (
                            alg_name,
                            resources.get("scass_type"),
                            job_name,
                            self._bohrium_job_group_id,
                        )
                    )
                elif requests and "nvidia.com/gpu" in requests:
                    print(
                        "[et-dflow] %s requests nvidia.com/gpu=%s"
                        % (alg_name, requests["nvidia.com/gpu"])
                    )
                alg_op = AlgorithmExecutionOP()
                alg_template = PythonOPTemplate(
                    alg_op,
                    image=docker_image,
                    requests=requests,
                    limits=limits,
                )
                _strip_host_path_volumes(alg_template)
                compat_algorithm_config = {
                    **(alg_config.get("parameters", {}) or {}),
                    "_et_dflow_dataset_key": ds_key,
                    "_et_dflow_dataset_metadata": ds_cfg.get("metadata", {}),
                }
                runtime_profile_cfg, size_class = self._resolve_runtime_profile(
                    ds_key=ds_key,
                    ds_cfg=ds_cfg,
                    alg_name=alg_name,
                    alg_cfg=alg_config,
                )
                if runtime_profile_cfg:
                    compat_algorithm_config["runtime_profile"] = runtime_profile_cfg
                compat_algorithm_config.setdefault(
                    "execution_policy",
                    dict((self.config.get("policy") or {}).get("execution_policy") or {}),
                )
                compat_algorithm_config["_et_dflow_size_class"] = size_class
                _alg_params = {
                    "algorithm_name": alg_name,
                    "algorithm_config": compat_algorithm_config,
                    "docker_image": docker_image,
                    "resources": resources,
                }
                step_kwargs: Dict[str, Any] = {}
                if executor is not None:
                    step_kwargs["executor"] = executor
                if self._continue_on_algorithm_failure():
                    step_kwargs["continue_on_failed"] = True
                    step_kwargs["continue_on_error"] = True
                alg_step = Step(
                    name=f"algorithm-{san_ds}-{_sanitize_step_segment(alg_name)}",
                    template=alg_template,
                    parameters=_alg_params,
                    artifacts={
                        "prepared_data": dp_step.outputs.artifacts["prepared_data"],
                    },
                    **step_kwargs,
                )
                algorithm_steps.append(alg_step)
                algorithm_meta.append((ds_key, alg_name, alg_step))
                self._algorithm_names_list.append(f"{ds_key}/{alg_name}" if multi_dataset else alg_name)

        evaluation_steps: List[Step] = []
        for ds_key, alg_name, alg_step in algorithm_meta:
            san_ds = _sanitize_step_segment(ds_key)
            san_alg = _sanitize_step_segment(alg_name)
            ds_cfg = ds_cfg_by_key[ds_key]
            suite_meta = ds_cfg.get("metadata", {}) or {}
            dp_step = data_prep_steps[ds_key]
            eval_op = EvaluationOP()
            eval_template = PythonOPTemplate(eval_op, image=runner_image)
            eval_artifacts: Dict[str, Any] = {
                "reconstruction": alg_step.outputs.artifacts["reconstruction"],
            }
            if "ground_truth" in dp_step.outputs.artifacts:
                eval_artifacts["ground_truth"] = dp_step.outputs.artifacts["ground_truth"]
            eval_kwargs: Dict[str, Any] = {}
            if self._continue_on_algorithm_failure():
                # Failed algorithm artifacts would otherwise fail this eval and
                # stop sibling evaluations under Argo failFast.
                eval_kwargs["continue_on_failed"] = True
            eval_step = Step(
                name=f"evaluation-{san_ds}-{san_alg}",
                template=eval_template,
                parameters={
                    "algorithm_name": alg_name,
                    "metrics": eval_config.get("metrics", ["psnr", "ssim", "mse"]),
                    "metrics_file": f"/tmp/{san_ds}_{san_alg}_evaluation.json",
                    "dataset_key": ds_key,
                    "suite_metadata": suite_meta,
                    "evaluation_config": eval_config,
                },
                artifacts=eval_artifacts,
                **eval_kwargs,
            )
            evaluation_steps.append(eval_step)

        algorithm_names_plain = [alg for _, alg, _ in algorithm_meta]
        row_labels = [
            f"{dk}/{alg}" if multi_dataset else alg for dk, alg, _ in algorithm_meta
        ]

        comparison_op = ComparisonOP()
        comparison_template = PythonOPTemplate(comparison_op, image=runner_image)
        comparison_step = Step(
            name="comparison-report",
            template=comparison_template,
            parameters={
                "algorithm_names": algorithm_names_plain,
                "row_labels": row_labels,
            },
            artifacts={
                "metrics_files": [st.outputs.artifacts["metrics_file"] for st in evaluation_steps],
                "execution_metadata_files": [
                    st.outputs.artifacts["execution_metadata"] for st in algorithm_steps
                ],
            },
        )

        ordered_ds_keys = list(dict.fromkeys(ds_key for ds_key, _, _ in algorithm_meta))
        prepared_list = [data_prep_steps[dk].outputs.artifacts["prepared_data"] for dk in ordered_ds_keys]
        gt_keys: List[str] = []
        gt_arts: List[Any] = []
        for dk in ordered_ds_keys:
            dp = data_prep_steps[dk]
            if "ground_truth" in dp.outputs.artifacts:
                gt_keys.append(dk)
                gt_arts.append(dp.outputs.artifacts["ground_truth"])

        export_dataset_keys = [ds_key for ds_key, _, _ in algorithm_meta]

        export_op = ExportResultsOP()
        export_template = PythonOPTemplate(export_op, image=runner_image)
        export_artifacts: Dict[str, Any] = {
            "prepared_data_list": prepared_list,
            "dataset_keys": ordered_ds_keys,
            "export_dataset_keys": export_dataset_keys,
            "algorithm_names": algorithm_names_plain,
            "row_labels": row_labels,
            "reconstructions": [st.outputs.artifacts["reconstruction"] for st in algorithm_steps],
            "reconstruction_npys": [st.outputs.artifacts["reconstruction_npy"] for st in algorithm_steps],
            "execution_metadata_files": [
                st.outputs.artifacts["execution_metadata"] for st in algorithm_steps
            ],
            "metrics_files": [st.outputs.artifacts["metrics_file"] for st in evaluation_steps],
            "comparison_report": comparison_step.outputs.artifacts["comparison_report"],
            "comparison_json": comparison_step.outputs.artifacts["comparison_json"],
            "visualizations": comparison_step.outputs.artifacts["visualizations"],
            "leaderboard_json": comparison_step.outputs.artifacts["leaderboard_json"],
        }
        if gt_arts:
            export_artifacts["ground_truth_dataset_keys"] = gt_keys
            export_artifacts["ground_truth_list"] = gt_arts

        if preprocessing_eval_steps:
            export_artifacts["preprocessing_metrics_files"] = [
                preprocessing_eval_steps[dk].outputs.artifacts["preprocessing_metrics_file"]
                for dk in ordered_ds_keys
                if dk in preprocessing_eval_steps
            ]
            export_artifacts["preprocessing_metrics_dataset_keys"] = [
                dk for dk in ordered_ds_keys if dk in preprocessing_eval_steps
            ]

        export_step = Step(
            name="export-results",
            template=export_template,
            parameters={},
            artifacts=export_artifacts,
        )

        step_rows: List[Union[Step, List[Step]]] = [list(data_prep_steps.values())]
        if preprocessing_eval_steps:
            step_rows.append(list(preprocessing_eval_steps.values()))
        step_rows.append(algorithm_steps)
        step_rows.append(evaluation_steps)
        step_rows.append(comparison_step)
        step_rows.append(export_step)

        self._remote_pairs = [(dk, alg) for dk, alg, _ in algorithm_meta]
        workflow_name = workflow_config.get("name", "baseline-benchmark")
        para = self._workflow_steps_parallelism()
        flat_count = self._count_steps_in_rows(step_rows)
        cont = self._continue_on_algorithm_failure()
        workflow_kwargs = {
            "name": workflow_name,
            "steps_name": workflow_name + "-steps",
            "steps_count": flat_count,
            "parallelism": para,
            "continue_on_algorithm_failure": cont,
        }
        print("[et-dflow debug] Workflow(...) args:", workflow_kwargs)
        return Workflow(
            **bohr_workflow_kwargs(
                name=workflow_name,
                steps=self._steps_with_optional_fail_fast(
                    workflow_name + "-steps",
                    step_rows,
                    para,
                    fail_fast=False if cont else None,
                ),
            )
        )

    @staticmethod
    def _normalize_workflow_id(workflow_id: Any) -> str:
        """Normalize dflow/Argo return value to a single workflow id string.

        If the API returns a list, only the first element is used (single-workflow submit).
        """
        if isinstance(workflow_id, list) and workflow_id:
            workflow_id = workflow_id[0]
        if hasattr(workflow_id, "id"):
            workflow_id = getattr(workflow_id, "id")
        if hasattr(workflow_id, "name"):
            workflow_id = getattr(workflow_id, "name")
        if isinstance(workflow_id, dict):
            metadata = workflow_id.get("metadata") if isinstance(workflow_id.get("metadata"), dict) else {}
            workflow_id = workflow_id.get("id") or workflow_id.get("uid") or metadata.get("name")
        if not workflow_id:
            raise ValueError(f"Invalid workflow id for remote mode: {workflow_id}")
        return str(workflow_id)

    def _full_enabled_dataset_keys(self) -> List[str]:
        datasets = self.config.get("datasets", {})
        keys: List[str] = []
        for ds_key, ds_cfg in datasets.items():
            if ds_cfg.get("enabled", True) is False:
                continue
            keys.append(ds_key)
        return keys

    @staticmethod
    def _suite_shard_chunk_size(config: Dict[str, Any]) -> int:
        suite = config.get("benchmark_suite") or {}
        max_per = suite.get("max_datasets_per_workflow")
        if max_per is None:
            return 0
        try:
            n = int(max_per)
            return n if n > 0 else 0
        except (TypeError, ValueError):
            return 0

    def submit(self):
        """Submit workflow(s) to dflow. Returns a single id or a list of ids when sharded."""
        suite_cfg = self.config.get("benchmark_suite") or {}
        if suite_cfg.get("enabled") is False:
            raise ValueError("benchmark_suite.enabled is false; refusing to submit.")

        chunk_size = self._suite_shard_chunk_size(self.config)
        full_keys = self._full_enabled_dataset_keys()

        if chunk_size > 0 and len(full_keys) > chunk_size:
            ids: List[str] = []
            for si, i in enumerate(range(0, len(full_keys), chunk_size)):
                chunk = full_keys[i: i + chunk_size]
                self._active_dataset_keys = chunk
                self._run_output_dir = self._base_run_output_dir / f"shard_{si:03d}"
                self._run_output_dir.mkdir(parents=True, exist_ok=True)
                ids.append(self._submit_once())
            self._active_dataset_keys = None
            self._run_output_dir = self._base_run_output_dir
            self._submitted_workflow_ids = ids
            self._submitted_workflow = None
            self._submitted_workflow_id = None
            return ids if len(ids) > 1 else ids[0]

        self._active_dataset_keys = None
        self._submitted_workflow_ids = []
        wid = self._submit_once()
        self._submitted_workflow_ids = [wid]
        return wid

    def _submit_once(self) -> str:
        workflow = self.build_workflow()
        from dflow import config as dflow_config
        from et_dflow.infrastructure.workflows.dflow_config import (
            refresh_workflow_argo_client,
            submit_workflow_with_waf_retry,
        )
        from et_dflow.infrastructure.workflows.dflow_repo_stub import (
            finalize_bohr_artifact_repo_for_submit,
        )

        # Empty DFLOW_TOKEN relies on Bohrium Brm-Ticket/Cookie in http_headers.
        # Rebuild Argo client so an empty Bearer from Workflow.__init__ is dropped.
        refresh_workflow_argo_client(workflow)
        # Fetch real oss-bohrium (with Brm-Ticket) or clear empty stub so Argo
        # uses artifactRepositoryRef instead of broken archive_location.
        finalize_bohr_artifact_repo_for_submit()
        submit_view = {
            "host": dflow_config.get("host"),
            "namespace": dflow_config.get("namespace"),
            "token_is_none": dflow_config.get("token") is None,
            "http_header_keys": sorted((dflow_config.get("http_headers") or {}).keys()),
            "http_header_flags": {
                k: bool(v)
                for k, v in (dflow_config.get("http_headers") or {}).items()
                if k in ("Brm-Ticket", "Cookie", "Authorization", "Bohrium-Project-ID")
            },
        }
        print("[et-dflow debug] submit() input:", submit_view)
        pairs = self._hybrid_pairs if self._hybrid else self._remote_pairs
        if pairs:
            remote_step_labels = ", ".join(
                f"algorithm-{_sanitize_step_segment(ds)}-{_sanitize_step_segment(alg)}"
                for ds, alg in pairs
            )
            print(f"[et-dflow] Enabled algorithm container step(s): {remote_step_labels}")
            if not self._hybrid:
                eval_labels = ", ".join(
                    f"evaluation-{_sanitize_step_segment(ds)}-{_sanitize_step_segment(alg)}"
                    for ds, alg in pairs
                )
                print(f"[et-dflow] Matching evaluation step(s) (remote mode): {eval_labels}")
        # Aliyun openresty may 403 once with Set-Cookie: acw_tc; retry with it.
        submit_result = submit_workflow_with_waf_retry(workflow)
        workflow_id = self._normalize_workflow_id(submit_result)
        self._submitted_workflow = workflow
        self._submitted_workflow_id = workflow_id
        return workflow_id

    def wait(self, workflow_id: str, timeout: Optional[int] = None):
        from dflow import Workflow
        wid = self._normalize_workflow_id(workflow_id)
        print("[et-dflow debug] Workflow.wait() input:", {"id": wid})
        print("[et-dflow debug] wait: dflow will poll Argo (may trigger 414 on gateway GET URI)")
        if self._submitted_workflow is not None and self._submitted_workflow_id == wid:
            workflow = self._submitted_workflow
        else:
            workflow = Workflow(id=wid)
        if self._hybrid:
            self._wait_hybrid_incremental(workflow, timeout=timeout)
            return
        wait_error = None
        try:
            workflow.wait()
        except Exception as exc:
            wait_error = exc
            print(f"[et-dflow] workflow.wait ended with {type(exc).__name__}: {exc}")
        try:
            status = workflow.query_status()
        except Exception as exc:
            print(f"[et-dflow] query_status after wait failed: {exc}")
            if wait_error is not None:
                raise wait_error
            return
        if status != "Succeeded":
            _report_failed_steps(workflow, self._run_output_dir)
        if wait_error is not None:
            raise wait_error

    def _wait_hybrid_incremental(self, workflow, timeout: Optional[int] = None):
        import time

        poll_interval_s = 10
        heartbeat_s = 60
        started = time.time()
        last_status = None
        last_heartbeat = started
        total_pairs = len(self._hybrid_pairs)

        while True:
            status = workflow.query_status()
            if status != last_status:
                print(f"[et-dflow] Hybrid workflow status: {status}")
                last_status = status
            now = time.time()
            if now - last_heartbeat >= heartbeat_s:
                elapsed = int(now - started)
                print(
                    f"[et-dflow] Hybrid wait heartbeat: status={status}, "
                    f"elapsed={elapsed}s, downloaded_pairs={len(self._hybrid_downloaded_pairs)}/{total_pairs}"
                )
                last_heartbeat = now

            self._download_available_hybrid_results(workflow)
            completed = len(self._hybrid_downloaded_pairs)
            if completed:
                print(
                    f"[et-dflow] Hybrid incremental download progress: "
                    f"{completed}/{total_pairs} algorithm instance(s) downloaded"
                )

            if status in {"Succeeded", "Failed", "Error"}:
                break
            if timeout is not None and (time.time() - started) > timeout:
                raise TimeoutError(f"Hybrid workflow wait timed out after {timeout} seconds")
            time.sleep(poll_interval_s)

        # One more pass after terminal status to catch steps that finished between polls
        # or whose displayName only matches via fallback (see _download_available_hybrid_results).
        if status != "Succeeded":
            print(
                f"[et-dflow] Hybrid workflow finished with status={status}; "
                "downloading any remaining successful algorithm artifacts before returning."
            )
        self._download_available_hybrid_results(workflow)
        if status != "Succeeded":
            _report_failed_steps(workflow, self._run_output_dir)
        undl = total_pairs - len(self._hybrid_downloaded_pairs)
        if undl > 0:
            wf_id = getattr(workflow, "id", None) or ""
            print(
                f"[et-dflow] Warning: {undl} algorithm row(s) still not downloaded locally. "
                f"If Argo shows green checks, inspect node displayNames, e.g. "
                f"`dflow get {wf_id!r}` and compare to the step names printed at submit time."
            )

    def _download_available_hybrid_results(self, workflow) -> None:
        all_succ_cache: Optional[List[Any]] = None

        def _all_succeeded_steps() -> List[Any]:
            nonlocal all_succ_cache
            if all_succ_cache is None:
                all_succ_cache = workflow.query_step(phase="Succeeded")
            return all_succ_cache

        for ds_key, alg_name in self._hybrid_pairs:
            pair = (ds_key, alg_name)
            if pair in self._hybrid_downloaded_pairs:
                continue
            expected = _algorithm_step_name(ds_key, alg_name)
            steps = workflow.query_step(name=expected, phase="Succeeded")
            if not steps:
                candidates = [
                    st
                    for st in _all_succeeded_steps()
                    if _match_expected_step_display(expected, st)
                ]
                steps = [_pick_algorithm_pod_step(candidates)] if candidates else []
            if not steps:
                continue
            self._download_single_hybrid_algorithm_step(steps[-1], ds_key, alg_name)
            self._hybrid_downloaded_pairs.add(pair)
            print(f"[et-dflow] Downloaded completed hybrid result: {ds_key}/{alg_name}")

    def _download_single_hybrid_algorithm_step(self, step, ds_key: str, alg_name: str) -> None:
        import shutil
        from tempfile import TemporaryDirectory
        from dflow import download_artifact

        alg_dir = _hybrid_dataset_alg_dir(self._run_output_dir, ds_key, alg_name)
        alg_dir.mkdir(parents=True, exist_ok=True)
        from et_dflow.infrastructure.utils.reconstruction_naming import (
            NPY_SKIP_MARKER_NAME,
            WRITE_RECONSTRUCTION_NPY,
        )

        for key, target_name in (
            ("reconstruction", "reconstruction.hspy"),
            ("reconstruction_npy", "reconstruction.npy"),
            ("execution_metadata", "execution_metadata.json"),
            ("algorithm_log", "algorithm.log"),
        ):
            if key not in step.outputs.artifacts:
                continue
            # Npy paused: do not materialize reconstruction.npy from the legacy slot.
            if key == "reconstruction_npy" and not WRITE_RECONSTRUCTION_NPY:
                continue
            with TemporaryDirectory() as tmp:
                downloaded = download_artifact(step.outputs.artifacts[key], path=tmp)
                if not downloaded:
                    print(
                        f"[et-dflow] download_artifact returned nothing for {key!r} "
                        f"(step {_step_display_name(step)!r}); check storage credentials / network."
                    )
                    continue
                path = Path(downloaded[0])
                if path.is_file():
                    if key == "reconstruction_npy" and path.name == NPY_SKIP_MARKER_NAME:
                        continue
                    shutil.copy2(path, alg_dir / target_name)
                elif path.is_dir():
                    want_suffixes: Tuple[str, ...]
                    if key == "execution_metadata":
                        want_suffixes = (".json",)
                    elif key == "algorithm_log":
                        want_suffixes = (".log", ".txt")
                    elif key == "reconstruction_npy":
                        want_suffixes = (".npy",)
                    else:
                        want_suffixes = (".hspy", ".h5", ".hdf5", ".h5py")
                    copied = False
                    for f in path.rglob("*"):
                        if f.is_file() and f.suffix.lower() in want_suffixes:
                            shutil.copy2(f, alg_dir / target_name)
                            copied = True
                            break
                    if not copied:
                        print(
                            f"[et-dflow] No file with suffix in {want_suffixes!r} under {path}; "
                            f"cannot place {target_name}."
                        )

        _derive_reconstruction_npy_tif_from_hspy(alg_dir)
        self._apply_output_to_gt_if_configured(ds_key, alg_name, alg_dir)
        _write_descriptive_reconstruction_aliases(alg_dir)
        _echo_container_log(alg_dir, ds_key, alg_name)

    def _apply_output_to_gt_if_configured(
        self, ds_key: str, alg_name: str, alg_dir: Path
    ) -> None:
        """Master-side native→GT transform (no algorithm image rebuild)."""
        from et_dflow.domain.evaluation.volume_alignment import (
            apply_output_to_gt_file,
            output_to_gt_enabled,
            resolve_algorithm_output_to_gt,
        )

        geom = resolve_algorithm_output_to_gt(self.config, alg_name)
        if not output_to_gt_enabled(geom):
            return
        recon = alg_dir / "reconstruction.hspy"
        if not recon.is_file():
            return
        # Fill target_shape from evaluation / dataset metadata when omitted.
        geom = dict(geom or {})
        if not geom.get("target_shape"):
            eval_cfg = self.config.get("evaluation") or {}
            ts = eval_cfg.get("align_target_shape")
            if not ts:
                ds_cfg = (self.config.get("datasets") or {}).get(ds_key) or {}
                ts = (ds_cfg.get("metadata") or {}).get("gt_shape")
            if ts and len(ts) == 3:
                geom["target_shape"] = list(ts)
        try:
            meta = apply_output_to_gt_file(recon, geom, force_from_native=True)
            print(
                f"[et-dflow] output_to_gt {ds_key}/{alg_name}: "
                f"applied={meta.get('applied')} "
                f"before={meta.get('reconstruction_shape_before')} "
                f"after={meta.get('reconstruction_shape_after')}"
            )
            if meta.get("applied"):
                _derive_reconstruction_npy_tif_from_hspy(alg_dir)
                _write_descriptive_reconstruction_aliases(alg_dir)
        except Exception as exc:
            print(
                f"[et-dflow] output_to_gt failed for {ds_key}/{alg_name}: {exc!r}"
            )
            raise

    def download_results(self, workflow_id: str) -> Path:
        import shutil
        import tarfile
        from tempfile import TemporaryDirectory
        from dflow import Workflow, download_artifact

        wid = self._normalize_workflow_id(workflow_id)
        if self._submitted_workflow is not None and self._submitted_workflow_id == wid:
            workflow = self._submitted_workflow
        else:
            workflow = Workflow(id=wid)
        self._run_output_dir.mkdir(parents=True, exist_ok=True)

        if self._hybrid:
            return self._download_results_hybrid(workflow)
        return self._download_results_remote(workflow)

    def _download_results_hybrid(self, workflow) -> Path:
        import os
        import shutil

        eval_config = self.config.get("evaluation", {})
        metrics_list = eval_config.get("metrics", ["psnr", "ssim", "mse"])

        self._download_available_hybrid_results(workflow)

        # Replay output_to_gt for every downloaded pair (idempotent via native backup).
        for ds_key, alg_name in list(self._hybrid_downloaded_pairs):
            alg_dir = _hybrid_dataset_alg_dir(self._run_output_dir, ds_key, alg_name)
            self._apply_output_to_gt_if_configured(ds_key, alg_name, alg_dir)
            _write_descriptive_reconstruction_aliases(alg_dir)

        print(
            "[et-dflow] Hybrid: running local evaluation and comparison "
            "(this step is not on Argo; it runs after artifacts are downloaded)."
        )

        data_dir = _hybrid_data_root(self._run_output_dir)
        data_dir.mkdir(parents=True, exist_ok=True)
        for ds_key, (prep_path, gt_path) in self._hybrid_local_by_ds.items():
            pdir = _hybrid_prepared_data_dir(self._run_output_dir, ds_key)
            pdir.mkdir(parents=True, exist_ok=True)
            if prep_path and os.path.exists(prep_path):
                shutil.copy2(prep_path, pdir / "prepared_data.hspy")
            if gt_path and os.path.exists(gt_path):
                shutil.copy2(gt_path, pdir / "prepared_data_ground_truth.hspy")

        eval_op = EvaluationOP()
        algorithm_names_plain: List[str] = []
        row_labels: List[str] = []
        metrics_files: List[str] = []
        execution_metadata_files: List[str] = []
        multi = len(self._hybrid_local_by_ds) > 1
        for ds_key, alg_name in self._hybrid_pairs:
            safe_ds = _sanitize_step_segment(ds_key)
            safe_alg = _sanitize_step_segment(alg_name)
            alg_base = _hybrid_dataset_alg_dir(self._run_output_dir, ds_key, alg_name)
            recon_path = alg_base / "reconstruction.hspy"
            if not recon_path.exists():
                print(
                    f"[et-dflow] Skip evaluation for {ds_key}/{alg_name}: "
                    f"missing {recon_path} (download may have failed)."
                )
                continue
            ds_cfg = self._hybrid_dataset_cfgs.get(ds_key, {})
            suite_meta = ds_cfg.get("metadata", {}) or {}
            metrics_file = alg_base / "evaluation.json"
            execution_metadata_file = alg_base / "execution_metadata.json"
            op_in = OPIO({
                "reconstruction": str(recon_path),
                "metrics": metrics_list,
                "algorithm_name": alg_name,
                "metrics_file": str(metrics_file),
                "dataset_key": ds_key,
                "suite_metadata": suite_meta,
                # Same as remote EvaluationOP: YAML evaluation.* (align_*) must reach the OP.
                "evaluation_config": eval_config,
            })
            _prep, gt_path = self._hybrid_local_by_ds.get(ds_key, (None, None))
            if gt_path and os.path.exists(gt_path):
                op_in["ground_truth"] = gt_path
            else:
                print(
                    f"[et-dflow] Dataset {ds_key}: no local ground_truth_path (or file missing); "
                    "PSNR/SSIM/MSE need GT — metrics in evaluation.json may be empty or omitted."
                )
            try:
                eval_op.execute(op_in)
                print(
                    f"[et-dflow] Wrote evaluation metrics: {metrics_file}"
                )
            except Exception as exc:
                print(
                    f"[et-dflow] Evaluation failed for {ds_key}/{alg_name}: {exc!r}. "
                    "Check that HyperSpy can load the reconstruction and (if used) ground truth."
                )
                raise
            algorithm_names_plain.append(alg_name)
            row_labels.append(f"{ds_key}/{alg_name}" if multi else alg_name)
            metrics_files.append(str(metrics_file))
            if execution_metadata_file.exists():
                execution_metadata_files.append(str(execution_metadata_file))
        if metrics_files:
            comp_op = ComparisonOP()
            op_comp = {
                "metrics_files": metrics_files,
                "algorithm_names": algorithm_names_plain,
                "row_labels": row_labels,
            }
            if len(execution_metadata_files) == len(metrics_files):
                op_comp["execution_metadata_files"] = execution_metadata_files
            comp_out = comp_op.execute(OPIO(op_comp))
            for name, path_key in (
                ("comparison_report", "comparison_report.html"),
                ("comparison_json", "comparison_summary.json"),
                ("leaderboard_json", "leaderboard/suite_leaderboard.json"),
            ):
                src = comp_out.get(name)
                if src and os.path.exists(src):
                    dest = self._run_output_dir / path_key
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dest)
            src_cmp = Path(comp_out.get("comparison_json", "")).parent
            if src_cmp.is_dir():
                lb_dir = src_cmp / "leaderboard"
                if lb_dir.is_dir():
                    out_lb = self._run_output_dir / "leaderboard"
                    out_lb.mkdir(parents=True, exist_ok=True)
                    for child in lb_dir.iterdir():
                        if child.is_file():
                            shutil.copy2(str(child), str(out_lb / child.name))
                csv_src = src_cmp / "leaderboard.csv"
                if csv_src.is_file():
                    shutil.copy2(str(csv_src), str(self._run_output_dir / "leaderboard.csv"))

        return self._run_output_dir

    def _download_results_remote(self, workflow) -> Path:
        import tarfile
        from tempfile import TemporaryDirectory
        from dflow import download_artifact

        steps = workflow.query_step(name="export-results", phase="Succeeded")
        if not steps:
            raise RuntimeError("Could not find succeeded 'export-results' step to download results from.")
        export_step = steps[-1]
        archive_artifact = export_step.outputs.artifacts["results_archive"]
        with TemporaryDirectory() as tmp_dir:
            downloaded = download_artifact(archive_artifact, extract=False, path=tmp_dir)
            if not downloaded:
                raise RuntimeError("Failed to download results archive from workflow artifacts.")
            archive_path = Path(downloaded[0])
            with tarfile.open(archive_path, "r:gz") as tar:
                tar.extractall(path=self._run_output_dir)
        _echo_logs_under(self._run_output_dir)
        return self._run_output_dir

    def get_status(self, workflow_id: str) -> str:
        from dflow import Workflow
        wid = self._normalize_workflow_id(workflow_id)
        if self._submitted_workflow is not None and self._submitted_workflow_id == wid:
            workflow = self._submitted_workflow
        else:
            workflow = Workflow(id=wid)
        return workflow.query_status()

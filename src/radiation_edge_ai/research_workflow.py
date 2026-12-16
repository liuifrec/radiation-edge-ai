"""Model-driven workstation discovery and dispatch to the qualified assay runners."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

from .desktop_runtime import Job, Settings, build_job, file_path, outside_repository, read_object, run_job, sha256
from .hardware.deployment_catalogue import (
    DNAI, FROZEN_BACKENDS, NASA, RESEARCH_BACKENDS, RESNET16, SPOT, catalogue, report,
)
from .hardware.pretrained_models import model_record
from .research_examples import example_path, prepare_example
from .research_preferences import advanced_preferences_path, load_preferences

FROZEN = "Frozen reference"
RESEARCH = "Research inputs"
ARCHIVE = "Review archived measurements"
NPU = "KL720 USB"
PREFLIGHT = "kl720-input-check"
TORCH = "CPU · PyTorch"
ONNX = "CPU · ONNX"
MODELS = {
    NASA: ("NASA R1 v2", "53BP1 burden", "2,058 nuclei"),
    DNAI: ("DNAi v3", "DNA-fiber tracts", "3 fields · 27 windows"),
    SPOT: ("Spotiflow general", "Fluorescent spots", "63 engineering crops"),
    RESNET16: ("ResNet18 INT16", "53BP1 burden", "48 training witnesses"),
}
INPUT_SCOPE = {
    NASA: "Paired FITC/DAPI nucleus crops, up to 256 × 256 pixels. Select channels, an acquisition folder or CSV. Results include per-nucleus burden and sample means. Prepared R1 assay JSON runs on CPU.",
    DNAI: "1024 × 1024 RGB fields acquired at 0.26 µm/pixel. Select channels, an acquisition folder or CSV with the measured scale. Results include tract overlays, valid fiber counts and per-fiber measurements.",
    SPOT: "Grayscale TIFF or NPY crops, 113–128 pixels on each axis. Choose an image, folder or CSV. A mask and target label in the CSV enable target-nucleus counts. Each crop returns spot coordinates, a count and an overlay.",
    RESNET16: "Paired FITC/DAPI nucleus crops, up to 256 × 256 pixels. Select channels, an acquisition folder or CSV. Results include per-nucleus burden and sample means.",
}
MODEL_RUNTIME = {NASA: "nasa", DNAI: "dnai", SPOT: "spotiflow", RESNET16: "nasa"}
RUNTIMES = {
    "nasa": ("RADEDGE_NASA_PYTHON", "envs/nasa39/Scripts/python.exe"),
    "dnai": ("RADEDGE_DNAI_PYTHON", "envs/dnai311/Scripts/python.exe"),
    "spotiflow": ("RADEDGE_SPOTIFLOW_PYTHON", "scratch/spotiflow_pretrained_models_20261119_native_v1/venv/Scripts/python.exe"),
    "plus": ("RADEDGE_KL720_PYTHON", ""),
}

R1_ONNX_SHA = "a65718a8f07d5bcd8707bae78d8f730d56047db21e575fa55ba5396adc49a07e"


def spotiflow_reference_source(repo, smoke):
    """Select the launcher and adapters actually bound by the historical passing smoke."""
    expected = {"scripts/windows/run_spotiflow_physical_panel.py": "script_sha256",
                "src/radiation_edge_ai/hardware/spotiflow.py": "host_adapter_sha256",
                "src/radiation_edge_ai/_kl720_worker.py": "usb_worker_sha256"}
    configured = os.environ.get("RADEDGE_SPOTIFLOW_REFERENCE_REPO")
    roots = [Path(configured).expanduser().resolve()] if configured else [
        path for path in (repo, *repo.parents) if (path / ".git").exists()]
    for candidate in roots:
        if all((candidate / rel).is_file() and sha256(candidate / rel) == smoke[key]
               for rel, key in expected.items()):
            return candidate
    raise ValueError("Set RADEDGE_SPOTIFLOW_REFERENCE_REPO to the November 20 source checkout "
                     "with the launcher, host adapter and USB worker bytes bound by the frozen smoke.")


def discover(data_root, scan=False):
    """Enumerate registered artifacts. Optional USB discovery only enumerates descriptors."""
    data_root = Path(data_root).expanduser().resolve()
    paths = {}
    preferences, warning = load_preferences(data_root)
    warnings = [warning] if warning else []
    runtime_sources = {}
    defaults = Settings(data_root=str(data_root))
    settings_file = advanced_preferences_path(data_root, for_read=True)
    try:
        saved = Settings.load(settings_file) if settings_file.is_file() else defaults
    except (OSError, ValueError, TypeError) as exc:
        saved = defaults
        warnings.append(f"Could not load legacy desktop settings at {settings_file}: {exc}")
    for kind, (variable, relative) in RUNTIMES.items():
        fallback = data_root / relative if relative else Path.home() / "venvs/kneron720/Scripts/python.exe"
        environment = os.environ.get(variable)
        configured = environment or preferences["runtimes"].get(kind)
        runtime_sources[kind] = (f"Environment: {variable}" if environment else
                                 "Workspace Settings" if configured else "Automatic discovery")
        if kind == "plus" and not configured and saved.kl720_python:
            configured = saved.kl720_python
            runtime_sources[kind] = f"Legacy desktop settings (config/{settings_file.name})"
        candidates = [fallback]
        desktop_env = data_root / "envs/research-workspace"
        if kind == "spotiflow" and (desktop_env / "spotiflow-runtime.txt").is_file():
            candidates.append(desktop_env / "Scripts/python.exe")
        if kind != "plus":
            candidates.append(saved.scientific_python)
        if configured:
            candidates = [configured]
        paths[kind] = next((str(Path(p).expanduser().resolve()) for p in candidates if p and Path(p).expanduser().is_file()), None)
    assets = {m: report(m, data_root)["models"][0]["artifacts"] for m in MODELS}
    spot = model_record("spotiflow/general", variant="full_int16_transport")["artifacts"]
    # These two files support research USB independently of the archival panel outputs.
    spot_files = {key: str(data_root / spot[key]["path"]) for key in ("physical_smoke", "thresholds.yaml")}
    device = {"state": "unchecked", "details": ""}
    if scan and paths["plus"]:
        try:
            cmd = [paths["plus"], "-B", str(Path(__file__).with_name("hardware") / "kl720_check.py")]
            probe = subprocess.run(cmd, capture_output=True, timeout=15, check=False)
            device = {"state": {0: "connectable", 4: "unavailable"}.get(probe.returncode, "scan failed"),
                      "details": (probe.stdout + probe.stderr).decode(errors="replace")}
        except (OSError, subprocess.TimeoutExpired) as exc:
            device = {"state": "scan failed", "details": str(exc)}
    elif scan:
        device["state"] = "PLUS runtime missing"
    return {"data_root": str(data_root), "runtimes": paths, "artifacts": assets, "device": device,
            "spot_usb_files": spot_files, "port": saved.kl720_port, "timeout_ms": saved.kl720_timeout_ms,
            "runtime_sources": runtime_sources, "warnings": warnings}


def research_usb_issues(inventory, model, *, require_device=True):
    """Report missing prerequisites for the selected research route before loading a model."""
    issues = []
    for runtime in (MODEL_RUNTIME[model], "plus"):
        if not inventory["runtimes"][runtime]:
            issues.append(f"Choose the installed {runtime} Python in Settings, or set {RUNTIMES[runtime][0]}.")
    entries = inventory["artifacts"][model]
    files = {"model NEF": Path(inventory["data_root"]) / entries["nef"]["path"]}
    if model == DNAI:
        files["DNAi device reference"] = Path(inventory["data_root"]) / entries["physical_replay"]["path"]
    else:
        files["device reference"] = Path(inventory["spot_usb_files"]["physical_smoke"])
    if model == SPOT:
        files["Spotiflow spot threshold"] = Path(inventory["spot_usb_files"]["thresholds.yaml"])
    issues.extend(f"Missing {name} at {path}." for name, path in files.items() if not path.is_file())
    if not require_device:
        return issues
    state = inventory["device"]["state"]
    if state == "unavailable":
        issues.append("Connect the registered KL720 and select Refresh discovery.")
    elif state == "scan failed":
        issues.append("USB discovery failed. Inspect Runtime and log, then select Refresh discovery.")
    return issues


def choices(model, mode):
    if mode not in (FROZEN, RESEARCH) or model not in MODELS:
        raise ValueError("Select a registered physical reference and input mode.")
    labels = {"archive": ARCHIVE, "onnx": ONNX, "pytorch": TORCH, "kl720": NPU}
    profiles = FROZEN_BACKENDS if mode == FROZEN else RESEARCH_BACKENDS
    return tuple(labels[key] for key in profiles[model])


def source_checkout():
    base = Path(os.environ.get("RADEDGE_REPO_ROOT", Path(__file__).resolve().parents[2])).expanduser().resolve()
    if not (base / "scripts/windows/run_resnet_neural16_kl720.ps1").is_file():
        raise ValueError("Launch from the research checkout with start_radedge_desktop.ps1 or set RADEDGE_REPO_ROOT.")
    return base


def run_workflow(job, settings, repo, emit=print, *, session=None, cancel_file=None):
    if job.action == "run-assay" and job.assay_id == NASA:
        validate_burden_inputs(Path(job.source))
    if session and job.hardware_requested and job.argv[4:5] == ("radiation_edge_ai.research_usb_batch",):
        from functools import partial
        launcher = run_job(job, settings, repo, emit, executor=partial(session.execute, cancel_file=cancel_file))
    else:
        if session and job.action != PREFLIGHT:
            session.close()
        launcher = run_job(job, settings, repo, emit)
    if job.action != "run-assay" or read_object(launcher)["exit_code"] != 0:
        return launcher
    from .assay_runtime import create_registered_assay_result_package

    out = Path(job.output).resolve(strict=True)
    summary = read_object(launcher.parent / "console.txt")
    transaction = Path(summary["transaction_record_path"]).resolve(strict=True)
    if (out not in transaction.parents or summary["assay_id"] != job.assay_id
            or summary.get("verification") != "PASS"):
        raise ValueError(f"Unexpected prepared-assay transaction. Inspect {launcher}.")
    if job.assay_id == NASA:
        plan = Path(summary["batch_plan_path"]).resolve(strict=True)
        if out not in plan.parents or read_object(plan)["identity"]["model_sha256"] != R1_ONNX_SHA:
            raise ValueError("The executed batch plan names a different R1 model.")
    # The assay-specific packager re-verifies the transaction and its scientific dependencies.
    package = create_registered_assay_result_package(transaction, output_dir=out / "export")
    member = "sample_aggregates.csv" if job.assay_id == NASA else "valid_fibers.csv"
    csv_path = out / "measurements.csv"
    with (package.parent / member).open("rb") as source, csv_path.open("xb") as target:
        shutil.copyfileobj(source, target)
    record = {"schema": "prepared_assay_workspace_v1", "status": "complete", "model": job.assay_id,
              "backend": job.backend, "input_manifest_sha256": job.source_sha256,
              "transaction": str(transaction.relative_to(out)), "transaction_sha256": sha256(transaction),
              "package": str(package.relative_to(out)), "package_sha256": sha256(package),
              "outputs": {"measurements.csv": sha256(csv_path)}, "launcher": str(launcher),
              "endpoint": summary["endpoint_semantics"], "counts": summary["counts"]}
    with (out / "receipt.json").open("x", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2, allow_nan=False)
    return launcher


def validate_burden_inputs(source):
    import numpy as np
    manifest = read_object(source)
    authenticate_burden_model(source, manifest)
    items = manifest.get("items")
    if not isinstance(items, list) or not items:
        raise ValueError("Supply a NASA batch manifest containing prepared NCHW tensors.")
    for item in items:
        if not isinstance(item, dict) or not isinstance(item.get("input"), str):
            raise ValueError("Each NASA item needs a prepared tensor path.")
        path = source.parent / Path(item["input"]).expanduser()
        if path.suffix.lower() != ".npy":
            raise ValueError(f"Expected a prepared NPY tensor: {path}")
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        if (array.shape != (1, 3, 256, 256) or array.dtype != np.float32
                or not np.isfinite(array).all() or array.min() < 0 or array.max() > 1
                or np.any(array[0, 2])):
            raise ValueError(f"{path.name}: expected normalized float32 FITC/DAPI and a zero plane on a 256 × 256 canvas.")


def authenticate_burden_model(source, manifest):
    value = manifest.get("model")
    if not isinstance(value, str) or not value.strip():
        raise ValueError("The assay manifest must identify the selected model file.")
    path = Path(source).resolve().parent / Path(value).expanduser()
    if sha256(path) != R1_ONNX_SHA:
        raise ValueError("The manifest model identity differs from the selected registered pipeline.")


def job_result_directory(job, launcher, data_root):
    if job.output and Path(job.output).is_dir():
        return Path(job.output)
    if job.hardware_requested and job.assay_id in (NASA, DNAI):
        prefix, filename = (("Results: ", "replay_receipt.json") if job.assay_id == NASA else
                            ("Running the historical NEF on the physical KL720. Evidence: ", "hardware_receipt.json"))
        lines = (launcher.parent / "console.txt").read_text(encoding="utf-8").splitlines()
        for line in lines:
            if line.startswith(prefix):
                folder = Path(line[len(prefix):]).resolve()
                if Path(data_root).resolve() in folder.parents and (folder / filename).is_file():
                    return folder
    return launcher.parent


def make_job(repo, inventory, model, mode, backend, source="", output="", *, resume=False, cancel=None,
             preflight=False):
    if preflight and (mode != RESEARCH or backend != NPU or resume):
        raise ValueError("KL720 input checks require a new KL720 research batch.")
    if backend not in choices(model, mode):
        raise ValueError("This model has no runner for the selected mode and backend.")
    root = Path(inventory["data_root"]).resolve()
    outside_repository(root, Path(repo).resolve())
    paths = inventory["runtimes"]
    kind = MODEL_RUNTIME[model]
    settings = Settings(sys.executable, str(root), paths[kind] or "", paths["plus"] or "",
                        inventory["port"], inventory["timeout_ms"])
    if mode == FROZEN and source:
        raise ValueError("Frozen replay takes its inputs from the registered evidence.")
    if mode == RESEARCH and source and Path(source).absolute() == example_path(root, model):
        source = str(prepare_example(root, model))
    prepared = mode == RESEARCH and model == NASA and Path(source).suffix.lower() == ".json"
    if resume and (mode != RESEARCH or backend not in (ONNX, TORCH) or prepared):
        raise ValueError("Resume is available for research acquisition CPU batches.")
    if mode == RESEARCH and (not source or not Path(source).exists()):
        raise ValueError("Select an existing research image, folder or assay manifest.")
    if backend == NPU:
        file_path(settings.kl720_python, "Kneron PLUS Python (RADEDGE_KL720_PYTHON)")
    fixed_runner = mode == FROZEN and model in (NASA, DNAI) and backend == NPU
    if fixed_runner:
        if output:
            raise ValueError("This reference runner assigns its own new output directory.")
        return settings, build_job(settings, repo, "deployment-run", model=model, selected_backend="kl720")
    destination = Path(output).expanduser().resolve() if output else root / "research_runs" / uuid4().hex
    if root not in destination.parents or (destination.exists() and not resume):
        raise ValueError("Choose a new output folder under the external data root, or resume the original CPU batch.")
    if resume and not destination.is_dir():
        raise ValueError("Choose the existing interrupted batch folder.")
    out = str(destination)
    physical = backend == NPU
    runtime_root = None
    if prepared:
        if physical:
            raise ValueError("Select a raw FITC/DAPI acquisition CSV or folder for research USB batches.")
        job = build_job(settings, repo, "run-assay", source, out)
        if (job.assay_id, job.backend) != (model, "cpu-onnx"):
            raise ValueError("Manifest assay or backend differs from the selected workflow.")
        manifest = read_object(Path(source))
        authenticate_burden_model(source, manifest)
        return settings, job
    if mode == RESEARCH and physical:
        python = file_path(settings.scientific_python, f"{kind} Python ({RUNTIMES[kind][0]})")
        command = [str(python), "-B", "-u", "-m", "radiation_edge_ai.research_usb_batch",
                   "--model", model, "--input", str(Path(source).resolve()), "--out", out,
                   "--data-root", str(root), "--plus-python", settings.kl720_python]
        if not preflight:
            command.append("--execute")
        if settings.kl720_port is not None:
            command.extend(["--port", str(settings.kl720_port)])
    elif mode == RESEARCH:
        python = file_path(settings.scientific_python, f"{kind} Python ({RUNTIMES[kind][0]})")
        module = "research_batch" if model == SPOT else "research_assay_batch"
        command = [str(python), "-B", "-u", "-m", "radiation_edge_ai." + module, "--model", model,
                   "--input", str(Path(source).resolve()), "--data-root", str(root), "--out", out]
        if model == SPOT:
            command.extend(["--backend", "onnx" if backend == ONNX else "pytorch"])
        if resume:
            command.append("--resume")
        if cancel:
            command.extend(["--cancel-file", str(cancel)])
    elif backend == ARCHIVE:
        command = [sys.executable, "-B", "-m", "radiation_edge_ai.reference_results",
                   "--model", model, "--data-root", str(root), "--out", out]
    elif model == DNAI and backend == ONNX:
        python = file_path(settings.scientific_python, "DNAi Python (RADEDGE_DNAI_PYTHON)")
        command = [str(python), "-B", "-u", "-m", "radiation_edge_ai.dna_fiber.research_reference_cpu",
                   "--data-root", str(root), "--out", out]
    else:
        scripts = Path(repo) / "scripts/windows"
        if model == SPOT:
            artifact = model_record("spotiflow/general", variant="full_int16_transport")["artifacts"]["physical_smoke"]
            relative, digest = artifact["path"], artifact["sha256"]
            smoke = root / relative
            if sha256(smoke) != digest:
                raise ValueError("The archived Spotiflow smoke receipt differs from the qualified identity.")
            runtime_root = spotiflow_reference_source(Path(repo).resolve(), json.loads(smoke.read_bytes()))
            python = file_path(settings.scientific_python, "Spotiflow Python")
            plus_site = Path(settings.kl720_python).parent.parent / "Lib/site-packages"
            command = [str(python), "-B", str(runtime_root / "scripts/windows/run_spotiflow_physical_panel.py"),
                       "--model", "spotiflow/general", "--variant", "full_int16_transport",
                       "--data-root", str(root), "--out", out, "--plus-site", str(plus_site),
                       "--smoke-receipt", str(root / relative), "--smoke-sha256", digest]
            if settings.kl720_port is not None:
                command.extend(["--port", str(settings.kl720_port)])
        else:
            relative, digest = catalogue()[RESNET16]["artifacts"]["physical_smoke"]
            command = ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                       str(scripts / "run_resnet_neural16_kl720.ps1"), "-Mode", "Training", "-Execute",
                       "-DataRoot", str(root), "-PlusPython", settings.kl720_python, "-Out", out,
                       "-SmokeReceipt", str(root / relative), "-SmokeSha256", digest]
        if sha256(root / relative) != digest:
            raise ValueError("The archived smoke receipt differs from the qualified identity.")
    selected = Path(source).resolve() if source and Path(source).is_file() else None
    action = PREFLIGHT if preflight else "research-workflow"
    return settings, Job(action, tuple(command), str(selected) if selected else None,
                         sha256(selected) if selected else None, backend, model, physical and not preflight, out,
                         str(runtime_root) if runtime_root else None)

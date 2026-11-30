"""Model-driven workstation discovery and dispatch to the qualified assay runners."""
from __future__ import annotations

import os
import json
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

from .desktop_runtime import Job, Settings, build_job, file_path, outside_repository, read_object, sha256
from .hardware.deployment_catalogue import DNAI, NASA, RESNET16, SPOT, catalogue, report
from .hardware.pretrained_models import model_record

FROZEN = "Frozen reference"
RESEARCH = "Research inputs"
ARCHIVE = "Review archived measurements"
NPU = "KL720 USB"
TORCH = "CPU · PyTorch"
ONNX = "CPU · ONNX"
MODELS = {
    NASA: ("NASA R1 v2", "53BP1 burden", "2,058 nuclei", (ONNX,)),
    DNAI: ("DNAi v3", "DNA-fiber tracts", "3 fields · 27 windows", (ONNX, NPU)),
    SPOT: ("Spotiflow general", "Fluorescent spots", "63 engineering crops", (ONNX, TORCH, NPU)),
    RESNET16: ("ResNet18 INT16", "53BP1 burden", "48 training witnesses", ()),
}
INPUT_SCOPE = {
    NASA: "Prepared NASA assay JSON. FITC, DAPI and a zero channel, center-padded to 256 × 256. Report sample means.",
    DNAI: "Prepared DNAi assay JSON. Use the registered three-channel, native-scale field and pixel-size contract.",
    SPOT: "One grayscale TIFF or NPY, 113–128 pixels on each axis. CPU also accepts a folder or CSV with an optional labelled nucleus mask.",
    RESNET16: "The guarded workflow replays the 48 frozen training witnesses.",
}
RUNTIMES = {
    "nasa": ("RADEDGE_NASA_PYTHON", "envs/nasa39/Scripts/python.exe"),
    "dnai": ("RADEDGE_DNAI_PYTHON", "envs/dnai311/Scripts/python.exe"),
    "spotiflow": ("RADEDGE_SPOTIFLOW_PYTHON", "scratch/spotiflow_pretrained_models_20261119_native_v1/venv/Scripts/python.exe"),
    "plus": ("RADEDGE_KL720_PYTHON", ""),
}

CPU_MODELS = {NASA: "a65718a8f07d5bcd8707bae78d8f730d56047db21e575fa55ba5396adc49a07e",
              DNAI: "bb8244208328d54d5b971b254abc1088f96691b286a607d28155fa606b158008"}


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
    defaults = Settings(data_root=str(data_root))
    settings_file = data_root / "config/desktop.json"
    saved = Settings.load(settings_file) if settings_file.is_file() else defaults
    for kind, (variable, relative) in RUNTIMES.items():
        fallback = data_root / relative if relative else Path.home() / "venvs/kneron720/Scripts/python.exe"
        configured = os.environ.get(variable)
        if kind == "plus":
            configured = configured or saved.kl720_python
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
            "port": saved.kl720_port, "timeout_ms": saved.kl720_timeout_ms}


def choices(model, mode):
    if mode not in (FROZEN, RESEARCH) or model not in MODELS:
        raise ValueError("Select a registered physical reference and input mode.")
    return (ARCHIVE, NPU) if mode == FROZEN else MODELS[model][3]


def source_checkout():
    base = Path(os.environ.get("RADEDGE_REPO_ROOT", Path(__file__).resolve().parents[2])).expanduser().resolve()
    if not (base / "scripts/windows/run_resnet_neural16_kl720.ps1").is_file():
        raise ValueError("Launch from the research checkout with start_radedge_desktop.ps1 or set RADEDGE_REPO_ROOT.")
    return base


def make_job(repo, inventory, model, mode, backend, source="", output="", *, resume=False, cancel=None):
    if backend not in choices(model, mode):
        raise ValueError("This model has no runner for the selected mode and backend.")
    root = Path(inventory["data_root"]).resolve()
    outside_repository(root, Path(repo).resolve())
    paths = inventory["runtimes"]
    kind = {NASA: "nasa", DNAI: "dnai", SPOT: "spotiflow", RESNET16: "nasa"}[model]
    settings = Settings(sys.executable, str(root), paths[kind] or "", paths["plus"] or "",
                        inventory["port"], inventory["timeout_ms"])
    if mode == FROZEN and source:
        raise ValueError("Frozen replay takes its inputs from the registered evidence.")
    if resume and (mode, model, backend) not in ((RESEARCH, SPOT, ONNX), (RESEARCH, SPOT, TORCH)):
        raise ValueError("Resume is available for Spotiflow CPU batches.")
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
    if mode == RESEARCH and model in (NASA, DNAI):
        expected = "kl720" if physical else "cpu-onnx"
        job = build_job(settings, repo, "run-assay", source, out)
        if (job.assay_id, job.backend) != (model, expected):
            raise ValueError("Manifest assay or backend differs from the selected workflow.")
        manifest = read_object(Path(source))
        entry = manifest.get("model")
        value = entry.get("path") if isinstance(entry, dict) and model == DNAI else entry
        if not isinstance(value, str) or not value.strip():
            raise ValueError("The assay manifest must identify the selected model file.")
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = (Path(source).resolve().parent if model == NASA else Path(repo)) / path
        digest = catalogue()[DNAI]["artifacts"]["nef"][1] if physical else CPU_MODELS[model]
        if sha256(path) != digest:
            raise ValueError("The manifest model identity differs from the selected registered pipeline.")
        return settings, job
    if mode == RESEARCH and physical:
        return settings, build_job(settings, repo, "deployment-run", source, out, model=model, selected_backend="kl720")
    if mode == RESEARCH:
        python = file_path(settings.scientific_python, "Spotiflow Python (RADEDGE_SPOTIFLOW_PYTHON)")
        command = [str(python), "-B", "-u", "-m", "radiation_edge_ai.research_batch",
                   "--model", model, "--backend", "onnx" if backend == ONNX else "pytorch",
                   "--input", str(Path(source).resolve()), "--data-root", str(root), "--out", out]
        if resume:
            command.append("--resume")
        if cancel:
            command.extend(["--cancel-file", str(cancel)])
    elif backend == ARCHIVE:
        command = [sys.executable, "-B", "-m", "radiation_edge_ai.reference_results",
                   "--model", model, "--data-root", str(root), "--out", out]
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
    return settings, Job("research-workflow", tuple(command), str(selected) if selected else None,
                         sha256(selected) if selected else None, backend, model, physical, out,
                         str(runtime_root) if runtime_root else None)

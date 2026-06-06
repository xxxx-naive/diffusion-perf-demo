"""Environment snapshot helpers for benchmark runs."""

from __future__ import annotations

import importlib.metadata
import platform
import shutil
import sys
from pathlib import Path
from typing import Any


DEFAULT_MODEL_ID = (
    "~/.cache/modelscope/hub/models/AI-ModelScope/stable-diffusion-v1-5"
)

PACKAGE_NAMES = (
    "diffusers",
    "transformers",
    "accelerate",
    "peft",
    "torch",
    "torchvision",
    "datasets",
    "pyarrow",
    "pandas",
    "xformers",
    "safetensors",
)


def package_version(package_name: str) -> str | None:
    """Return an installed package version, or None when it is missing."""
    try:
        return importlib.metadata.version(package_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def package_versions(package_names: tuple[str, ...] = PACKAGE_NAMES) -> dict[str, str]:
    versions: dict[str, str] = {}
    for name in package_names:
        versions[name] = package_version(name) or "not installed"
    return versions


def nsys_info() -> dict[str, Any]:
    path = shutil.which("nsys")
    return {
        "available": path is not None,
        "path": path,
    }


def python_info() -> dict[str, Any]:
    return {
        "executable": sys.executable,
        "version": sys.version.replace("\n", " "),
        "version_info": {
            "major": sys.version_info.major,
            "minor": sys.version_info.minor,
            "micro": sys.version_info.micro,
        },
        "platform": platform.platform(),
    }


def torch_info() -> dict[str, Any]:
    try:
        import torch
    except Exception as exc:  # pragma: no cover - depends on local environment.
        return {
            "available": False,
            "error": f"{type(exc).__name__}: {exc}",
        }

    info: dict[str, Any] = {
        "available": True,
        "version": torch.__version__,
        "cuda_version": getattr(torch.version, "cuda", None),
        "cuda_available": torch.cuda.is_available(),
        "cudnn_version": torch.backends.cudnn.version()
        if torch.backends.cudnn.is_available()
        else None,
        "driver_visible_device_count": 0,
        "devices": [],
    }

    try:
        device_count = torch.cuda.device_count()
        info["driver_visible_device_count"] = device_count
    except Exception as exc:
        info["device_count_error"] = f"{type(exc).__name__}: {exc}"
        return info

    if not info["cuda_available"]:
        return info

    devices: list[dict[str, Any]] = []
    for index in range(device_count):
        device: dict[str, Any] = {"index": index}
        try:
            props = torch.cuda.get_device_properties(index)
            device.update(
                {
                    "name": props.name,
                    "total_memory_gb": round(props.total_memory / 1024**3, 2),
                    "compute_capability": f"{props.major}.{props.minor}",
                    "multi_processor_count": props.multi_processor_count,
                }
            )
        except Exception as exc:
            device["error"] = f"{type(exc).__name__}: {exc}"
        devices.append(device)

    info["devices"] = devices
    return info


def collect_environment(
    *,
    model_id: str = DEFAULT_MODEL_ID,
    dtype: str | None = None,
    resolution: str | None = None,
    batch_size: int | None = None,
    steps: int | None = None,
) -> dict[str, Any]:
    """Collect a JSON-serializable environment snapshot."""
    model_path = Path(model_id).expanduser()
    return {
        "python": python_info(),
        "torch": torch_info(),
        "packages": package_versions(),
        "tools": {
            "nsys": nsys_info(),
        },
        "experiment": {
            "model_id": model_id,
            "model_path_exists": model_path.exists(),
            "dtype": dtype,
            "resolution": resolution,
            "batch_size": batch_size,
            "steps": steps,
        },
    }


def format_environment_text(env: dict[str, Any]) -> str:
    """Format an environment snapshot for terminal output."""
    lines: list[str] = []

    py = env["python"]
    lines.append("Python")
    lines.append(f"  executable: {py['executable']}")
    lines.append(f"  version: {py['version']}")
    lines.append(f"  platform: {py['platform']}")

    torch_env = env["torch"]
    lines.append("PyTorch / CUDA")
    if not torch_env.get("available"):
        lines.append("  torch: not available")
        lines.append(f"  error: {torch_env.get('error', 'unknown')}")
    else:
        lines.append(f"  torch: {torch_env.get('version')}")
        lines.append(f"  torch cuda version: {torch_env.get('cuda_version')}")
        lines.append(f"  cuda available: {torch_env.get('cuda_available')}")
        lines.append(f"  cudnn version: {torch_env.get('cudnn_version')}")
        lines.append(
            "  driver-visible device count: "
            f"{torch_env.get('driver_visible_device_count')}"
        )
        for device in torch_env.get("devices", []):
            if "error" in device:
                lines.append(f"  [{device['index']}] error: {device['error']}")
                continue
            lines.append(
                "  "
                f"[{device['index']}] {device['name']} | "
                f"{device['total_memory_gb']} GiB | "
                f"cc {device['compute_capability']} | "
                f"SMs {device['multi_processor_count']}"
            )

    lines.append("Packages")
    for name, version in env["packages"].items():
        lines.append(f"  {name}: {version}")

    nsys = env["tools"]["nsys"]
    lines.append("Tools")
    lines.append(f"  nsys available: {nsys['available']}")
    lines.append(f"  nsys path: {nsys['path']}")

    exp = env["experiment"]
    lines.append("Experiment Defaults")
    lines.append(f"  model id: {exp['model_id']}")
    lines.append(f"  model path exists: {exp['model_path_exists']}")
    lines.append(f"  dtype: {exp['dtype']}")
    lines.append(f"  resolution: {exp['resolution']}")
    lines.append(f"  batch size: {exp['batch_size']}")
    lines.append(f"  steps: {exp['steps']}")

    return "\n".join(lines)

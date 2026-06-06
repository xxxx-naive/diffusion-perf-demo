"""End-to-end Stable Diffusion pipeline benchmark."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from diffperf.env import DEFAULT_MODEL_ID, package_version
from diffperf.metrics import append_csv_row


DTYPE_CHOICES = ("fp32", "fp16", "bf16")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark Diffusers StableDiffusionPipeline text-to-image latency."
    )
    parser.add_argument(
        "--model-id",
        default=DEFAULT_MODEL_ID,
        help="Diffusers model id or local model directory.",
    )
    parser.add_argument(
        "--prompt",
        default="a photo of an astronaut riding a horse on mars",
        help="Text prompt used for generation.",
    )
    parser.add_argument(
        "--negative-prompt",
        default="",
        help="Negative prompt used for generation. Empty string disables it.",
    )
    parser.add_argument("--height", type=int, default=512, help="Output image height.")
    parser.add_argument("--width", type=int, default=512, help="Output image width.")
    parser.add_argument(
        "--num-inference-steps",
        type=int,
        default=30,
        help="Number of denoising steps.",
    )
    parser.add_argument(
        "--guidance-scale",
        type=float,
        default=7.5,
        help="Classifier-free guidance scale.",
    )
    parser.add_argument("--batch-size", type=int, default=1, help="Images per run.")
    parser.add_argument(
        "--dtype",
        choices=DTYPE_CHOICES,
        default="fp16",
        help="Torch dtype used when loading the pipeline.",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        help="Target device. Use 'cuda' to auto-prefer an A100 when visible.",
    )
    parser.add_argument(
        "--warmup-runs",
        type=int,
        default=1,
        help="Warmup generations before measured runs.",
    )
    parser.add_argument(
        "--measure-runs",
        type=int,
        default=3,
        help="Measured generations recorded to CSV.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Base random seed.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/infer/images"),
        help="Directory where generated images are saved.",
    )
    parser.add_argument(
        "--csv-path",
        type=Path,
        default=Path("results/infer/raw/pipeline_benchmark.csv"),
        help="CSV path for raw benchmark rows.",
    )
    parser.add_argument(
        "--enable-attention-slicing",
        action="store_true",
        help="Enable Diffusers attention slicing.",
    )
    parser.add_argument(
        "--enable-vae-slicing",
        action="store_true",
        help="Enable Diffusers VAE slicing.",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.height <= 0 or args.width <= 0:
        raise ValueError("--height and --width must be positive.")
    if args.height % 8 != 0 or args.width % 8 != 0:
        raise ValueError("--height and --width must be multiples of 8 for Stable Diffusion.")
    if args.num_inference_steps <= 0:
        raise ValueError("--num-inference-steps must be positive.")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive.")
    if args.warmup_runs < 0:
        raise ValueError("--warmup-runs cannot be negative.")
    if args.measure_runs <= 0:
        raise ValueError("--measure-runs must be positive.")


def import_runtime() -> tuple[Any, Any]:
    try:
        import torch
    except Exception as exc:
        raise RuntimeError(
            "PyTorch is required. Install a CUDA-enabled torch build in conda env 'diff2'."
        ) from exc

    try:
        from diffusers import StableDiffusionPipeline
    except Exception as exc:
        raise RuntimeError(
            "diffusers is required. Install dependencies with: "
            "python -m pip install -r requirements.txt"
        ) from exc

    return torch, StableDiffusionPipeline


def torch_dtype(torch: Any, dtype_name: str) -> Any:
    if dtype_name == "fp32":
        return torch.float32
    if dtype_name == "fp16":
        return torch.float16
    if dtype_name == "bf16":
        return torch.bfloat16
    raise ValueError(f"Unsupported dtype: {dtype_name}")


def resolve_device(torch: Any, device_arg: str) -> Any:
    if not device_arg.startswith("cuda"):
        raise ValueError("This benchmark currently requires --device cuda or cuda:<index>.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available, so GPU benchmark timing cannot run.")

    if device_arg == "cuda":
        a100_indices: list[int] = []
        for index in range(torch.cuda.device_count()):
            name = torch.cuda.get_device_name(index)
            if "A100" in name.upper():
                a100_indices.append(index)
        if a100_indices:
            return torch.device(f"cuda:{a100_indices[0]}")
        return torch.device("cuda")

    device = torch.device(device_arg)
    if device.type != "cuda":
        raise ValueError("This benchmark currently supports CUDA devices only.")
    if device.index is not None and device.index >= torch.cuda.device_count():
        raise ValueError(
            f"Requested {device_arg}, but only {torch.cuda.device_count()} CUDA devices "
            "are visible."
        )
    return device


def build_generators(torch: Any, device: Any, batch_size: int, seed: int) -> list[Any]:
    generators = []
    for offset in range(batch_size):
        generator = torch.Generator(device=device)
        generator.manual_seed(seed + offset)
        generators.append(generator)
    return generators


def load_pipeline(
    *,
    StableDiffusionPipeline: Any,
    model_id: str,
    dtype: Any,
    device: Any,
    enable_attention_slicing: bool,
    enable_vae_slicing: bool,
) -> Any:
    model_path = Path(model_id).expanduser()
    load_id = str(model_path) if model_path.exists() else model_id

    pipe = StableDiffusionPipeline.from_pretrained(
        load_id,
        torch_dtype=dtype,
        safety_checker=None,
        requires_safety_checker=False,
        local_files_only=model_path.exists(),
    )

    if enable_attention_slicing:
        if not hasattr(pipe, "enable_attention_slicing"):
            raise RuntimeError(
                "This diffusers version does not expose enable_attention_slicing()."
            )
        pipe.enable_attention_slicing()

    if enable_vae_slicing:
        if not hasattr(pipe, "enable_vae_slicing"):
            raise RuntimeError("This diffusers version does not expose enable_vae_slicing().")
        pipe.enable_vae_slicing()

    pipe = pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def generate_images(
    *,
    pipe: Any,
    torch: Any,
    device: Any,
    args: argparse.Namespace,
    seed: int,
) -> Any:
    prompt = [args.prompt] * args.batch_size
    negative_prompt = [args.negative_prompt] * args.batch_size
    if args.negative_prompt == "":
        negative_prompt = None

    generators = build_generators(torch, device, args.batch_size, seed)
    with torch.inference_mode():
        return pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            height=args.height,
            width=args.width,
            num_inference_steps=args.num_inference_steps,
            guidance_scale=args.guidance_scale,
            generator=generators,
        ).images


def save_images(
    *,
    images: list[Any],
    output_dir: Path,
    seed: int,
    run_index: int,
    run_kind: str,
) -> list[str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    image_paths: list[str] = []
    for batch_index, image in enumerate(images):
        image_path = output_dir / (
            f"pipeline_{run_kind}_run{run_index:03d}_seed{seed}_b{batch_index:02d}.png"
        )
        image.save(image_path)
        image_paths.append(str(image_path))
    return image_paths


def measured_run(
    *,
    pipe: Any,
    torch: Any,
    device: Any,
    args: argparse.Namespace,
    seed: int,
) -> tuple[list[Any], float, float, float]:
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)

    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    wall_start = perf_counter()
    start_event.record(torch.cuda.current_stream(device))
    images = generate_images(pipe=pipe, torch=torch, device=device, args=args, seed=seed)
    end_event.record(torch.cuda.current_stream(device))
    torch.cuda.synchronize(device)
    wall_time_s = perf_counter() - wall_start

    cuda_event_time_s = float(start_event.elapsed_time(end_event)) / 1000.0
    peak_memory_gb = torch.cuda.max_memory_allocated(device) / 1024**3
    return images, wall_time_s, cuda_event_time_s, peak_memory_gb


def environment_fields(torch: Any, device: Any, args: argparse.Namespace) -> dict[str, Any]:
    return {
        "gpu_name": torch.cuda.get_device_name(device),
        "torch_version": torch.__version__,
        "cuda_version": getattr(torch.version, "cuda", None),
        "diffusers_version": package_version("diffusers") or "not installed",
        "model_id": args.model_id,
        "height": args.height,
        "width": args.width,
        "steps": args.num_inference_steps,
        "guidance_scale": args.guidance_scale,
        "dtype": args.dtype,
        "batch_size": args.batch_size,
    }


def main() -> int:
    args = parse_args()
    validate_args(args)

    torch, StableDiffusionPipeline = import_runtime()
    device = resolve_device(torch, args.device)
    dtype = torch_dtype(torch, args.dtype)

    print(f"Loading model: {args.model_id}")
    print(f"Using device: {device} ({torch.cuda.get_device_name(device)})")
    print(f"Using dtype: {args.dtype}")

    pipe = load_pipeline(
        StableDiffusionPipeline=StableDiffusionPipeline,
        model_id=args.model_id,
        dtype=dtype,
        device=device,
        enable_attention_slicing=args.enable_attention_slicing,
        enable_vae_slicing=args.enable_vae_slicing,
    )

    for warmup_index in range(args.warmup_runs):
        warmup_seed = args.seed + warmup_index
        print(f"Warmup run {warmup_index + 1}/{args.warmup_runs} seed={warmup_seed}")
        _ = generate_images(
            pipe=pipe,
            torch=torch,
            device=device,
            args=args,
            seed=warmup_seed,
        )
        torch.cuda.synchronize(device)

    env_row = environment_fields(torch, device, args)

    for measure_index in range(args.measure_runs):
        run_seed = args.seed + args.warmup_runs + measure_index
        print(f"Measured run {measure_index + 1}/{args.measure_runs} seed={run_seed}")
        images, wall_time_s, cuda_event_time_s, peak_memory_gb = measured_run(
            pipe=pipe,
            torch=torch,
            device=device,
            args=args,
            seed=run_seed,
        )
        image_paths = save_images(
            images=images,
            output_dir=args.output_dir,
            seed=run_seed,
            run_index=measure_index,
            run_kind="measured",
        )

        row = {
            **env_row,
            "device": str(device),
            "run_index": measure_index,
            "seed": run_seed,
            "warmup_runs": args.warmup_runs,
            "measure_runs": args.measure_runs,
            "attention_slicing": args.enable_attention_slicing,
            "vae_slicing": args.enable_vae_slicing,
            "wall_time_s": wall_time_s,
            "cuda_event_time_s": cuda_event_time_s,
            "peak_memory_gb": peak_memory_gb,
            "image_path": json.dumps(image_paths, ensure_ascii=True),
        }
        append_csv_row(args.csv_path, row)
        print(
            "  "
            f"wall={wall_time_s:.4f}s cuda_event={cuda_event_time_s:.4f}s "
            f"peak_memory={peak_memory_gb:.3f}GiB images={image_paths}"
        )

    print(f"Saved raw metrics to {args.csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

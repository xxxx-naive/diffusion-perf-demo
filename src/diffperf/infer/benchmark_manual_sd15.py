"""Manual SD1.5 pipeline benchmark with stage timing."""

from __future__ import annotations

import argparse
import json
import sys
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter
from typing import Any, Iterator

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from diffperf.env import DEFAULT_MODEL_ID, package_version
from diffperf.metrics import append_csv_row
from diffperf.nvtx import profile_range
from diffperf.torch_profile import export_profiler_outputs, torch_profiler_context


DTYPE_CHOICES = ("fp32", "fp16", "bf16")
SCHEDULER_CHOICES = ("default", "ddim", "euler", "dpmpp")
ATTENTION_BACKEND_CHOICES = ("default", "sdpa", "xformers")


def warn(message: str) -> None:
    print(f"WARNING: {message}", file=sys.stderr)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Manually run SD1.5 StableDiffusionPipeline components with stage timing."
    )
    parser.add_argument(
        "--model-id",
        default=DEFAULT_MODEL_ID,
        help="Diffusers model id or local SD1.5 model directory.",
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
        default=Path("results/infer/raw/manual_sd15_benchmark.csv"),
        help="CSV path for raw benchmark rows.",
    )
    parser.add_argument(
        "--experiment-name",
        default="manual_sd15",
        help="Experiment name written to CSV for grouping runs.",
    )
    parser.add_argument(
        "--ablation-run-id",
        default="",
        help="Ablation run id written to CSV. Empty string means no ablation grouping.",
    )
    parser.add_argument(
        "--ablation-case",
        default="",
        help="Ablation case name written to CSV. Empty string means no ablation case.",
    )
    parser.add_argument(
        "--config-id",
        default="",
        help="Stable configuration id written to CSV and included in image filenames.",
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
    parser.add_argument(
        "--channels-last",
        action="store_true",
        help="Set UNet and VAE modules to channels_last memory format.",
    )
    parser.add_argument(
        "--compile-unet",
        action="store_true",
        help="Compile pipe.unet with torch.compile. Warmup absorbs cold-start compile time.",
    )
    parser.add_argument(
        "--compile-vae",
        action="store_true",
        help="Try to compile pipe.vae.decode with torch.compile; warn and skip if unsupported.",
    )
    parser.add_argument(
        "--compile-mode",
        default="reduce-overhead",
        help="torch.compile mode used by --compile-unet and --compile-vae.",
    )
    parser.add_argument(
        "--disable-safety-checker",
        dest="disable_safety_checker",
        action="store_true",
        default=True,
        help="Disable safety checker. This is the default to preserve benchmark behavior.",
    )
    parser.add_argument(
        "--enable-safety-checker",
        dest="disable_safety_checker",
        action="store_false",
        help="Enable safety checker for comparison with non-core pipeline overhead.",
    )
    parser.add_argument(
        "--attention-backend",
        choices=ATTENTION_BACKEND_CHOICES,
        default="default",
        help="Attention backend: default keeps Diffusers behavior; sdpa requests PyTorch SDPA; xformers requires xformers.",
    )
    parser.add_argument(
        "--cache-prompt-embeds",
        action="store_true",
        help="Cache prompt embeddings after warmup and skip text encoder in measured runs.",
    )
    parser.add_argument(
        "--scheduler",
        choices=SCHEDULER_CHOICES,
        default="default",
        help="Scheduler used for the denoising loop.",
    )
    parser.add_argument(
        "--torch-profiler",
        action="store_true",
        help=(
            "Enable torch.profiler around measured runs and export a Chrome trace JSON. "
            "Profiler overhead means these runs should be used for explanation, not final latency."
        ),
    )
    parser.add_argument(
        "--torch-profiler-dir",
        type=Path,
        default=Path("traces/infer/torch_profiler"),
        help="Directory for torch.profiler JSON traces and top-op summaries.",
    )
    parser.add_argument(
        "--torch-profiler-name",
        default="",
        help="Optional file stem for torch.profiler outputs.",
    )
    parser.add_argument(
        "--torch-profiler-record-shapes",
        action="store_true",
        help="Record tensor shapes in torch.profiler. Useful but increases overhead and trace size.",
    )
    parser.add_argument(
        "--torch-profiler-profile-memory",
        action="store_true",
        help="Record memory events in torch.profiler. Useful but increases overhead and trace size.",
    )
    parser.add_argument(
        "--torch-profiler-with-stack",
        action="store_true",
        help="Record Python stack traces in torch.profiler. This can create large traces.",
    )
    parser.add_argument(
        "--torch-profiler-row-limit",
        type=int,
        default=30,
        help="Number of top ops written to torch.profiler text/CSV summaries.",
    )
    parser.add_argument(
        "--torch-profiler-sort-by",
        default="self_cuda_time_total",
        help="Profiler table sort key, for example self_cuda_time_total or cuda_time_total.",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.height <= 0 or args.width <= 0:
        raise ValueError("--height and --width must be positive.")
    if args.height % 8 != 0 or args.width % 8 != 0:
        raise ValueError("--height and --width must be multiples of 8 for SD1.5.")
    if args.num_inference_steps <= 0:
        raise ValueError("--num-inference-steps must be positive.")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive.")
    if args.warmup_runs < 0:
        raise ValueError("--warmup-runs cannot be negative.")
    if args.measure_runs <= 0:
        raise ValueError("--measure-runs must be positive.")
    if args.attention_backend == "xformers" and package_version("xformers") is None:
        raise RuntimeError(
            "--attention-backend xformers was requested, but xformers is not installed. "
            "Install xformers in env diff2 or use --attention-backend default/sdpa."
        )
    if (args.compile_unet or args.compile_vae) and args.warmup_runs == 0:
        warn(
            "torch.compile was requested with --warmup-runs 0; the first measured run "
            "may include cold-start compile time."
        )
    if args.torch_profiler and args.measure_runs > 1:
        warn(
            "torch.profiler is enabled across multiple measured runs. This is useful for "
            "timeline inspection, but profiler overhead should not be treated as final latency."
        )
    if args.torch_profiler_row_limit <= 0:
        raise ValueError("--torch-profiler-row-limit must be positive.")


def import_runtime() -> tuple[Any, Any, dict[str, Any]]:
    try:
        import torch
    except Exception as exc:
        raise RuntimeError(
            "PyTorch is required. Install a CUDA-enabled torch build in conda env 'diff2'."
        ) from exc

    try:
        from diffusers import (
            DDIMScheduler,
            DPMSolverMultistepScheduler,
            EulerDiscreteScheduler,
            StableDiffusionPipeline,
        )
    except Exception as exc:
        raise RuntimeError(
            "diffusers is required. Install dependencies with: "
            "python -m pip install -r requirements.txt"
        ) from exc

    scheduler_classes = {
        "ddim": DDIMScheduler,
        "euler": EulerDiscreteScheduler,
        "dpmpp": DPMSolverMultistepScheduler,
    }
    return torch, StableDiffusionPipeline, scheduler_classes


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


@contextmanager
def timed_profile_range(
    *,
    torch: Any,
    device: Any,
    name: str,
    timings: dict[str, float],
    key: str,
    accumulate: bool = False,
) -> Iterator[None]:
    torch.cuda.synchronize(device)
    start = perf_counter()
    with profile_range(name):
        yield
    torch.cuda.synchronize(device)
    elapsed = perf_counter() - start
    if accumulate:
        timings[key] = timings.get(key, 0.0) + elapsed
    else:
        timings[key] = elapsed


def load_pipeline(
    *,
    StableDiffusionPipeline: Any,
    model_id: str,
    dtype: Any,
    device: Any,
    disable_safety_checker: bool,
    enable_attention_slicing: bool,
    enable_vae_slicing: bool,
) -> Any:
    model_path = Path(model_id).expanduser()
    load_id = str(model_path) if model_path.exists() else model_id

    load_kwargs = {
        "torch_dtype": dtype,
        "local_files_only": model_path.exists(),
    }
    if disable_safety_checker:
        load_kwargs.update(
            {
                "safety_checker": None,
                "requires_safety_checker": False,
            }
        )

    pipe = StableDiffusionPipeline.from_pretrained(
        load_id,
        **load_kwargs,
    )
    pipe._diffperf_attention_slicing_applied = False
    pipe._diffperf_vae_slicing_applied = False

    if enable_attention_slicing:
        if not hasattr(pipe, "enable_attention_slicing"):
            warn(
                "--enable-attention-slicing was requested, but this Diffusers version "
                "does not expose enable_attention_slicing(); skipping."
            )
        else:
            try:
                pipe.enable_attention_slicing()
                pipe._diffperf_attention_slicing_applied = True
                print("Applied Diffusers attention slicing.")
            except Exception as exc:
                warn(
                    "--enable-attention-slicing failed during setup; skipping. "
                    f"{type(exc).__name__}: {exc}"
                )

    if enable_vae_slicing:
        if not hasattr(pipe, "enable_vae_slicing"):
            warn(
                "--enable-vae-slicing was requested, but this Diffusers version does not "
                "expose enable_vae_slicing(); skipping."
            )
        else:
            try:
                pipe.enable_vae_slicing()
                pipe._diffperf_vae_slicing_applied = True
                print("Applied Diffusers VAE slicing.")
            except Exception as exc:
                warn(
                    "--enable-vae-slicing failed during setup; skipping. "
                    f"{type(exc).__name__}: {exc}"
                )

    pipe = pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def apply_channels_last(pipe: Any, torch: Any) -> bool:
    applied = True
    for module_name in ("unet", "vae"):
        module = getattr(pipe, module_name, None)
        if module is None:
            warn(f"--channels-last requested but pipe.{module_name} is missing; skipping it.")
            applied = False
            continue
        try:
            module.to(memory_format=torch.channels_last)
        except Exception as exc:
            warn(
                f"--channels-last could not be applied to pipe.{module_name}: "
                f"{type(exc).__name__}: {exc}"
            )
            applied = False
    if applied:
        print("Applied channels_last memory format to UNet and VAE.")
    return applied


def apply_attention_backend(pipe: Any, torch: Any, attention_backend: str) -> str:
    if attention_backend == "default":
        return "default"

    if attention_backend == "sdpa":
        if not hasattr(torch.nn.functional, "scaled_dot_product_attention"):
            warn("PyTorch SDPA is unavailable; keeping Diffusers default attention backend.")
            return "default"
        try:
            from diffusers.models.attention_processor import AttnProcessor2_0
        except Exception as exc:
            warn(
                "Could not import Diffusers AttnProcessor2_0 for SDPA; "
                f"keeping default attention backend. {type(exc).__name__}: {exc}"
            )
            return "default"
        if not hasattr(pipe.unet, "set_attn_processor"):
            warn("pipe.unet.set_attn_processor is unavailable; keeping default attention backend.")
            return "default"
        pipe.unet.set_attn_processor(AttnProcessor2_0())
        print("Applied attention backend: sdpa.")
        return "sdpa"

    if attention_backend == "xformers":
        if not hasattr(pipe, "enable_xformers_memory_efficient_attention"):
            raise RuntimeError(
                "--attention-backend xformers was requested, but this Diffusers version "
                "does not expose enable_xformers_memory_efficient_attention()."
            )
        pipe.enable_xformers_memory_efficient_attention()
        print("Applied attention backend: xformers.")
        return "xformers"

    raise ValueError(f"Unsupported attention backend: {attention_backend}")


def apply_compile_unet(pipe: Any, torch: Any, compile_mode: str) -> bool:
    if not hasattr(torch, "compile"):
        warn("--compile-unet requested but torch.compile is unavailable; skipping.")
        return False
    try:
        pipe.unet = torch.compile(pipe.unet, mode=compile_mode)
    except Exception as exc:
        warn(f"--compile-unet failed during setup; skipping. {type(exc).__name__}: {exc}")
        return False
    print(f"Applied torch.compile to UNet with mode={compile_mode}.")
    return True


def apply_compile_vae(pipe: Any, torch: Any, compile_mode: str) -> bool:
    if not hasattr(torch, "compile"):
        warn("--compile-vae requested but torch.compile is unavailable; skipping.")
        return False
    if not hasattr(pipe.vae, "decode"):
        warn("--compile-vae requested but pipe.vae.decode is unavailable; skipping.")
        return False
    try:
        pipe._diffperf_vae_decode = torch.compile(pipe.vae.decode, mode=compile_mode)
    except Exception as exc:
        warn(f"--compile-vae failed during setup; skipping. {type(exc).__name__}: {exc}")
        return False
    print(f"Applied torch.compile to VAE decode with mode={compile_mode}.")
    return True


def apply_optimizations(pipe: Any, torch: Any, args: argparse.Namespace) -> dict[str, Any]:
    state: dict[str, Any] = {
        "channels_last": args.channels_last,
        "channels_last_applied": False,
        "compile_unet": args.compile_unet,
        "compile_unet_applied": False,
        "compile_vae": args.compile_vae,
        "compile_vae_applied": False,
        "compile_mode": args.compile_mode,
        "disable_safety_checker": args.disable_safety_checker,
        "attention_slicing": args.enable_attention_slicing,
        "attention_slicing_applied": getattr(pipe, "_diffperf_attention_slicing_applied", False),
        "vae_slicing": args.enable_vae_slicing,
        "vae_slicing_applied": getattr(pipe, "_diffperf_vae_slicing_applied", False),
        "attention_backend": args.attention_backend,
        "attention_backend_applied": "default",
    }

    state["attention_backend_applied"] = apply_attention_backend(
        pipe,
        torch,
        args.attention_backend,
    )

    if args.channels_last:
        state["channels_last_applied"] = apply_channels_last(pipe, torch)

    if args.compile_unet:
        state["compile_unet_applied"] = apply_compile_unet(
            pipe,
            torch,
            args.compile_mode,
        )

    if args.compile_vae:
        state["compile_vae_applied"] = apply_compile_vae(
            pipe,
            torch,
            args.compile_mode,
        )

    return state


def configure_scheduler(pipe: Any, scheduler_name: str, scheduler_classes: dict[str, Any]) -> None:
    if scheduler_name == "default":
        return
    scheduler_cls = scheduler_classes[scheduler_name]
    pipe.scheduler = scheduler_cls.from_config(pipe.scheduler.config)


def prompt_inputs(args: argparse.Namespace) -> tuple[list[str], list[str] | None]:
    prompt = [args.prompt] * args.batch_size
    negative_prompt = None
    if args.negative_prompt:
        negative_prompt = [args.negative_prompt] * args.batch_size
    return prompt, negative_prompt


def safe_file_component(value: str) -> str:
    safe = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in value)
    return safe.strip("_")


def encode_prompt_embeds(
    *,
    pipe: Any,
    args: argparse.Namespace,
    device: Any,
    do_classifier_free_guidance: bool,
) -> tuple[Any, Any]:
    prompt, negative_prompt = prompt_inputs(args)
    return pipe.encode_prompt(
        prompt=prompt,
        device=device,
        num_images_per_prompt=1,
        do_classifier_free_guidance=do_classifier_free_guidance,
        negative_prompt=negative_prompt,
    )


def prompt_embeds_for_unet(torch: Any, prompt_embeds: Any, negative_prompt_embeds: Any) -> Any:
    if negative_prompt_embeds is None:
        return prompt_embeds
    return torch.cat([negative_prompt_embeds, prompt_embeds])


def get_unet_config(pipe: Any) -> Any:
    if hasattr(pipe.unet, "config"):
        return pipe.unet.config
    original_unet = getattr(pipe.unet, "_orig_mod", None)
    if original_unet is not None and hasattr(original_unet, "config"):
        return original_unet.config
    raise RuntimeError("Could not find UNet config on pipe.unet or compiled pipe.unet._orig_mod.")


def prepare_latents(
    *,
    pipe: Any,
    torch: Any,
    device: Any,
    args: argparse.Namespace,
    prompt_embeds: Any,
    seed: int,
) -> tuple[Any, list[Any]]:
    generators = build_generators(torch, device, args.batch_size, seed)
    unet_config = get_unet_config(pipe)
    latents = pipe.prepare_latents(
        batch_size=args.batch_size,
        num_channels_latents=unet_config.in_channels,
        height=args.height,
        width=args.width,
        dtype=prompt_embeds.dtype,
        device=device,
        generator=generators,
        latents=None,
    )
    return latents, generators


def run_denoising_loop(
    *,
    pipe: Any,
    torch: Any,
    device: Any,
    args: argparse.Namespace,
    latents: Any,
    prompt_embeds: Any,
    generators: list[Any],
    do_classifier_free_guidance: bool,
    timings: dict[str, float],
) -> Any:
    pipe.scheduler.set_timesteps(args.num_inference_steps, device=device)
    timesteps = pipe.scheduler.timesteps
    extra_step_kwargs = pipe.prepare_extra_step_kwargs(generators, eta=0.0)

    with timed_profile_range(
        torch=torch,
        device=device,
        name="denoising_loop",
        timings=timings,
        key="denoising_loop_s",
    ):
        for timestep in timesteps:
            latent_model_input = (
                torch.cat([latents] * 2) if do_classifier_free_guidance else latents
            )
            if hasattr(pipe.scheduler, "scale_model_input"):
                latent_model_input = pipe.scheduler.scale_model_input(
                    latent_model_input,
                    timestep,
                )

            with timed_profile_range(
                torch=torch,
                device=device,
                name="unet_forward",
                timings=timings,
                key="unet_forward_total_s",
                accumulate=True,
            ):
                noise_pred = pipe.unet(
                    latent_model_input,
                    timestep,
                    encoder_hidden_states=prompt_embeds,
                    return_dict=False,
                )[0]

            with timed_profile_range(
                torch=torch,
                device=device,
                name="cfg_combine",
                timings=timings,
                key="cfg_combine_total_s",
                accumulate=True,
            ):
                if do_classifier_free_guidance:
                    noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
                    noise_pred = noise_pred_uncond + args.guidance_scale * (
                        noise_pred_text - noise_pred_uncond
                    )

            with timed_profile_range(
                torch=torch,
                device=device,
                name="scheduler_step",
                timings=timings,
                key="scheduler_step_total_s",
                accumulate=True,
            ):
                latents = pipe.scheduler.step(
                    noise_pred,
                    timestep,
                    latents,
                    **extra_step_kwargs,
                    return_dict=False,
                )[0]

    return latents


def decode_latents(pipe: Any, latents: Any) -> Any:
    latents = latents / pipe.vae.config.scaling_factor
    using_compiled_decode = hasattr(pipe, "_diffperf_vae_decode")
    decode_fn = getattr(pipe, "_diffperf_vae_decode", pipe.vae.decode)
    try:
        return decode_fn(latents, return_dict=False)[0]
    except Exception as exc:
        if not using_compiled_decode:
            raise
        warn(
            "--compile-vae failed during decode; falling back to eager VAE decode. "
            f"{type(exc).__name__}: {exc}"
        )
        pipe._diffperf_vae_decode = pipe.vae.decode
        pipe._diffperf_compile_vae_runtime_failed = True
        return pipe.vae.decode(latents, return_dict=False)[0]


def postprocess_and_save(
    *,
    pipe: Any,
    images_tensor: Any,
    device: Any,
    dtype: Any,
    disable_safety_checker: bool,
    output_dir: Path,
    config_id: str,
    seed: int,
    run_index: int,
    run_kind: str,
) -> list[str]:
    do_denormalize = [True] * images_tensor.shape[0]
    if not disable_safety_checker:
        if getattr(pipe, "safety_checker", None) is None:
            warn("Safety checker was requested but is not loaded; skipping safety check.")
        elif not hasattr(pipe, "run_safety_checker"):
            warn("Safety checker was requested but run_safety_checker is unavailable; skipping.")
        else:
            images_tensor, has_nsfw_concept = pipe.run_safety_checker(
                images_tensor,
                device,
                dtype,
            )
            if has_nsfw_concept is not None:
                do_denormalize = [not has_nsfw for has_nsfw in has_nsfw_concept]

    images = pipe.image_processor.postprocess(
        images_tensor,
        output_type="pil",
        do_denormalize=do_denormalize,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    image_paths: list[str] = []
    config_part = safe_file_component(config_id)
    for batch_index, image in enumerate(images):
        name_parts = ["manual_sd15"]
        if config_part:
            name_parts.append(config_part)
        name_parts.extend(
            [
                run_kind,
                f"run{run_index:03d}",
                f"seed{seed}",
                f"b{batch_index:02d}",
            ]
        )
        image_path = output_dir / (
            "_".join(name_parts) + ".png"
        )
        image.save(image_path)
        image_paths.append(str(image_path))
    return image_paths


def manual_generate(
    *,
    pipe: Any,
    torch: Any,
    device: Any,
    args: argparse.Namespace,
    seed: int,
    run_index: int,
    run_kind: str,
    cached_prompt_embeds: tuple[Any, Any] | None,
    save_image: bool,
) -> tuple[dict[str, float], list[str]]:
    timings: dict[str, float] = {
        "text_encode_s": 0.0,
        "denoising_loop_s": 0.0,
        "unet_forward_total_s": 0.0,
        "cfg_combine_total_s": 0.0,
        "scheduler_step_total_s": 0.0,
        "vae_decode_s": 0.0,
        "postprocess_s": 0.0,
    }

    unet_config = get_unet_config(pipe)
    do_classifier_free_guidance = args.guidance_scale > 1.0 and unet_config.time_cond_proj_dim is None

    torch.cuda.synchronize(device)
    total_start = perf_counter()

    with torch.inference_mode():
        if cached_prompt_embeds is None:
            with timed_profile_range(
                torch=torch,
                device=device,
                name="text_encode",
                timings=timings,
                key="text_encode_s",
            ):
                prompt_embeds, negative_prompt_embeds = encode_prompt_embeds(
                    pipe=pipe,
                    args=args,
                    device=device,
                    do_classifier_free_guidance=do_classifier_free_guidance,
                )
        else:
            prompt_embeds, negative_prompt_embeds = cached_prompt_embeds

        prompt_embeds = prompt_embeds_for_unet(torch, prompt_embeds, negative_prompt_embeds)

        with timed_profile_range(
            torch=torch,
            device=device,
            name="prepare_latents",
            timings=timings,
            key="prepare_latents_s",
        ):
            latents, generators = prepare_latents(
                pipe=pipe,
                torch=torch,
                device=device,
                args=args,
                prompt_embeds=prompt_embeds,
                seed=seed,
            )

        latents = run_denoising_loop(
            pipe=pipe,
            torch=torch,
            device=device,
            args=args,
            latents=latents,
            prompt_embeds=prompt_embeds,
            generators=generators,
            do_classifier_free_guidance=do_classifier_free_guidance,
            timings=timings,
        )

        with timed_profile_range(
            torch=torch,
            device=device,
            name="vae_decode",
            timings=timings,
            key="vae_decode_s",
        ):
            images_tensor = decode_latents(pipe, latents)

        image_paths: list[str] = []
        with timed_profile_range(
            torch=torch,
            device=device,
            name="postprocess",
            timings=timings,
            key="postprocess_s",
        ):
            if save_image:
                image_paths = postprocess_and_save(
                    pipe=pipe,
                    images_tensor=images_tensor,
                    device=device,
                    dtype=prompt_embeds.dtype,
                    disable_safety_checker=args.disable_safety_checker,
                    output_dir=args.output_dir,
                    config_id=args.config_id,
                    seed=seed,
                    run_index=run_index,
                    run_kind=run_kind,
                )
            else:
                if not args.disable_safety_checker:
                    if getattr(pipe, "safety_checker", None) is None:
                        warn("Safety checker was requested but is not loaded; skipping safety check.")
                    elif hasattr(pipe, "run_safety_checker"):
                        images_tensor, _has_nsfw = pipe.run_safety_checker(
                            images_tensor,
                            device,
                            prompt_embeds.dtype,
                        )
                _ = pipe.image_processor.postprocess(
                    images_tensor,
                    output_type="pil",
                    do_denormalize=[True] * images_tensor.shape[0],
                )

    torch.cuda.synchronize(device)
    timings["total_latency_s"] = perf_counter() - total_start
    return timings, image_paths


def cache_prompt_embeds(
    *,
    pipe: Any,
    torch: Any,
    device: Any,
    args: argparse.Namespace,
) -> tuple[Any, Any]:
    unet_config = get_unet_config(pipe)
    do_classifier_free_guidance = args.guidance_scale > 1.0 and unet_config.time_cond_proj_dim is None
    with torch.inference_mode(), profile_range("text_encode"):
        return encode_prompt_embeds(
            pipe=pipe,
            args=args,
            device=device,
            do_classifier_free_guidance=do_classifier_free_guidance,
        )


def environment_fields(
    torch: Any,
    device: Any,
    args: argparse.Namespace,
    optimization_state: dict[str, Any],
) -> dict[str, Any]:
    profiler_name = torch_profiler_output_name(args)
    profiler_trace_path = (
        str(args.torch_profiler_dir / f"{profiler_name}.json")
        if args.torch_profiler
        else ""
    )
    return {
        "gpu_name": torch.cuda.get_device_name(device),
        "torch_version": torch.__version__,
        "cuda_version": getattr(torch.version, "cuda", None),
        "diffusers_version": package_version("diffusers") or "not installed",
        "model_id": args.model_id,
        "experiment_name": args.experiment_name,
        "ablation_run_id": args.ablation_run_id,
        "ablation_case": args.ablation_case,
        "config_id": args.config_id,
        "height": args.height,
        "width": args.width,
        "steps": args.num_inference_steps,
        "guidance_scale": args.guidance_scale,
        "dtype": args.dtype,
        "batch_size": args.batch_size,
        "channels_last": optimization_state["channels_last"],
        "channels_last_applied": optimization_state["channels_last_applied"],
        "compile_unet": optimization_state["compile_unet"],
        "compile_unet_applied": optimization_state["compile_unet_applied"],
        "compile_vae": optimization_state["compile_vae"],
        "compile_vae_applied": optimization_state["compile_vae_applied"],
        "compile_vae_runtime_failed": False,
        "compile_mode": optimization_state["compile_mode"],
        "disable_safety_checker": optimization_state["disable_safety_checker"],
        "attention_slicing": optimization_state["attention_slicing"],
        "attention_slicing_applied": optimization_state["attention_slicing_applied"],
        "vae_slicing": optimization_state["vae_slicing"],
        "vae_slicing_applied": optimization_state["vae_slicing_applied"],
        "attention_backend": optimization_state["attention_backend"],
        "attention_backend_applied": optimization_state["attention_backend_applied"],
        "torch_profiler": args.torch_profiler,
        "torch_profiler_trace_path": profiler_trace_path,
        "torch_profiler_record_shapes": args.torch_profiler_record_shapes,
        "torch_profiler_profile_memory": args.torch_profiler_profile_memory,
        "torch_profiler_with_stack": args.torch_profiler_with_stack,
    }


def torch_profiler_output_name(args: argparse.Namespace) -> str:
    if args.torch_profiler_name:
        return safe_file_component(args.torch_profiler_name) or "torch_profiler"

    parts = [
        args.ablation_run_id or args.experiment_name,
        args.config_id or args.ablation_case or args.scheduler,
        f"steps{args.num_inference_steps}",
        args.dtype,
        f"seed{args.seed}",
    ]
    return safe_file_component("_".join(part for part in parts if part)) or "torch_profiler"


def torch_profiler_extra_fields(
    *,
    torch: Any,
    device: Any,
    args: argparse.Namespace,
) -> dict[str, Any]:
    return {
        "gpu_name": torch.cuda.get_device_name(device),
        "torch_version": torch.__version__,
        "cuda_version": getattr(torch.version, "cuda", None),
        "diffusers_version": package_version("diffusers") or "not installed",
        "model_id": args.model_id,
        "experiment_name": args.experiment_name,
        "ablation_run_id": args.ablation_run_id,
        "ablation_case": args.ablation_case,
        "config_id": args.config_id,
        "scheduler": args.scheduler,
        "steps": args.num_inference_steps,
        "height": args.height,
        "width": args.width,
        "dtype": args.dtype,
        "batch_size": args.batch_size,
        "sort_by": args.torch_profiler_sort_by,
    }


def main() -> int:
    args = parse_args()
    validate_args(args)

    torch, StableDiffusionPipeline, scheduler_classes = import_runtime()
    device = resolve_device(torch, args.device)
    dtype = torch_dtype(torch, args.dtype)

    print(f"Loading model: {args.model_id}")
    print(f"Using device: {device} ({torch.cuda.get_device_name(device)})")
    print(f"Using dtype: {args.dtype}")
    print(f"Using scheduler: {args.scheduler}")
    print(f"Attention backend: {args.attention_backend}")

    pipe = load_pipeline(
        StableDiffusionPipeline=StableDiffusionPipeline,
        model_id=args.model_id,
        dtype=dtype,
        device=device,
        disable_safety_checker=args.disable_safety_checker,
        enable_attention_slicing=args.enable_attention_slicing,
        enable_vae_slicing=args.enable_vae_slicing,
    )
    configure_scheduler(pipe, args.scheduler, scheduler_classes)
    optimization_state = apply_optimizations(pipe, torch, args)

    for warmup_index in range(args.warmup_runs):
        warmup_seed = args.seed + warmup_index
        print(f"Warmup run {warmup_index + 1}/{args.warmup_runs} seed={warmup_seed}")
        _timings, _paths = manual_generate(
            pipe=pipe,
            torch=torch,
            device=device,
            args=args,
            seed=warmup_seed,
            run_index=warmup_index,
            run_kind="warmup",
            cached_prompt_embeds=None,
            save_image=False,
        )

    cached_prompt_embeds = None
    if args.cache_prompt_embeds:
        print("Caching prompt embeddings after warmup.")
        cached_prompt_embeds = cache_prompt_embeds(
            pipe=pipe,
            torch=torch,
            device=device,
            args=args,
        )
        torch.cuda.synchronize(device)

    env_row = environment_fields(torch, device, args, optimization_state)

    active_profiler = None
    with torch_profiler_context(
        torch=torch,
        enabled=args.torch_profiler,
        record_shapes=args.torch_profiler_record_shapes,
        profile_memory=args.torch_profiler_profile_memory,
        with_stack=args.torch_profiler_with_stack,
    ) as profiler:
        active_profiler = profiler
        for measure_index in range(args.measure_runs):
            run_seed = args.seed + args.warmup_runs + measure_index
            print(f"Measured run {measure_index + 1}/{args.measure_runs} seed={run_seed}")
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            with profile_range(f"measured_run_{measure_index}"):
                timings, image_paths = manual_generate(
                    pipe=pipe,
                    torch=torch,
                    device=device,
                    args=args,
                    seed=run_seed,
                    run_index=measure_index,
                    run_kind="measured",
                    cached_prompt_embeds=cached_prompt_embeds,
                    save_image=True,
                )
            peak_memory_gb = torch.cuda.max_memory_allocated(device) / 1024**3

            row = {
                **env_row,
                "device": str(device),
                "scheduler": args.scheduler,
                "run_index": measure_index,
                "seed": run_seed,
                "warmup_runs": args.warmup_runs,
                "measure_runs": args.measure_runs,
                "attention_slicing": args.enable_attention_slicing,
                "vae_slicing": args.enable_vae_slicing,
                "cache_prompt_embeds": args.cache_prompt_embeds,
                "compile_vae_runtime_failed": getattr(
                    pipe,
                    "_diffperf_compile_vae_runtime_failed",
                    False,
                ),
                "total_latency_s": timings["total_latency_s"],
                "text_encode_s": timings["text_encode_s"],
                "prepare_latents_s": timings["prepare_latents_s"],
                "denoising_loop_s": timings["denoising_loop_s"],
                "unet_forward_total_s": timings["unet_forward_total_s"],
                "cfg_combine_total_s": timings["cfg_combine_total_s"],
                "scheduler_step_total_s": timings["scheduler_step_total_s"],
                "vae_decode_s": timings["vae_decode_s"],
                "postprocess_s": timings["postprocess_s"],
                "peak_memory_gb": peak_memory_gb,
                "image_path": json.dumps(image_paths, ensure_ascii=True),
            }
            append_csv_row(args.csv_path, row)
            print(
                "  "
                f"total={timings['total_latency_s']:.4f}s "
                f"text={timings['text_encode_s']:.4f}s "
                f"denoise={timings['denoising_loop_s']:.4f}s "
                f"unet={timings['unet_forward_total_s']:.4f}s "
                f"scheduler={timings['scheduler_step_total_s']:.4f}s "
                f"vae={timings['vae_decode_s']:.4f}s "
                f"post={timings['postprocess_s']:.4f}s "
                f"peak_memory={peak_memory_gb:.3f}GiB images={image_paths}"
            )

    if active_profiler is not None:
        profile_name = torch_profiler_output_name(args)
        profiler_outputs = export_profiler_outputs(
            profiler=active_profiler,
            output_dir=args.torch_profiler_dir,
            profile_name=profile_name,
            sort_by=args.torch_profiler_sort_by,
            row_limit=args.torch_profiler_row_limit,
            group_by_input_shape=args.torch_profiler_record_shapes,
            extra_fields=torch_profiler_extra_fields(
                torch=torch,
                device=device,
                args=args,
            ),
        )
        print(f"Saved torch.profiler trace to {profiler_outputs['trace_path']}")
        print(f"Saved torch.profiler table to {profiler_outputs['table_path']}")
        print(f"Saved torch.profiler top ops to {profiler_outputs['top_ops_path']}")

    print(f"Saved raw metrics to {args.csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

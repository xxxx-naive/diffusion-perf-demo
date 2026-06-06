#!/usr/bin/env python
"""Profiled SD1.5 text-to-image LoRA training for local imagefolder data."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import random
import sys
from time import perf_counter
from typing import Any

from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm.auto import tqdm

from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import ProjectConfiguration, set_seed
from diffusers import AutoencoderKL, DDPMScheduler, StableDiffusionPipeline, UNet2DConditionModel
from diffusers.optimization import get_scheduler
from diffusers.training_utils import cast_training_params
from diffusers.utils import check_min_version, convert_state_dict_to_diffusers
from diffusers.utils.torch_utils import is_compiled_module
from peft import LoraConfig
from peft.utils import get_peft_model_state_dict
from transformers import CLIPTextModel, CLIPTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from diffperf.env import collect_environment
from diffperf.metrics import append_csv_row, write_json
from diffperf.nvtx import profile_range


check_min_version("0.38.0")
logger = get_logger(__name__, log_level="INFO")


class ImageFolderCaptionDataset(Dataset):
    def __init__(
        self,
        root: Path,
        *,
        tokenizer: CLIPTokenizer,
        resolution: int,
        center_crop: bool,
        random_flip: bool,
        interpolation: str,
    ) -> None:
        self.root = root
        self.tokenizer = tokenizer
        metadata_path = root / "metadata.jsonl"
        if not metadata_path.exists():
            raise FileNotFoundError(f"metadata.jsonl not found: {metadata_path}")
        self.records = []
        with metadata_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                if "file_name" not in row or "text" not in row:
                    raise ValueError(f"metadata row must contain file_name and text: {row}")
                self.records.append(row)
        if not self.records:
            raise ValueError(f"No records found in {metadata_path}")

        interpolation_mode = getattr(transforms.InterpolationMode, interpolation.upper(), None)
        if interpolation_mode is None:
            raise ValueError(f"Unsupported interpolation mode: {interpolation}")
        self.image_transforms = transforms.Compose(
            [
                transforms.Resize(resolution, interpolation=interpolation_mode),
                transforms.CenterCrop(resolution) if center_crop else transforms.RandomCrop(resolution),
                transforms.RandomHorizontalFlip() if random_flip else transforms.Lambda(lambda image: image),
                transforms.ToTensor(),
                transforms.Normalize([0.5], [0.5]),
            ]
        )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.records[index]
        image_path = self.root / row["file_name"]
        image = Image.open(image_path).convert("RGB")
        pixel_values = self.image_transforms(image)
        caption = row["text"]
        input_ids = self.tokenizer(
            caption,
            max_length=self.tokenizer.model_max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        ).input_ids[0]
        return {"pixel_values": pixel_values, "input_ids": input_ids}


class LatentCacheDataset(Dataset):
    def __init__(self, root: Path) -> None:
        self.root = root
        latents_path = root / "latents.pt"
        input_ids_path = root / "input_ids.pt"
        metadata_path = root / "metadata.json"
        if not latents_path.exists():
            raise FileNotFoundError(f"latents.pt not found: {latents_path}")
        if not input_ids_path.exists():
            raise FileNotFoundError(f"input_ids.pt not found: {input_ids_path}")
        if not metadata_path.exists():
            raise FileNotFoundError(f"metadata.json not found: {metadata_path}")
        self.latents = torch.load(latents_path, map_location="cpu", weights_only=True)
        self.input_ids = torch.load(input_ids_path, map_location="cpu", weights_only=True)
        self.metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if len(self.latents) != len(self.input_ids):
            raise ValueError(
                f"Latent cache tensor length mismatch: latents={len(self.latents)} input_ids={len(self.input_ids)}"
            )
        if len(self.latents) == 0:
            raise ValueError(f"No cached latents found in {root}")

    def __len__(self) -> int:
        return int(self.latents.shape[0])

    def __getitem__(self, index: int) -> dict[str, Any]:
        return {"latents": self.latents[index], "input_ids": self.input_ids[index]}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Profiled SD1.5 LoRA training on local imagefolder data.")
    parser.add_argument("--pretrained_model_name_or_path", required=True)
    parser.add_argument("--train_data_dir", required=True)
    parser.add_argument(
        "--latent_cache_dir",
        default="",
        help="Optional precomputed latent cache directory containing latents.pt, input_ids.pt, and metadata.json.",
    )
    parser.add_argument("--output_dir", default="outputs/lora/a100_bf16_smoke")
    parser.add_argument("--logging_dir", default="logs")
    parser.add_argument("--config-id", default="lora_train")
    parser.add_argument("--metrics-csv", default="results/train/raw/lora_train_metrics.csv")
    parser.add_argument("--env-json", default="")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--center_crop", action="store_true")
    parser.add_argument("--random_flip", action="store_true")
    parser.add_argument("--image_interpolation_mode", default="lanczos")
    parser.add_argument(
        "--vae_latent_stat",
        choices=("sample", "mode", "mean"),
        default="sample",
        help="Which VAE latent statistic to use for online imagefolder training.",
    )
    parser.add_argument("--train_batch_size", type=int, default=1)
    parser.add_argument("--dataloader_num_workers", type=int, default=4)
    parser.add_argument("--max_train_steps", type=int, default=20)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--lr_scheduler", default="constant")
    parser.add_argument("--lr_warmup_steps", type=int, default=0)
    parser.add_argument("--adam_beta1", type=float, default=0.9)
    parser.add_argument("--adam_beta2", type=float, default=0.999)
    parser.add_argument("--adam_weight_decay", type=float, default=1e-2)
    parser.add_argument("--adam_epsilon", type=float, default=1e-8)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--mixed_precision", choices=("no", "fp16", "bf16"), default="bf16")
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--allow_tf32", action="store_true")
    parser.add_argument("--warmup-steps-for-metrics", type=int, default=1)
    parser.add_argument("--report_to", default="none", choices=("none", "tensorboard", "wandb", "all"))
    parser.add_argument("--profile-torch", action="store_true")
    parser.add_argument("--profile-output", default="traces/train/torch/lora_train_trace.json")
    parser.add_argument("--profile-wait", type=int, default=1)
    parser.add_argument("--profile-warmup", type=int, default=1)
    parser.add_argument("--profile-active", type=int, default=3)
    parser.add_argument("--profile-repeat", type=int, default=1)
    parser.add_argument("--profile-memory", action="store_true")
    parser.add_argument("--with-stack", action="store_true")
    return parser.parse_args()


def collate_fn(examples: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    batch: dict[str, torch.Tensor] = {}
    if "pixel_values" in examples[0]:
        pixel_values = torch.stack([example["pixel_values"] for example in examples])
        batch["pixel_values"] = pixel_values.to(memory_format=torch.contiguous_format).float()
    if "latents" in examples[0]:
        batch["latents"] = torch.stack([example["latents"] for example in examples])
    batch["input_ids"] = torch.stack([example["input_ids"] for example in examples])
    return batch


def select_vae_latents(distribution: Any, latent_stat: str) -> torch.Tensor:
    if latent_stat == "sample":
        return distribution.sample()
    if latent_stat == "mean":
        return distribution.mean
    return distribution.mode()


def unwrap_model(accelerator: Accelerator, model: torch.nn.Module) -> torch.nn.Module:
    model = accelerator.unwrap_model(model)
    return model._orig_mod if is_compiled_module(model) else model


def rank_metrics_path(path: str | Path, accelerator: Accelerator) -> Path:
    metrics_path = Path(path)
    if accelerator.num_processes <= 1:
        return metrics_path
    return metrics_path.with_name(f"{metrics_path.stem}.rank{accelerator.process_index}{metrics_path.suffix}")


def trace_path(path: str | Path, accelerator: Accelerator, index: int) -> Path:
    trace = Path(path)
    if accelerator.num_processes > 1:
        trace = trace.with_name(f"{trace.stem}.rank{accelerator.process_index}.{index}{trace.suffix}")
    elif index:
        trace = trace.with_name(f"{trace.stem}.{index}{trace.suffix}")
    trace.parent.mkdir(parents=True, exist_ok=True)
    return trace


def build_profiler(args: argparse.Namespace, accelerator: Accelerator) -> Any:
    if not args.profile_torch:
        return None
    activities = [torch.profiler.ProfilerActivity.CPU]
    if torch.cuda.is_available():
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    trace_index = {"value": 0}

    def on_trace_ready(prof: torch.profiler.profile) -> None:
        current = trace_index["value"]
        prof.export_chrome_trace(str(trace_path(args.profile_output, accelerator, current)))
        trace_index["value"] += 1

    return torch.profiler.profile(
        activities=activities,
        schedule=torch.profiler.schedule(
            wait=args.profile_wait,
            warmup=args.profile_warmup,
            active=args.profile_active,
            repeat=args.profile_repeat,
        ),
        on_trace_ready=on_trace_ready,
        record_shapes=False,
        profile_memory=args.profile_memory,
        with_stack=args.with_stack,
    )


def gpu_name(device: torch.device) -> str:
    if device.type != "cuda":
        return "cpu"
    try:
        return torch.cuda.get_device_name(device)
    except Exception:
        return "unknown"


def maybe_sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def reset_peak_memory(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def peak_memory_gb(device: torch.device) -> float | str:
    if device.type != "cuda":
        return "NA"
    return torch.cuda.max_memory_allocated(device) / 1024**3


def write_env(args: argparse.Namespace) -> None:
    if not args.env_json:
        return
    env = collect_environment(
        model_id=args.pretrained_model_name_or_path,
        dtype=args.mixed_precision,
        resolution=f"{args.resolution}x{args.resolution}",
        batch_size=args.train_batch_size,
        steps=args.max_train_steps,
    )
    write_json(args.env_json, env)


def main() -> int:
    args = parse_args()
    if args.report_to == "none":
        report_to = None
    else:
        report_to = args.report_to

    project_config = ProjectConfiguration(
        project_dir=args.output_dir,
        logging_dir=str(Path(args.output_dir) / args.logging_dir),
    )
    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        log_with=report_to,
        project_config=project_config,
    )
    if args.seed is not None:
        set_seed(args.seed)
    if args.allow_tf32 and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True

    if accelerator.is_main_process:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
        write_env(args)

    logger.info(accelerator.state, main_process_only=False)

    use_latent_cache = bool(args.latent_cache_dir)
    noise_scheduler = DDPMScheduler.from_pretrained(args.pretrained_model_name_or_path, subfolder="scheduler")
    tokenizer = None if use_latent_cache else CLIPTokenizer.from_pretrained(args.pretrained_model_name_or_path, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(args.pretrained_model_name_or_path, subfolder="text_encoder")
    vae = None if use_latent_cache else AutoencoderKL.from_pretrained(args.pretrained_model_name_or_path, subfolder="vae")
    unet = UNet2DConditionModel.from_pretrained(args.pretrained_model_name_or_path, subfolder="unet")

    unet.requires_grad_(False)
    if vae is not None:
        vae.requires_grad_(False)
    text_encoder.requires_grad_(False)

    weight_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        weight_dtype = torch.float16
    elif accelerator.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16

    unet_lora_config = LoraConfig(
        r=args.rank,
        lora_alpha=args.rank,
        init_lora_weights="gaussian",
        target_modules=["to_k", "to_q", "to_v", "to_out.0"],
    )
    unet.add_adapter(unet_lora_config)
    if args.gradient_checkpointing:
        unet.enable_gradient_checkpointing()

    unet.to(accelerator.device, dtype=weight_dtype)
    if vae is not None:
        vae.to(accelerator.device, dtype=weight_dtype)
    text_encoder.to(accelerator.device, dtype=weight_dtype)
    if args.mixed_precision == "fp16":
        # Keep LoRA trainable weights in fp32 while frozen base weights run in fp16.
        cast_training_params(unet, dtype=torch.float32)

    if use_latent_cache:
        train_dataset = LatentCacheDataset(Path(args.latent_cache_dir))
        dataset_latent_stat = str(train_dataset.metadata.get("latent_stat", "NA"))
    else:
        if tokenizer is None:
            raise RuntimeError("Tokenizer must be loaded for imagefolder training.")
        train_dataset = ImageFolderCaptionDataset(
            Path(args.train_data_dir),
            tokenizer=tokenizer,
            resolution=args.resolution,
            center_crop=args.center_crop,
            random_flip=args.random_flip,
            interpolation=args.image_interpolation_mode,
        )
        dataset_latent_stat = args.vae_latent_stat
    train_dataloader = DataLoader(
        train_dataset,
        shuffle=True,
        collate_fn=collate_fn,
        batch_size=args.train_batch_size,
        num_workers=args.dataloader_num_workers,
        pin_memory=True,
    )

    lora_params = [param for param in unet.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(
        lora_params,
        lr=args.learning_rate,
        betas=(args.adam_beta1, args.adam_beta2),
        weight_decay=args.adam_weight_decay,
        eps=args.adam_epsilon,
    )
    lr_scheduler = get_scheduler(
        args.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=args.lr_warmup_steps * accelerator.num_processes,
        num_training_steps=args.max_train_steps * accelerator.num_processes,
    )
    unet, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
        unet, optimizer, train_dataloader, lr_scheduler
    )

    if accelerator.is_main_process and report_to is not None:
        accelerator.init_trackers("diffperf-lora-train", config=vars(args))

    total_batch_size = args.train_batch_size * accelerator.num_processes * args.gradient_accumulation_steps
    logger.info("***** Running training *****")
    logger.info(f"  Num examples = {len(train_dataset)}")
    logger.info(f"  Per-device batch size = {args.train_batch_size}")
    logger.info(f"  Total train batch size = {total_batch_size}")
    logger.info(f"  Gradient accumulation steps = {args.gradient_accumulation_steps}")
    logger.info(f"  Total optimization steps = {args.max_train_steps}")

    metrics_path = rank_metrics_path(args.metrics_csv, accelerator)
    progress_bar = tqdm(
        range(args.max_train_steps),
        disable=not accelerator.is_local_main_process,
        desc="Steps",
    )
    profiler = build_profiler(args, accelerator)
    profiler_context = profiler if profiler is not None else None
    data_iter = iter(train_dataloader)
    global_step = 0
    micro_step = 0
    optim_step_start = perf_counter()
    optim_step_end_to_end_start = perf_counter()
    optim_step_input_wait_s = 0.0
    reset_peak_memory(accelerator.device)

    def train_body() -> None:
        nonlocal data_iter, global_step, micro_step, optim_step_start
        nonlocal optim_step_end_to_end_start, optim_step_input_wait_s
        while global_step < args.max_train_steps:
            input_wait_start = perf_counter()
            try:
                with profile_range("dataloader_wait"):
                    batch = next(data_iter)
            except StopIteration:
                data_iter = iter(train_dataloader)
                with profile_range("dataloader_wait"):
                    batch = next(data_iter)
            input_wait_s = perf_counter() - input_wait_start

            if micro_step % args.gradient_accumulation_steps == 0:
                optim_step_start = perf_counter()
                optim_step_end_to_end_start = input_wait_start
                optim_step_input_wait_s = 0.0
                reset_peak_memory(accelerator.device)
            optim_step_input_wait_s += input_wait_s

            with accelerator.accumulate(unet):
                if use_latent_cache:
                    with profile_range("latent_cache_to_device"):
                        latents = batch["latents"].to(device=accelerator.device, dtype=weight_dtype)
                else:
                    if vae is None:
                        raise RuntimeError("VAE is required for imagefolder training.")
                    with profile_range("vae_encode"):
                        latent_dist = vae.encode(batch["pixel_values"].to(dtype=weight_dtype)).latent_dist
                        latents = select_vae_latents(latent_dist, args.vae_latent_stat)
                        latents = latents * vae.config.scaling_factor
                with profile_range("noise_sample"):
                    noise = torch.randn_like(latents)
                    bsz = latents.shape[0]
                    timesteps = torch.randint(
                        0,
                        noise_scheduler.config.num_train_timesteps,
                        (bsz,),
                        device=latents.device,
                    ).long()
                    noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)
                with profile_range("text_encode"):
                    encoder_hidden_states = text_encoder(batch["input_ids"], return_dict=False)[0]
                with profile_range("unet_forward"):
                    model_pred = unet(noisy_latents, timesteps, encoder_hidden_states, return_dict=False)[0]
                with profile_range("loss_compute"):
                    loss = F.mse_loss(model_pred.float(), noise.float(), reduction="mean")
                with profile_range("backward"):
                    accelerator.backward(loss)

                if accelerator.sync_gradients:
                    with profile_range("optimizer_step"):
                        accelerator.clip_grad_norm_(lora_params, args.max_grad_norm)
                        optimizer.step()
                        lr_scheduler.step()
                        optimizer.zero_grad()

            micro_step += 1
            if accelerator.sync_gradients:
                maybe_sync(accelerator.device)
                step_done_s = perf_counter()
                global_step += 1
                progress_bar.update(1)
                step_time_s = step_done_s - optim_step_start
                end_to_end_step_time_s = step_done_s - optim_step_end_to_end_start
                compute_excluding_input_s = max(end_to_end_step_time_s - optim_step_input_wait_s, 0.0)
                samples_per_step = args.train_batch_size * args.gradient_accumulation_steps * accelerator.num_processes
                logs = {
                    "step_loss": float(loss.detach().item()),
                    "lr": lr_scheduler.get_last_lr()[0],
                }
                progress_bar.set_postfix(**logs)
                accelerator.log({"train_loss": logs["step_loss"]}, step=global_step)
                if global_step > args.warmup_steps_for_metrics:
                    row = {
                        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
                        "config_id": args.config_id,
                        "rank": accelerator.process_index,
                        "local_rank": accelerator.local_process_index,
                        "world_size": accelerator.num_processes,
                        "global_step": global_step,
                        "loss": logs["step_loss"],
                        "lr": logs["lr"],
                        "step_time_s": step_time_s,
                        "input_wait_time_s": optim_step_input_wait_s,
                        "end_to_end_step_time_s": end_to_end_step_time_s,
                        "compute_excluding_input_s": compute_excluding_input_s,
                        "input_wait_fraction": (
                            optim_step_input_wait_s / end_to_end_step_time_s if end_to_end_step_time_s > 0 else ""
                        ),
                        "it_s": 1.0 / step_time_s if step_time_s > 0 else "",
                        "samples_s_global": samples_per_step / step_time_s if step_time_s > 0 else "",
                        "samples_s_global_end_to_end": (
                            samples_per_step / end_to_end_step_time_s if end_to_end_step_time_s > 0 else ""
                        ),
                        "samples_s_per_device": (
                            args.train_batch_size * args.gradient_accumulation_steps / step_time_s
                            if step_time_s > 0
                            else ""
                        ),
                        "peak_memory_gb": peak_memory_gb(accelerator.device),
                        "gpu": gpu_name(accelerator.device),
                        "precision": args.mixed_precision,
                        "batch_size": args.train_batch_size,
                        "grad_accum": args.gradient_accumulation_steps,
                        "gradient_checkpointing": args.gradient_checkpointing,
                        "num_workers": args.dataloader_num_workers,
                        "max_train_steps": args.max_train_steps,
                        "resolution": args.resolution,
                        "dataset": args.train_data_dir,
                        "data_mode": "latent_cache" if use_latent_cache else "imagefolder",
                        "latent_cache_dir": args.latent_cache_dir or "NA",
                        "vae_latent_stat": dataset_latent_stat,
                        "model_id": args.pretrained_model_name_or_path,
                    }
                    append_csv_row(metrics_path, row)
            if profiler is not None:
                profiler.step()

    if profiler_context is None:
        train_body()
    else:
        with profiler_context:
            train_body()

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        unwrapped_unet = unwrap_model(accelerator, unet)
        unwrapped_unet = unwrapped_unet.to(torch.float32)
        lora_state_dict = convert_state_dict_to_diffusers(get_peft_model_state_dict(unwrapped_unet))
        StableDiffusionPipeline.save_lora_weights(
            save_directory=args.output_dir,
            unet_lora_layers=lora_state_dict,
            safe_serialization=True,
        )
        write_json(
            Path(args.output_dir) / "train_config.json",
            {
                **vars(args),
                "total_batch_size": total_batch_size,
                "metrics_csv": str(metrics_path),
            },
        )
    accelerator.end_training()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python
"""Precompute SD1.5 VAE latents for an imagefolder LoRA dataset."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import sys
from time import perf_counter
from typing import Any

import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from diffusers import AutoencoderKL
from transformers import CLIPTokenizer


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
TRAIN_SCRIPT = REPO_ROOT / "third_party/diffusers_examples/train_text_to_image_lora_profiled.py"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from diffperf.env import DEFAULT_MODEL_ID, collect_environment
from diffperf.metrics import write_json


DTYPES = {
    "fp32": torch.float32,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}


def load_train_module() -> Any:
    spec = importlib.util.spec_from_file_location("diffperf_lora_train_profiled", TRAIN_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import {TRAIN_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cache SD1.5 VAE latents and token ids for LoRA training.")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--train-data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, default=Path("results/train/latent_cache"))
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--dtype", choices=DTYPES, default="bf16", help="VAE encode dtype.")
    parser.add_argument("--cache-dtype", choices=DTYPES, default="bf16", help="Stored latent dtype.")
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--latent-stat", choices=("mode", "mean", "sample"), default="mode")
    parser.add_argument("--center-crop", action="store_true")
    parser.add_argument("--random-flip", action="store_true")
    parser.add_argument("--image-interpolation-mode", default="lanczos")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def select_latents(distribution: Any, latent_stat: str) -> torch.Tensor:
    if latent_stat == "sample":
        return distribution.sample()
    if latent_stat == "mean":
        return distribution.mean
    return distribution.mode()


def main() -> int:
    args = parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()) and not args.overwrite:
        raise SystemExit(f"Output directory is not empty; pass --overwrite to replace: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but torch.cuda.is_available() is False.")
    device = torch.device(args.device)
    encode_dtype = DTYPES[args.dtype]
    cache_dtype = DTYPES[args.cache_dtype]
    module = load_train_module()

    tokenizer = CLIPTokenizer.from_pretrained(Path(args.model_id).expanduser(), subfolder="tokenizer")
    dataset = module.ImageFolderCaptionDataset(
        args.train_data_dir,
        tokenizer=tokenizer,
        resolution=args.resolution,
        center_crop=args.center_crop,
        random_flip=args.random_flip,
        interpolation=args.image_interpolation_mode,
    )
    dataloader = DataLoader(
        dataset,
        shuffle=False,
        collate_fn=module.collate_fn,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    vae = AutoencoderKL.from_pretrained(Path(args.model_id).expanduser(), subfolder="vae")
    vae.requires_grad_(False)
    vae.to(device=device, dtype=encode_dtype)
    vae.eval()

    latents_parts: list[torch.Tensor] = []
    input_ids_parts: list[torch.Tensor] = []
    started = perf_counter()
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Caching latents"):
            pixel_values = batch["pixel_values"].to(device=device, dtype=encode_dtype, non_blocking=True)
            encoded = vae.encode(pixel_values).latent_dist
            latents = select_latents(encoded, args.latent_stat) * vae.config.scaling_factor
            latents_parts.append(latents.detach().to(device="cpu", dtype=cache_dtype))
            input_ids_parts.append(batch["input_ids"].detach().cpu())
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_s = perf_counter() - started

    latents_tensor = torch.cat(latents_parts, dim=0).contiguous()
    input_ids_tensor = torch.cat(input_ids_parts, dim=0).contiguous()
    torch.save(latents_tensor, args.output_dir / "latents.pt")
    torch.save(input_ids_tensor, args.output_dir / "input_ids.pt")

    metadata = {
        "created_utc": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "model_id": args.model_id,
        "train_data_dir": str(args.train_data_dir),
        "num_examples": int(latents_tensor.shape[0]),
        "latents_shape": list(latents_tensor.shape),
        "input_ids_shape": list(input_ids_tensor.shape),
        "resolution": args.resolution,
        "center_crop": args.center_crop,
        "random_flip": args.random_flip,
        "image_interpolation_mode": args.image_interpolation_mode,
        "latent_stat": args.latent_stat,
        "encode_dtype": args.dtype,
        "cache_dtype": args.cache_dtype,
        "vae_scaling_factor": float(vae.config.scaling_factor),
        "elapsed_s": elapsed_s,
        "examples_s": latents_tensor.shape[0] / elapsed_s if elapsed_s > 0 else "NA",
        "latents_file": str(args.output_dir / "latents.pt"),
        "input_ids_file": str(args.output_dir / "input_ids.pt"),
    }
    write_json(args.output_dir / "metadata.json", metadata)
    write_json(args.results_dir / f"{args.output_dir.name}_metadata.json", metadata)
    env = collect_environment(
        model_id=args.model_id,
        dtype=args.dtype,
        resolution=f"{args.resolution}x{args.resolution}",
        batch_size=args.batch_size,
        steps=len(dataloader),
    )
    write_json(args.results_dir / f"{args.output_dir.name}_env.json", env)
    print(json.dumps(metadata, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

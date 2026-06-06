#!/usr/bin/env python
"""Evaluate SD1.5 denoising MSE on a held-out local imagefolder subset."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any

from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm.auto import tqdm

from diffusers import DDPMScheduler, StableDiffusionPipeline

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from diffperf.metrics import append_csv_row, write_json


class EvalImageFolder(Dataset):
    def __init__(self, root: Path, resolution: int, tokenizer: Any) -> None:
        self.root = root
        self.tokenizer = tokenizer
        self.records = []
        with (root / "metadata.jsonl").open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    self.records.append(json.loads(line))
        self.transform = transforms.Compose(
            [
                transforms.Resize(resolution, interpolation=transforms.InterpolationMode.LANCZOS),
                transforms.CenterCrop(resolution),
                transforms.ToTensor(),
                transforms.Normalize([0.5], [0.5]),
            ]
        )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.records[index]
        image = Image.open(self.root / row["file_name"]).convert("RGB")
        input_ids = self.tokenizer(
            row["text"],
            max_length=self.tokenizer.model_max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        ).input_ids[0]
        return {
            "pixel_values": self.transform(image),
            "input_ids": input_ids,
            "caption": row["text"],
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate validation denoising loss before or after LoRA training.")
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--val-data-dir", type=Path, required=True)
    parser.add_argument("--lora-dir", type=Path, default=None)
    parser.add_argument("--config-id", default="base")
    parser.add_argument("--output-csv", type=Path, default=Path("results/train/eval/lora_validation_loss.csv"))
    parser.add_argument("--summary-json", type=Path, default=Path("results/train/eval/lora_validation_loss_summary.json"))
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-eval-samples", type=int, default=64)
    parser.add_argument("--dtype", choices=("fp32", "fp16", "bf16"), default="bf16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=20260605)
    return parser.parse_args()


def collate(examples: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "pixel_values": torch.stack([example["pixel_values"] for example in examples]),
        "input_ids": torch.stack([example["input_ids"] for example in examples]),
        "captions": [example["caption"] for example in examples],
    }


def dtype_from_name(name: str) -> torch.dtype:
    if name == "fp16":
        return torch.float16
    if name == "bf16":
        return torch.bfloat16
    return torch.float32


def main() -> int:
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    dtype = dtype_from_name(args.dtype)
    pipe = StableDiffusionPipeline.from_pretrained(
        args.model_id,
        torch_dtype=dtype if device.type == "cuda" else torch.float32,
        safety_checker=None,
        requires_safety_checker=False,
    )
    if args.lora_dir is not None:
        pipe.load_lora_weights(str(args.lora_dir))
    pipe.to(device)
    pipe.unet.eval()
    pipe.vae.eval()
    pipe.text_encoder.eval()

    noise_scheduler = DDPMScheduler.from_pretrained(args.model_id, subfolder="scheduler")
    dataset = EvalImageFolder(args.val_data_dir, args.resolution, pipe.tokenizer)
    if args.max_eval_samples:
        dataset.records = dataset.records[: args.max_eval_samples]
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate)

    losses = []
    rows = 0
    generator = torch.Generator(device=device).manual_seed(args.seed)
    with torch.no_grad():
        for batch_index, batch in enumerate(tqdm(loader, desc="Eval")):
            pixel_values = batch["pixel_values"].to(device=device, dtype=dtype if device.type == "cuda" else torch.float32)
            input_ids = batch["input_ids"].to(device)
            latents = pipe.vae.encode(pixel_values).latent_dist.sample(generator=generator)
            latents = latents * pipe.vae.config.scaling_factor
            noise = torch.randn(latents.shape, generator=generator, device=device, dtype=latents.dtype)
            timesteps = torch.randint(
                0,
                noise_scheduler.config.num_train_timesteps,
                (latents.shape[0],),
                generator=generator,
                device=device,
            ).long()
            noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)
            encoder_hidden_states = pipe.text_encoder(input_ids, return_dict=False)[0]
            model_pred = pipe.unet(noisy_latents, timesteps, encoder_hidden_states, return_dict=False)[0]
            loss = F.mse_loss(model_pred.float(), noise.float(), reduction="mean")
            loss_value = float(loss.item())
            losses.append(loss_value)
            rows += latents.shape[0]
            append_csv_row(
                args.output_csv,
                {
                    "config_id": args.config_id,
                    "lora_dir": str(args.lora_dir) if args.lora_dir else "",
                    "batch_index": batch_index,
                    "batch_size": latents.shape[0],
                    "loss": loss_value,
                    "resolution": args.resolution,
                    "dtype": args.dtype,
                    "seed": args.seed,
                    "model_id": args.model_id,
                    "val_data_dir": str(args.val_data_dir),
                },
            )
    mean_loss = sum(losses) / len(losses) if losses else None
    summary = {
        "config_id": args.config_id,
        "lora_dir": str(args.lora_dir) if args.lora_dir else "",
        "rows": rows,
        "batches": len(losses),
        "mean_loss": mean_loss,
        "output_csv": str(args.output_csv),
    }
    write_json(args.summary_json, summary)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

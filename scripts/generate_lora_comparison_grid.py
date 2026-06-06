#!/usr/bin/env python
"""Generate base-vs-LoRA image grids from fixed validation captions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import textwrap

from PIL import Image, ImageDraw
import torch
from diffusers import StableDiffusionPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a visual comparison grid for base SD1.5 and a LoRA.")
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--lora-dir", type=Path, required=True)
    parser.add_argument("--val-data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results/train/images/lora_comparison_grid.png"))
    parser.add_argument("--num-prompts", type=int, default=8)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--guidance-scale", type=float, default=7.5)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--dtype", choices=("fp16", "bf16", "fp32"), default="bf16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=20260605)
    return parser.parse_args()


def load_prompts(path: Path, count: int) -> list[str]:
    prompts = []
    with (path / "metadata.jsonl").open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            prompts.append(json.loads(line)["text"])
            if len(prompts) >= count:
                break
    if not prompts:
        raise ValueError(f"No prompts found in {path / 'metadata.jsonl'}")
    return prompts


def dtype_from_name(name: str) -> torch.dtype:
    if name == "fp16":
        return torch.float16
    if name == "bf16":
        return torch.bfloat16
    return torch.float32


def generate(pipe: StableDiffusionPipeline, prompts: list[str], args: argparse.Namespace) -> list[Image.Image]:
    images = []
    for index, prompt in enumerate(prompts):
        generator = torch.Generator(device=args.device).manual_seed(args.seed + index)
        image = pipe(
            prompt,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance_scale,
            height=args.height,
            width=args.width,
            generator=generator,
        ).images[0]
        images.append(image)
    return images


def make_grid(prompts: list[str], base_images: list[Image.Image], lora_images: list[Image.Image]) -> Image.Image:
    label_h = 84
    cell_w, cell_h = base_images[0].size
    grid = Image.new("RGB", (cell_w * 2, (cell_h + label_h) * len(prompts)), "white")
    draw = ImageDraw.Draw(grid)
    for row, prompt in enumerate(prompts):
        y = row * (cell_h + label_h)
        grid.paste(base_images[row], (0, y + label_h))
        grid.paste(lora_images[row], (cell_w, y + label_h))
        label = "Prompt: " + " ".join(textwrap.wrap(prompt, width=95)[:2])
        draw.text((8, y + 8), label, fill=(0, 0, 0))
        draw.text((8, y + 56), "Base SD1.5", fill=(0, 0, 0))
        draw.text((cell_w + 8, y + 56), "LoRA", fill=(0, 0, 0))
    return grid


def main() -> int:
    args = parse_args()
    device = args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu"
    args.device = device
    dtype = dtype_from_name(args.dtype)
    torch_dtype = dtype if device == "cuda" else torch.float32
    prompts = load_prompts(args.val_data_dir, args.num_prompts)

    pipe = StableDiffusionPipeline.from_pretrained(
        args.model_id,
        torch_dtype=torch_dtype,
        safety_checker=None,
        requires_safety_checker=False,
    ).to(device)
    pipe.set_progress_bar_config(disable=True)
    base_images = generate(pipe, prompts, args)
    pipe.load_lora_weights(str(args.lora_dir))
    lora_images = generate(pipe, prompts, args)
    grid = make_grid(prompts, base_images, lora_images)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    grid.save(args.output)
    print(f"Wrote comparison grid: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

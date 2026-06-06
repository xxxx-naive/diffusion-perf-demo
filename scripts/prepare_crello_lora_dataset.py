#!/usr/bin/env python
"""Export small Crello imagefolder subsets for Diffusers LoRA training."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from datetime import datetime, timezone
import glob
import hashlib
import io
import json
from pathlib import Path
import random
import sys
from typing import Any, Iterable

from PIL import Image, ImageOps

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from diffperf.metrics import write_json


DEFAULT_CRELL0_ROOT = Path("/data2/xyf25/datasets/crello_full")
DEFAULT_OUTPUT_ROOT = Path("data/crello_lora")
DEFAULT_MANIFEST_DIR = Path("results/train/data")

PRESET_COUNTS = {
    "smoke": {"train": 32, "val": 16},
    "pilot": {"train": 256, "val": 64},
    "main": {"train": 1024, "val": 128},
}

READ_COLUMNS = ("id", "preview", "title", "keywords", "text")


def require_pyarrow() -> Any:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise SystemExit(
            "pyarrow is required to read Crello parquet files. "
            "Install Part B dependencies with: "
            "python -m pip install -r requirements-train.txt"
        ) from exc
    return pq


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create Crello LoRA imagefolder subsets with metadata.jsonl captions."
    )
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_CRELL0_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--manifest-dir", type=Path, default=DEFAULT_MANIFEST_DIR)
    parser.add_argument(
        "--preset",
        choices=("smoke", "pilot", "main", "all"),
        default="all",
        help="Subset size preset to export.",
    )
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--seed", type=int, default=20260605)
    parser.add_argument(
        "--caption-prefix",
        default="a graphic design template",
        help="Prefix added to each generated caption.",
    )
    parser.add_argument(
        "--max-keywords",
        type=int,
        default=8,
        help="Maximum number of Crello keywords included in a caption.",
    )
    parser.add_argument(
        "--max-text-items",
        type=int,
        default=4,
        help="Maximum visible text snippets included in a caption.",
    )
    parser.add_argument(
        "--max-caption-chars",
        type=int,
        default=420,
        help="Captions longer than this are truncated.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing image files and metadata.jsonl files.",
    )
    return parser.parse_args()


def split_files(dataset_root: Path, split: str) -> list[Path]:
    pattern = dataset_root / "data" / f"{split}-*.parquet"
    return [Path(path) for path in sorted(glob.glob(str(pattern)))]


def image_from_hf_value(value: Any) -> Image.Image | None:
    if value is None:
        return None
    image_bytes: bytes | None = None
    if isinstance(value, dict):
        raw = value.get("bytes")
        if isinstance(raw, (bytes, bytearray)):
            image_bytes = bytes(raw)
        elif value.get("path"):
            path = Path(str(value["path"]))
            if path.exists():
                return Image.open(path).convert("RGB")
    elif isinstance(value, (bytes, bytearray)):
        image_bytes = bytes(value)
    if image_bytes is None:
        return None
    return Image.open(io.BytesIO(image_bytes)).convert("RGB")


def fit_to_square(image: Image.Image, resolution: int) -> Image.Image:
    image.thumbnail((resolution, resolution), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (resolution, resolution), (255, 255, 255))
    left = (resolution - image.width) // 2
    top = (resolution - image.height) // 2
    canvas.paste(image, (left, top))
    return ImageOps.exif_transpose(canvas)


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).replace("\n", " ").replace("\r", " ")
    return " ".join(text.split())


def list_strings(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [clean_text(value)] if clean_text(value) else []
    if isinstance(value, Iterable):
        result = []
        for item in value:
            item_text = clean_text(item)
            if item_text:
                result.append(item_text)
        return result
    text = clean_text(value)
    return [text] if text else []


def build_caption(row: dict[str, Any], args: argparse.Namespace) -> str:
    parts = [args.caption_prefix]
    title = clean_text(row.get("title"))
    if title:
        parts.append(f"title: {title}")
    keywords = list_strings(row.get("keywords"))[: args.max_keywords]
    if keywords:
        parts.append("keywords: " + ", ".join(keywords))
    visible_text = list_strings(row.get("text"))[: args.max_text_items]
    if visible_text:
        parts.append("visible text: " + " | ".join(visible_text))
    caption = ". ".join(parts)
    if len(caption) > args.max_caption_chars:
        caption = caption[: args.max_caption_chars].rstrip(" ,.;") + "..."
    return caption


def selected_presets(name: str) -> dict[str, dict[str, int]]:
    if name == "all":
        return PRESET_COUNTS
    return {name: PRESET_COUNTS[name]}


def ensure_clean_output(path: Path, overwrite: bool) -> None:
    path.mkdir(parents=True, exist_ok=True)
    metadata = path / "metadata.jsonl"
    if metadata.exists() and not overwrite:
        raise SystemExit(f"Output already exists: {metadata}. Pass --overwrite to replace it.")
    if overwrite and metadata.exists():
        metadata.unlink()


def iter_rows(files: list[Path], seed: int) -> Iterable[tuple[Path, int, dict[str, Any]]]:
    pq = require_pyarrow()
    rng = random.Random(seed)
    ordered = list(files)
    rng.shuffle(ordered)
    for file_path in ordered:
        table = pq.read_table(file_path, columns=list(READ_COLUMNS))
        indices = list(range(table.num_rows))
        rng.shuffle(indices)
        rows = table.to_pylist()
        for index in indices:
            yield file_path, index, rows[index]


def stable_seed(base_seed: int, *parts: str) -> int:
    payload = "|".join(parts).encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()
    return base_seed + int(digest[:8], 16) % 100000


def export_subset(
    *,
    preset: str,
    split: str,
    count: int,
    files: list[Path],
    args: argparse.Namespace,
) -> dict[str, Any]:
    out_dir = args.output_root / preset / split
    ensure_clean_output(out_dir, args.overwrite)
    metadata_path = out_dir / "metadata.jsonl"
    rows_written = 0
    skipped = defaultdict(int)
    manifest_rows = []
    seed = stable_seed(args.seed, preset, split)

    with metadata_path.open("w", encoding="utf-8") as metadata_handle:
        for file_path, row_index, row in iter_rows(files, seed):
            image = image_from_hf_value(row.get("preview"))
            if image is None:
                skipped["missing_preview"] += 1
                continue
            image = fit_to_square(image, args.resolution)
            file_name = f"crello_{preset}_{split}_{rows_written:05d}.png"
            image.save(out_dir / file_name)
            caption = build_caption(row, args)
            metadata_handle.write(json.dumps({"file_name": file_name, "text": caption}, ensure_ascii=False) + "\n")
            manifest_rows.append(
                {
                    "preset": preset,
                    "split": split,
                    "index": rows_written,
                    "file_name": file_name,
                    "caption": caption,
                    "source_file": str(file_path),
                    "source_row": row_index,
                    "crello_id": clean_text(row.get("id")),
                }
            )
            rows_written += 1
            if rows_written >= count:
                break

    if rows_written < count:
        raise SystemExit(
            f"Only wrote {rows_written}/{count} rows for {preset}/{split}. "
            f"Skipped: {dict(skipped)}"
        )
    return {
        "preset": preset,
        "split": split,
        "requested": count,
        "written": rows_written,
        "output_dir": str(out_dir),
        "metadata_jsonl": str(metadata_path),
        "skipped": dict(skipped),
        "rows": manifest_rows,
    }


def main() -> int:
    args = parse_args()
    train_files = split_files(args.dataset_root, "train")
    val_files = split_files(args.dataset_root, "validation")
    if not train_files:
        raise SystemExit(f"No train parquet files found under {args.dataset_root / 'data'}")
    if not val_files:
        raise SystemExit(f"No validation parquet files found under {args.dataset_root / 'data'}")

    args.output_root.mkdir(parents=True, exist_ok=True)
    args.manifest_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "dataset_root": str(args.dataset_root),
        "output_root": str(args.output_root),
        "resolution": args.resolution,
        "seed": args.seed,
        "presets": {},
    }
    all_rows = []
    for preset, counts in selected_presets(args.preset).items():
        manifest["presets"][preset] = {}
        for split, count in counts.items():
            files = train_files if split == "train" else val_files
            record = export_subset(
                preset=preset,
                split=split,
                count=count,
                files=files,
                args=args,
            )
            all_rows.extend(record.pop("rows"))
            manifest["presets"][preset][split] = record
            print(f"Wrote {record['written']} images: {record['output_dir']}")

    run_tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    manifest_json = args.manifest_dir / f"crello_lora_manifest_{run_tag}.json"
    manifest_csv = args.manifest_dir / f"crello_lora_manifest_{run_tag}.csv"
    write_json(manifest_json, manifest)
    with manifest_csv.open("w", newline="", encoding="utf-8") as handle:
        fields = ["preset", "split", "index", "file_name", "caption", "source_file", "source_row", "crello_id"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in all_rows:
            writer.writerow({field: row.get(field, "") for field in fields})
    print(f"Wrote manifest JSON: {manifest_json}")
    print(f"Wrote manifest CSV: {manifest_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

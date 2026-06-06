#!/usr/bin/env python
"""Minimal DDP/NCCL all-reduce smoke test."""

from __future__ import annotations

import argparse
import os

import torch
import torch.distributed as dist


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a tiny distributed all-reduce smoke test.")
    parser.add_argument("--backend", default="nccl", choices=("nccl", "gloo"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    dist.init_process_group(args.backend)
    rank = dist.get_rank()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    if args.backend == "nccl":
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")
    value = torch.ones(1, device=device) * (rank + 1)
    dist.all_reduce(value)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    print(f"rank={rank} local_rank={local_rank} value={float(value.item())}")
    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

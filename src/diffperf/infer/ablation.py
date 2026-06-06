"""Ablation case definitions shared by inference experiment scripts."""

from __future__ import annotations

from dataclasses import dataclass
import importlib.util


@dataclass(frozen=True)
class AblationCase:
    name: str
    description: str
    extra_args: tuple[str, ...] = ()
    requires_xformers: bool = False


ABLATION_CASES: tuple[AblationCase, ...] = (
    AblationCase(
        name="baseline",
        description="Default manual SD1.5 benchmark: fp16, no optional optimization flags.",
    ),
    AblationCase(
        name="cache_prompt_embeds",
        description="Cache prompt embeddings after warmup; measured runs skip text encoder.",
        extra_args=("--cache-prompt-embeds",),
    ),
    AblationCase(
        name="channels_last",
        description="Set UNet and VAE to channels_last memory format.",
        extra_args=("--channels-last",),
    ),
    AblationCase(
        name="sdpa",
        description="Request PyTorch scaled-dot-product attention through Diffusers AttnProcessor2_0.",
        extra_args=("--attention-backend", "sdpa"),
    ),
    AblationCase(
        name="attention_slicing",
        description="Enable Diffusers attention slicing as a memory-saving setting.",
        extra_args=("--enable-attention-slicing",),
    ),
    AblationCase(
        name="vae_slicing",
        description="Enable Diffusers VAE slicing as a memory-saving setting.",
        extra_args=("--enable-vae-slicing",),
    ),
    AblationCase(
        name="safety_checker_enabled",
        description="Enable safety checker to measure non-core postprocess overhead.",
        extra_args=("--enable-safety-checker",),
    ),
    AblationCase(
        name="scheduler_dpmpp",
        description="Switch scheduler from default to DPM++ while keeping other settings fixed.",
        extra_args=("--scheduler", "dpmpp"),
    ),
    AblationCase(
        name="compile_unet",
        description="Compile UNet with torch.compile; warmup should absorb cold-start.",
        extra_args=("--compile-unet",),
    ),
    AblationCase(
        name="compile_vae",
        description="Try to compile VAE decode with torch.compile.",
        extra_args=("--compile-vae",),
    ),
    AblationCase(
        name="xformers",
        description="Use xformers memory-efficient attention when xformers is installed.",
        extra_args=("--attention-backend", "xformers"),
        requires_xformers=True,
    ),
)

CORE_CASE_NAMES = (
    "baseline",
    "cache_prompt_embeds",
    "channels_last",
    "sdpa",
    "attention_slicing",
    "vae_slicing",
    "safety_checker_enabled",
    "scheduler_dpmpp",
)

QUICK_CASE_NAMES = (
    "baseline",
    "channels_last",
    "sdpa",
)

COMPILE_CASE_NAMES = (
    "baseline",
    "compile_unet",
    "compile_vae",
)

PROFILE_CASE_NAMES = (
    "baseline",
    "channels_last",
    "sdpa",
)

CASE_BY_NAME = {case.name: case for case in ABLATION_CASES}


def xformers_available() -> bool:
    return importlib.util.find_spec("xformers") is not None


def case_names_for_suite(suite: str) -> tuple[str, ...]:
    if suite == "quick":
        return QUICK_CASE_NAMES
    if suite == "core":
        return CORE_CASE_NAMES
    if suite == "compile":
        return COMPILE_CASE_NAMES
    if suite == "all":
        return tuple(case.name for case in ABLATION_CASES)
    raise ValueError(f"Unknown ablation suite: {suite}")


def selected_cases(
    *,
    suite: str,
    requested_cases: list[str] | None,
    include_compile: bool,
    include_xformers: bool,
    skip_unavailable: bool,
) -> list[AblationCase]:
    names = list(requested_cases or case_names_for_suite(suite))
    if include_compile:
        for name in COMPILE_CASE_NAMES:
            if name not in names:
                names.append(name)
    if include_xformers and "xformers" not in names:
        names.append("xformers")

    cases: list[AblationCase] = []
    seen: set[str] = set()
    for name in names:
        if name in seen:
            continue
        if name not in CASE_BY_NAME:
            known = ", ".join(sorted(CASE_BY_NAME))
            raise ValueError(f"Unknown ablation case: {name}. Known cases: {known}")
        case = CASE_BY_NAME[name]
        if case.requires_xformers and not xformers_available():
            message = (
                "Ablation case 'xformers' was requested, but xformers is not installed."
            )
            if skip_unavailable:
                print(f"WARNING: {message} Skipping this case.")
                seen.add(name)
                continue
            raise RuntimeError(message)
        cases.append(case)
        seen.add(name)
    return cases

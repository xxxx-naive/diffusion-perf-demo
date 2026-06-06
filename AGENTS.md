# AGENTS.md

## Project goal
Build two small but explainable diffusion performance demo:
1. inference profiling and acceleration;
2. LoRA training throughput and memory profiling.

The project is for interview preparation. Correct methodology and explainability are more important than maximum speed. Full plan see `diffusion_perf_demos_codex_plan.md`.

## Coding rules
- Never fabricate benchmark numbers.
- Every metric must be produced by a script and stored under results/.
- Prefer small, readable Python files over clever abstractions.
- Use argparse for scripts. Every script must support --help.
- Use CUDA events or explicit torch.cuda.synchronize() for GPU timing.
- Record environment information: torch version, CUDA version, GPU name, driver-visible device count, dtype, model id, resolution, batch size, steps.
- Do not claim quality preservation unless a quality check is implemented.
- Keep optional dependencies optional: xformers, nsys, wandb, tensorboard.
- If an API may vary by diffusers version, implement version checks and helpful error messages.
- When update README.md, also update a Chinese version README_CN.md. 
- Use conda environment named "diff2", which has a python 3.10 installed.
- Use SD1.5 model in `~/.cache/modelscope/hub/models/AI-ModelScope/stable-diffusion-v1-5`.

## Learning rules
After each task, write a short note in LEARNING_LOG.md in Chinese:
- What changed?
- What command was run?
- What result was observed?
- What do I now understand?
- What is still unclear?

## Experiment rules
- Run warmup before measured runs.
- Separate cold-start compile time from steady-state latency.
- Do ablations one factor at a time.
- Keep raw CSV/JSON logs.
- Put final tables in RESULTS.md only after scripts generate them.
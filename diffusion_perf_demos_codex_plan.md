# Diffusion 训推性能 Demo：Codex Vibe Coding 详细 Plan

适用目标：在 2–3 天内做出两个能展示、能解释、能写进简历的 demo。

- Demo 1：**扩散模型推理性能剖析与加速实验**
- Demo 2：**扩散模型 LoRA 训练吞吐与显存优化实验**

使用方式：把本文作为 Codex 的总控计划。每次只让 Codex 完成一个小任务，不要一次性生成整个项目。每个任务完成后都要运行命令、查看结果、填写学习日志。目标不是“让代码神奇跑通”，而是让你能在面试里解释：**测了什么、慢在哪里、为什么这个优化有效或无效、结果是否可信**。

---

## 0. 总原则

### 0.1 项目定位

这两个项目不是论文项目，也不是追求最高 SOTA 的工程项目。它们的定位是：

1. 证明你知道 diffusion pipeline 的基本结构；
2. 证明你会用 `torch.profiler`、Nsight Systems、Perfetto / Chrome trace 看性能；
3. 证明你知道 benchmark 不能乱测，必须区分 warmup、steady-state、CPU wall time、CUDA event time、显存峰值；
4. 证明你能做 profile-guided ablation，而不是堆优化开关；
5. 证明你知道训练侧的 forward、backward、optimizer、dataloader、通信、显存 trade-off。

核心产物不是模型权重，而是：

```text
README.md
RESULTS.md
results/*.csv
traces/*.json 或 *.qdrep/*.nsys-rep
scripts/*.sh
若干生成图样例
一页中文简历 bullet
3–5 分钟中文讲解稿
```

### 0.2 禁止事项

不要让 Codex 做这些事：

- 不要伪造 speedup、显存、吞吐结果；
- 不要写“精通 CUDA / Triton / H200 / 大规模分布式训练”；
- 不要把所有优化合在一起测，否则你解释不了每一项的作用；
- 不要只用 `time.time()` 测 GPU 代码；
- 不要只放端到端 latency，不拆 text encoder / denoising / VAE / scheduler；
- 不要把 Quadro RTX 8000 和 A100 混跑 DDP 后声称“多卡加速效果”，异构卡结果不干净；
- 不要追求 LoRA 生成质量，训练 demo 目标是吞吐和显存剖析。

### 0.3 你必须能回答的最小问题

做完后你至少要能回答：

1. Stable Diffusion pipeline 分哪些阶段？哪个阶段通常最耗时？
2. denoising steps 为什么影响 latency？
3. CFG 为什么可能让 UNet 调用变多？Diffusers 里如何合并 batch 处理 CFG？
4. GPU 是异步执行的，为什么 benchmark 要 `torch.cuda.synchronize()` 或 CUDA events？
5. `torch.profiler` trace 里 CPU lane、CUDA kernel、memcpy、空洞分别怎么看？
6. Nsight Systems 和 `torch.profiler` 各自适合看什么？
7. `torch.compile` 为什么有 cold-start？为什么 shape 变了可能 recompile？
8. `channels_last`、SDPA、fp16/bf16、prompt cache、scheduler reduction 各自解决什么问题？
9. LoRA 训练里 forward / backward / optimizer / dataloader / all-reduce 分别可能成为瓶颈吗？
10. gradient checkpointing 是加速还是省显存？为什么？

---

## 1. 推荐仓库结构

建议做成一个 repo，两个 demo 共用工具。不要拆成两个互不相干的小脚本。

```text
diffusion-perf-demo/
  AGENTS.md
  README.md
  RESULTS.md
  LEARNING_LOG.md
  requirements.txt
  pyproject.toml                      # 可选；只做 lint/format 配置
  Makefile                            # 可选；封装常用命令

  configs/
    infer_sd15_baseline.yaml          # 可选；若不想引入 yaml 依赖，可用 shell 参数
    infer_sdxl_optional.yaml
    train_lora_sd15.yaml

  scripts/
    env_check.py
    prepare_lora_dataset.py
    run_infer_baseline.sh
    run_infer_ablation.sh
    run_infer_profile_torch.sh
    run_infer_profile_nsys.sh
    run_train_lora_baseline.sh
    run_train_lora_ablation.sh
    run_train_profile_nsys.sh
    summarize_infer.py
    summarize_train.py

  src/
    diffperf/
      __init__.py
      env.py                          # 环境快照：torch/cuda/gpu/package versions
      timing.py                       # CUDA event timing + wall timing
      nvtx.py                         # NVTX / record_function context manager
      metrics.py                      # CSV append / JSON dump
      memory.py                       # peak memory helpers

      infer/
        benchmark_pipeline.py          # 高层 pipe() 端到端 benchmark
        benchmark_manual_sd15.py       # 手动拆 SD1.5 pipeline，便于分段计时
        schedulers.py                  # scheduler 切换工具
        optimize.py                    # dtype/channels_last/compile/cache 等开关
        profile_torch.py               # torch.profiler 入口

      train/
        lora_runner.py                 # 调 diffusers LoRA 脚本或 profile 版脚本的包装器
        parse_logs.py
        train_tiny_lora_profiled.py    # 可选：若时间允许，改造官方脚本得到 profile 版

  third_party/
    diffusers_examples/
      README.md                        # 说明官方脚本来源、commit/version、改动点
      train_text_to_image_lora_profiled.py

  results/
    infer/
      raw/
      tables/
      images/
    train/
      raw/
      tables/

  traces/
    infer/
      torch/
      nsys/
    train/
      torch/
      nsys/

  docs/
    interview_notes.md
    troubleshooting.md
    resume_bullets.md
    glossary.md
```

如果时间很紧，最低版本只需要：

```text
README.md
RESULTS.md
LEARNING_LOG.md
requirements.txt
scripts/*.sh
src/diffperf/env.py
src/diffperf/timing.py
src/diffperf/infer/benchmark_pipeline.py
src/diffperf/infer/benchmark_manual_sd15.py
src/diffperf/infer/profile_torch.py
scripts/summarize_infer.py
scripts/prepare_lora_dataset.py
scripts/run_train_lora_*.sh
```

---

## 2. Codex 工作流

### 2.1 每次给 Codex 的统一要求

每个 Codex 任务都应包含这些约束：

```text
你是这个 repo 的 coding agent。我的目标是快速做出可解释的 diffusion 性能剖析 demo。
请遵守：
1. 先阅读 README.md、AGENTS.md 和当前文件结构，再动手。
2. 每次只改与当前任务相关的文件。
3. 不要伪造 benchmark 结果；所有结果必须由脚本生成。
4. 代码必须有清晰 CLI 参数、错误提示、日志输出。
5. 对 GPU timing 使用 CUDA event 或 synchronize，不能只用 time.time()。
6. 每个脚本都要能用 --help 查看参数。
7. 完成后给出：改了哪些文件、如何运行、预期输出、我需要理解的 3 个知识点。
8. 不要引入过重框架；优先 argparse、csv、json、pathlib、dataclasses。
9. 对不确定的库 API，先写最小验证脚本或让我运行命令确认版本。
```

### 2.2 推荐 AGENTS.md

让 Codex 第一个任务先创建 `AGENTS.md`，内容建议如下。

```markdown
# AGENTS.md

## Project goal
Build two small but explainable diffusion performance demo:
1. inference profiling and acceleration;
2. LoRA training throughput and memory profiling.

The project is for interview preparation. Correct methodology and explainability are more important than maximum speed.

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

## Learning rules
After each task, write a short note in LEARNING_LOG.md:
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
```

### 2.3 Codex 交互模式

不要直接说“帮我完成整个项目”。使用下面模式：

```text
Step 1：让 Codex 先解释任务。
Step 2：让 Codex 给出文件级计划。
Step 3：批准后让它改代码。
Step 4：你运行命令。
Step 5：把报错或输出贴回 Codex。
Step 6：让 Codex 修复或总结。
Step 7：你更新 LEARNING_LOG.md。
```

每个任务结束时，你都问 Codex：

```text
请用中文解释这次改动背后的性能知识点，不超过 10 行；另外列出 3 个面试可能追问。
```

---

## 3. 环境与模型选择

### 3.1 硬件使用策略（更新版）

当前可稳定使用的服务器为：

```text
4 × Quadro RTX 8000
2 × NVIDIA A100-SXM4-80GB，其中每张 A100 当前约剩余 25GB 可用显存
```

新的资源规划原则：**主结果全部基于 Quadro RTX 8000，同构多卡实验也只用 Quadro；A100 只作为受限显存下的 optional 对照，不作为主线依赖。**这样做的原因是 A100 虽然单卡能力强，但当前只剩约 25GB 可用显存，可能受其他进程影响；把它放进主实验会降低可复现性。

#### 资源分层

```text
主资源池：4×Quadro RTX 8000
- 用于推理 demo 的主 benchmark、manual timing、torch.profiler、nsys trace。
- 用于 LoRA 训练的主 baseline、ablation。
- 用于 2 卡或 4 卡 DDP optional。因为是同构卡，适合展示多卡训练机制。

可选资源池：2×A100-SXM4-80GB，每张约 25GB free
- 只用于 optional 的 bf16 / A100 对照实验。
- 不用于主 speedup 表，不用于正式 DDP scaling。
- 不建议在 A100 上跑 SDXL + torch.compile 或大 batch LoRA，除非运行前确认 free memory 足够。
```

#### 推理 demo 设备安排

```text
P0 主线：单张 Quadro RTX 8000
- SD1.5，512×512，batch=1，steps=20/30/50，fp16。
- high-level pipeline benchmark、manual pipeline timing、torch.profiler、nsys 全部先在这里完成。
- torch.compile 也优先在 Quadro 上测，因为可用显存更稳定。

P1 可选：单张 Quadro RTX 8000 跑 SDXL
- 只在 SD1.5 主线完成后做。
- SDXL 只做 baseline + 1–2 个关键优化，不要扩展完整 ablation。

P2 可选：单张 A100 跑小规模 bf16 / 对照
- 只跑 SD1.5 512×512 batch=1。
- 只测 fp16/bf16、少量核心配置。
- 结果表里必须标注 a100_25gb_optional，避免让人误以为你独占整张 A100。
```

#### 训练 demo 设备安排

```text
P0 主线：单张 Quadro RTX 8000
- LoRA baseline、AMP、gradient checkpointing、batch size、gradient accumulation、dataloader workers。
- 主表只写 Quadro 单卡结果，保证可复现。

P1 可选：2×Quadro RTX 8000 DDP
- 只在单卡训练表完成后跑。
- 用于展示 DDP、NCCL/all-reduce、扩展效率，不追求漂亮 scaling。

P2 可选：4×Quadro RTX 8000 DDP
- 时间足够再做。
- 若卡住或 scaling 差，写 failure analysis 也可以。

P3 可选：单张 A100 bf16 LoRA
- 只做一个小配置，例如 batch=1、max_train_steps=50。
- 不与 Quadro 混合 DDP，不放进正式 scaling 表。
```

#### 设备绑定与记录规范

不要假设服务器上的 GPU index 固定对应某张卡。每次实验前都运行：

```bash
nvidia-smi
python scripts/env_check.py --json results/env/latest_env.json
```

运行脚本时使用 `CUDA_VISIBLE_DEVICES` 明确绑定。例如：

```bash
# 单卡 Quadro 主实验，假设物理 GPU 0 是 Quadro
CUDA_VISIBLE_DEVICES=0 python src/diffperf/infer/benchmark_pipeline.py ...

# 2×Quadro DDP optional，假设物理 GPU 0,1 是 Quadro
CUDA_VISIBLE_DEVICES=0,1 accelerate launch --multi_gpu --num_processes 2 ...

# A100 optional，假设物理 GPU 4 是 A100，且运行前确认 free memory 约 25GB
CUDA_VISIBLE_DEVICES=4 python src/diffperf/infer/benchmark_pipeline.py --dtype bf16 ...
```

每条结果必须记录这些 metadata：

```text
gpu_name
gpu_physical_ids
gpu_uuid 或 nvidia-smi index
total_memory_gb
free_memory_gb_before_run
cuda_visible_devices
torch_version
cuda_version
diffusers_version
model_id
resolution
batch_size
steps
dtype
```

建议在结果表中使用这些资源标签：

```text
q8000_single_main
q8000_2gpu_ddp_optional
q8000_4gpu_ddp_optional
a100_25gb_bf16_optional
a100_25gb_sanity_optional
```

关键注意事项：

- 不要把 Quadro RTX 8000 和 A100 混在同一个 DDP 结果里声称多卡加速；异构卡结果不干净。
- 不要把 A100 的 25GB free memory 写成“使用 80GB A100 资源”；简历里最多写“在 A100-SXM4 上做过受限显存下的对照实验”。
- 不要把 A100 optional 结果作为主 speedup baseline；主 baseline 用 Quadro RTX 8000。
- 如果 A100 上跑不动 SDXL 或 `torch.compile` OOM，直接标为 skipped/OOM，不要浪费时间。
- 如果 Quadro 上 bf16 不稳定或不支持高效路径，推理和训练主线统一用 fp16；bf16 只放到 A100 optional。

### 3.2 模型选择

优先级：

```text
P0：SD1.5 / 兼容 StableDiffusionPipeline 的模型
P1：SDXL base，作为加分项
P2：LCM / Turbo / Lightning few-step 模型，作为 scheduler/step reduction 展示项
```

推荐策略：

- 第一阶段不要追求最酷模型。用 SD1.5 是因为代码简单、资料多、速度快；
- SDXL 结构更复杂，适合在 SD1.5 demo 稳定后做 optional；
- 若 Hugging Face 模型访问受限，先换 tiny stable diffusion 模型验证代码路径，再回到 SD1.5 / SDXL。

### 3.3 Python 依赖

`requirements.txt` 建议从简：

```text
accelerate
diffusers
transformers
safetensors
peft
datasets
pillow
numpy
pandas
tqdm
matplotlib
rich
psutil
pynvml
```

PyTorch 不建议让 `requirements.txt` 固定安装，因为 CUDA wheel 要匹配机器环境。让 README 写：

```text
请先根据本机 CUDA/driver 安装 PyTorch，再安装 requirements.txt。
```

环境检查脚本 `scripts/env_check.py` 应输出：

```text
python version
torch version
torch cuda version
is cuda available
device count
each GPU name / total memory / capability
cudnn enabled/version
xformers installed or not
nsys available or not
```

---

## 4. 总体时间表

### 2 天最低可交付

| 时间 | 目标 | 必须产物 |
|---|---|---|
| Day 1 上午 | 创建 repo、环境检查、端到端推理跑通 | env_check 输出、第一张生成图 |
| Day 1 下午 | 推理 benchmark + 分段计时 | baseline CSV、manual pipeline timing |
| Day 1 晚上 | torch.profiler / nsys trace | trace JSON、nsys 报告、LEARNING_LOG |
| Day 2 上午 | 推理优化 ablation | fp16/bf16、channels_last、compile、scheduler 表 |
| Day 2 下午 | 结果整理 | RESULTS.md、summary table、截图 |
| Day 2 晚上 | 简历 bullet + 讲解稿 | docs/resume_bullets.md、docs/interview_notes.md |

### 3 天加强版

| 时间 | 目标 | 必须产物 |
|---|---|---|
| Day 3 上午 | LoRA 训练 baseline | train logs、it/s、peak memory |
| Day 3 下午 | LoRA ablation | AMP、checkpointing、batch size、dataloader 表 |
| Day 3 晚上 | DDP optional + 总结 | 2×/4×Quadro DDP 结果或 failure analysis、最终 README |

---

# Part A：扩散模型推理性能剖析与加速实验

## A1. Demo 目标

这个 demo 要展示：

1. 你能跑 text-to-image diffusion pipeline；
2. 你能把推理过程拆成 text encoder、denoising loop、scheduler、VAE decode；
3. 你能使用 `torch.profiler` 和 Nsight Systems 生成 trace；
4. 你能做一因素一变的优化 ablation；
5. 你能解释 latency、throughput、peak memory 和质量 trade-off。

最终结果表长这样：

```text
config_id                 gpu     model   res       bs  steps  dtype  latency_s  speedup  peak_mem_gb  note
baseline_fp16             q8000   sd15    512x512   1   30     fp16   ...        1.00x    ...          high-level pipe
manual_timing             q8000   sd15    512x512   1   30     fp16   ...        ...      ...          text/denoise/vae split
channels_last             q8000   sd15    512x512   1   30     fp16   ...        ...      ...          memory format
compile_unet_steady       q8000   sd15    512x512   1   30     fp16   ...        ...      ...          excludes first compile run
dpm_solver_20_steps       q8000   sd15    512x512   1   20     fp16   ...        ...      ...          quality-latency trade-off
combined_best             q8000   sd15    512x512   1   20     fp16   ...        ...      ...          best measured config
```

## A2. 推理 demo 的学习路线

| 阶段 | 你要写的代码 | 你要学会解释的点 |
|---|---|---|
| A2.1 | 高层 `pipe(prompt)` benchmark | end-to-end latency、warmup、seed、resolution、steps |
| A2.2 | 手动拆 SD1.5 pipeline | tokenizer/text encoder/UNet/scheduler/VAE |
| A2.3 | CUDA timing | GPU 异步执行、CUDA event、synchronize |
| A2.4 | torch.profiler | CPU op、CUDA kernel、trace JSON、Perfetto |
| A2.5 | nsys + NVTX | timeline、GPU idle、memcpy、kernel launch gap |
| A2.6 | ablation runner | 一因素一变、CSV、可复现结果 |
| A2.7 | 优化解释 | dtype、channels_last、compile、scheduler、cache |

---

## A3. Codex 任务 A0：创建 repo 骨架

### 给 Codex 的 prompt

```text
创建一个名为 diffusion-perf-demo 的 Python repo 骨架，用于两个 demo：diffusion 推理性能剖析与 LoRA 训练吞吐/显存优化。

请创建：
- README.md
- RESULTS.md
- LEARNING_LOG.md
- AGENTS.md
- requirements.txt
- scripts/env_check.py
- src/diffperf/__init__.py
- src/diffperf/env.py
- src/diffperf/timing.py
- src/diffperf/metrics.py
- src/diffperf/nvtx.py

要求：
1. 所有脚本用 argparse。
2. env_check.py 能打印 Python、torch、CUDA、GPU 信息、diffusers/transformers/accelerate/peft 版本、nsys 是否可用。
3. timing.py 提供 CudaTimer 和 WallTimer，CudaTimer 要正确 synchronize。
4. metrics.py 提供 append_csv_row(path, row) 和 write_json(path, obj)。
5. nvtx.py 提供 profile_range(name) context manager，同时支持 torch.profiler.record_function 和 torch.cuda.nvtx.range_push/range_pop；没有 CUDA 时优雅降级。
6. 完成后告诉我如何运行 env_check.py。
```

### 你运行

```bash
python scripts/env_check.py
```

### 你要检查

- 是否能识别 Quadro RTX 8000 / A100，并输出每张卡的 total/free memory；
- 是否能看到 `torch.cuda.is_available() == True`；
- 是否显示 CUDA 版本；
- 如果 `nsys` 不存在，先记录，不要卡住。

### 写入 LEARNING_LOG.md

```markdown
## A0 repo/env
- 命令：python scripts/env_check.py
- 观察：...
- 学到：torch.version.cuda 是 PyTorch 编译 CUDA 版本，不一定等于系统 nvcc 版本。
- 仍不清楚：...
```

---

## A4. Codex 任务 A1：高层 pipeline 端到端 benchmark

### 目标

先写最简单、最稳的 benchmark。不要一开始拆 pipeline。

### 给 Codex 的 prompt

```text
实现 src/diffperf/infer/benchmark_pipeline.py，用 Diffusers StableDiffusionPipeline 做端到端 text-to-image benchmark。

CLI 参数至少包括：
- --model-id
- --prompt
- --negative-prompt
- --height
- --width
- --num-inference-steps
- --guidance-scale
- --batch-size
- --dtype {fp32,fp16,bf16}
- --device cuda
- --warmup-runs
- --measure-runs
- --seed
- --output-dir
- --csv-path
- --enable-attention-slicing
- --enable-vae-slicing

实现要求：
1. 加载 pipeline 到指定 device/dtype。
2. 固定 seed，warmup 后再测。
3. 每次 measured run 记录 wall_time_s、cuda_event_time_s、peak_memory_gb、image_path。
4. GPU timing 必须用 CUDA event；每次 run 前 reset_peak_memory_stats。
5. 每次 run 后保存生成图片到 results/infer/images。
6. CSV 中必须包含环境字段：gpu_name、torch_version、cuda_version、diffusers_version、model_id、height、width、steps、guidance_scale、dtype、batch_size。
7. 代码不要依赖 xformers。
8. README 增加运行示例。
```

### 你运行

先用低成本设置：

```bash
python -m src.diffperf.infer.benchmark_pipeline \
  --model-id runwayml/stable-diffusion-v1-5 \
  --prompt "a small red robot reading a book, high quality" \
  --height 512 --width 512 \
  --num-inference-steps 20 \
  --guidance-scale 7.5 \
  --batch-size 1 \
  --dtype fp16 \
  --warmup-runs 1 \
  --measure-runs 3 \
  --seed 42 \
  --output-dir results/infer/images \
  --csv-path results/infer/raw/pipeline_baseline.csv
```

如果 `python -m src.diffperf...` 路径报错，让 Codex 改为标准包结构或用：

```bash
PYTHONPATH=. python src/diffperf/infer/benchmark_pipeline.py ...
```

### 成功标准

- 能生成图片；
- CSV 有 3 行 measured results；
- 每行有 latency 和 peak memory；
- README 有命令；
- 你能解释 warmup 和 measured run 的区别。

### 你要问 Codex

```text
请解释 benchmark_pipeline.py 中 wall_time_s 和 cuda_event_time_s 的区别。为什么 GPU 代码不能只用 time.time()？
```

---

## A5. Codex 任务 A2：手动拆 SD1.5 pipeline 分段计时

### 目标

这是最重要的展示点。高层 `pipe()` 只能告诉你端到端 latency，不能证明你知道 pipeline 结构。手动拆 SD1.5 pipeline 后，你就能说：

```text
我把一次生成拆成 text encoder、denoising loop、UNet forward、scheduler step、VAE decode，分别计时和 profile。
```

### 给 Codex 的 prompt

```text
实现 src/diffperf/infer/benchmark_manual_sd15.py，用 Diffusers StableDiffusionPipeline 的组件手动执行 SD1.5 推理，并做分段计时。

要求：
1. 仍使用 StableDiffusionPipeline 加载模型，但不要直接调用 pipe(prompt) 完成推理。
2. 手动执行这些阶段：
   - tokenize / encode prompt
   - prepare latents
   - denoising loop
     - scheduler.scale_model_input
     - unet forward
     - CFG combine
     - scheduler.step
   - vae decode
   - postprocess / save image
3. 每个阶段用 profile_range(name) 包起来，range 名字固定：
   - text_encode
   - prepare_latents
   - denoising_loop
   - unet_forward
   - cfg_combine
   - scheduler_step
   - vae_decode
   - postprocess
4. 每个 measured run 输出：
   - total_latency_s
   - text_encode_s
   - denoising_loop_s
   - unet_forward_total_s
   - scheduler_step_total_s
   - vae_decode_s
   - postprocess_s
   - peak_memory_gb
5. 支持 --cache-prompt-embeds：如果开启，warmup 后把 prompt embeds 缓存起来，measured run 不重复 text encoder。
6. 支持 --scheduler {default,ddim,euler,dpmpp}。
7. 只需要支持 SD1.5 / StableDiffusionPipeline，不要为了 SDXL 搞复杂。
8. 保证和 benchmark_pipeline.py 的 CLI 参数尽量一致。
9. 在 README 写明：manual 脚本用于理解和 profile，不保证完全覆盖 Diffusers pipeline 的所有高级功能。
```

### 你运行

```bash
PYTHONPATH=. python src/diffperf/infer/benchmark_manual_sd15.py \
  --model-id runwayml/stable-diffusion-v1-5 \
  --prompt "a small red robot reading a book, high quality" \
  --height 512 --width 512 \
  --num-inference-steps 20 \
  --guidance-scale 7.5 \
  --batch-size 1 \
  --dtype fp16 \
  --warmup-runs 1 \
  --measure-runs 3 \
  --seed 42 \
  --scheduler default \
  --output-dir results/infer/images \
  --csv-path results/infer/raw/manual_baseline.csv
```

再跑 prompt cache：

```bash
PYTHONPATH=. python src/diffperf/infer/benchmark_manual_sd15.py \
  --model-id runwayml/stable-diffusion-v1-5 \
  --prompt "a small red robot reading a book, high quality" \
  --height 512 --width 512 \
  --num-inference-steps 20 \
  --guidance-scale 7.5 \
  --batch-size 1 \
  --dtype fp16 \
  --warmup-runs 1 \
  --measure-runs 3 \
  --seed 42 \
  --scheduler default \
  --cache-prompt-embeds \
  --output-dir results/infer/images \
  --csv-path results/infer/raw/manual_cache_prompt.csv
```

### 成功标准

CSV 应能看出：

```text
total_latency_s ≈ text_encode_s + denoising_loop_s + vae_decode_s + postprocess_s + overhead
unet_forward_total_s 是 denoising_loop 的主体
scheduler_step_total_s 通常比 unet_forward 小很多
cache_prompt_embeds 对 batch=1 单 prompt 的总延迟影响可能有限，但能展示你理解 pipeline
```

### 你要学会的解释

- text encoder 只跑一次；
- denoising loop 跑 `num_inference_steps` 次；
- 每一步 UNet 预测噪声；
- scheduler 根据模型输出更新 latent；
- VAE 把 latent decode 成 image；
- CFG 通常会把 conditional/unconditional batch 合并进一次 UNet forward。

---

## A6. Codex 任务 A3：torch.profiler trace

### 目标

生成可拖到 Perfetto UI / Chrome trace 的 trace JSON。

### 给 Codex 的 prompt

```text
实现 src/diffperf/infer/profile_torch.py，对 benchmark_manual_sd15.py 的一次或多次推理使用 torch.profiler 采集 trace。

要求：
1. CLI 参数尽量复用 benchmark_manual_sd15.py。
2. 支持 --profile-output traces/infer/torch/trace.json。
3. 使用 torch.profiler.profile，至少采集 CPU 和 CUDA activity。
4. 支持 record_shapes、profile_memory、with_stack 作为 CLI 开关，默认关闭 with_stack 以避免 trace 太大。
5. 使用 schedule：wait / warmup / active / repeat 可配置；默认 wait=1,warmup=1,active=2,repeat=1。
6. 每次 step 后调用 prof.step()。
7. 保留 profile_range 的 NVTX/record_function 名字，让 trace 里能看到 text_encode、denoising_loop、unet_forward、scheduler_step、vae_decode。
8. 完成后在 scripts/run_infer_profile_torch.sh 写一个可运行示例。
9. README 写明如何把 trace.json 拖进 Perfetto UI 或 Chrome trace。
```

### 你运行

```bash
bash scripts/run_infer_profile_torch.sh
```

或手动：

```bash
PYTHONPATH=. python src/diffperf/infer/profile_torch.py \
  --model-id runwayml/stable-diffusion-v1-5 \
  --prompt "a small red robot reading a book, high quality" \
  --height 512 --width 512 \
  --num-inference-steps 10 \
  --guidance-scale 7.5 \
  --batch-size 1 \
  --dtype fp16 \
  --scheduler default \
  --profile-output traces/infer/torch/manual_sd15_trace.json \
  --wait 1 --warmup 1 --active 2 --repeat 1
```

### 你要截图

打开 trace 后至少截 2 张图：

```text
1. 整体 timeline：能看到 denoising_loop / vae_decode 等 range。
2. 放大 denoising_loop：能看到重复 UNet forward / CUDA kernels。
```

保存到：

```text
results/infer/images/perfetto_overview.png
results/infer/images/perfetto_denoising_zoom.png
```

### 你要学会的解释

- trace JSON 不是结果表，而是定位工具；
- CPU lane 上的 Python op 与 GPU lane 上的 kernel 不是一回事；
- GPU lane 中大空洞可能表示 CPU 没有及时 launch、同步、dataloader、内存拷贝或其他等待；
- `profile_memory=True` 会增大开销，不能用它测最终 latency。

---

## A7. Codex 任务 A4：Nsight Systems + NVTX

### 目标

JD 直接点名 nsys / profiler / Perfetto。必须有一个 `nsys` 跑法。

### 给 Codex 的 prompt

```text
创建 scripts/run_infer_profile_nsys.sh，用 Nsight Systems profile 手动 SD1.5 推理。

要求：
1. 命令使用 nsys profile。
2. trace CUDA、NVTX、cuDNN、cuBLAS、OS runtime，尽量保持命令短。
3. 输出到 traces/infer/nsys/。
4. 运行的 Python 命令使用 benchmark_manual_sd15.py，steps 可设为 10 以降低 trace 大小。
5. README 增加说明：如何用 nsys-ui 打开报告；若服务器无 GUI，可把报告下载到本地看。
6. 如果 nsys 不存在，脚本要给出明确提示。
```

### 推荐命令形态

```bash
nsys profile \
  -t cuda,nvtx,cudnn,cublas,osrt \
  --capture-range=none \
  --force-overwrite=true \
  -o traces/infer/nsys/sd15_manual \
  python src/diffperf/infer/benchmark_manual_sd15.py ...
```

也可以更简单：

```bash
nsys profile -t cuda,nvtx,cudnn,cublas,osrt -o traces/infer/nsys/sd15_manual --force-overwrite=true \
  python src/diffperf/infer/benchmark_manual_sd15.py ...
```

### 你要截图

```text
results/infer/images/nsys_timeline_overview.png
results/infer/images/nsys_nvtx_denoising.png
```

### 你要学会的解释

- `torch.profiler` 更靠近 PyTorch op；
- Nsight Systems 更像系统级 timeline；
- NVTX range 可以把 Python 代码块和 GPU kernel 关联起来；
- Nsight Compute 是单 kernel 深挖工具，本 demo 暂不做。

---

## A8. Codex 任务 A5：推理优化开关

### 目标

让 benchmark 脚本支持常见优化，但每次 ablation 只改一个变量。

### 给 Codex 的 prompt

```text
在 src/diffperf/infer/benchmark_manual_sd15.py 中增加优化开关，并保持默认行为不变。

新增 CLI：
- --channels-last：对 unet 和 vae 设置 channels_last memory_format。
- --compile-unet：对 pipe.unet 使用 torch.compile。
- --compile-vae：对 pipe.vae.decode 或 vae 使用 torch.compile；如果 API 不稳定，给出 warning 并跳过。
- --compile-mode，默认 reduce-overhead。
- --disable-safety-checker：允许关闭 safety checker 以减少非核心开销，并在 CSV 中记录。
- --enable-attention-slicing：作为省显存配置，不默认当作加速。
- --enable-vae-slicing：作为省显存配置。
- --attention-backend {default,sdpa,xformers}：xformers 如果未安装要清晰报错或跳过。

要求：
1. 每个开关都写入 CSV。
2. compile 要区分 cold-start 和 steady-state：脚本中 warmup 不计入 measured runs，但 README 要说明首次 compile 可能很慢。
3. dynamic shape 相关不要做复杂支持，只在 README 说明本 demo 固定 resolution/batch 是为了避免 recompile 干扰。
4. 如果某个开关对当前 diffusers/torch 版本无效，不要 silent pass，要打印 warning。
```

### 你运行的最小 ablation

每个配置 `measure-runs=5`，不要太少。

```bash
# baseline
PYTHONPATH=. python src/diffperf/infer/benchmark_manual_sd15.py ... \
  --dtype fp16 --csv-path results/infer/raw/ablation.csv --config-id baseline_fp16

# channels_last
PYTHONPATH=. python src/diffperf/infer/benchmark_manual_sd15.py ... \
  --dtype fp16 --channels-last --csv-path results/infer/raw/ablation.csv --config-id channels_last

# compile_unet
PYTHONPATH=. python src/diffperf/infer/benchmark_manual_sd15.py ... \
  --dtype fp16 --compile-unet --csv-path results/infer/raw/ablation.csv --config-id compile_unet

# prompt cache
PYTHONPATH=. python src/diffperf/infer/benchmark_manual_sd15.py ... \
  --dtype fp16 --cache-prompt-embeds --csv-path results/infer/raw/ablation.csv --config-id prompt_cache
```

### 你要学会的解释

| 优化 | 你应该怎么解释 |
|---|---|
| fp16/bf16 | Tensor Core / 显存带宽 / 数值稳定 trade-off；推理通常更安全 |
| channels_last | 改变 NCHW 内存布局，可能让 convolution 更高效 |
| SDPA/xformers | attention kernel 更省显存/更快，收益取决于模型和版本 |
| torch.compile | 编译 PyTorch graph，减少 Python overhead/融合 kernel；有 cold-start 和 graph break |
| prompt cache | 多次同 prompt 或服务端复用 prompt embedding 时有用；单次生成收益有限 |
| VAE slicing | 省显存，可能更慢；不要包装成加速 |

---

## A9. Codex 任务 A6：scheduler / step reduction ablation

### 目标

这是你 training-free 背景最容易讲顺的部分：不改权重，通过 sampler/scheduler 和步数 trade-off 换速度。

### 给 Codex 的 prompt

```text
为 benchmark_manual_sd15.py 完善 scheduler 切换，并创建 scripts/run_infer_ablation.sh。

要求：
1. 支持 scheduler：default、ddim、euler、dpmpp。
2. 对每个 scheduler 跑 steps：50、30、20、10。
3. 每个配置至少 warmup 1 次、measure 3 次。
4. 把所有结果 append 到 results/infer/raw/scheduler_ablation.csv。
5. 每个配置保存第一张图，文件名包含 config_id。
6. scripts/summarize_infer.py 读取 CSV，按 config_id 聚合 mean/std latency、mean peak memory、speedup，并输出 Markdown 表到 results/infer/tables/scheduler_summary.md。
7. RESULTS.md 自动或半自动引用 summary 表。
```

### 你运行

```bash
bash scripts/run_infer_ablation.sh
python scripts/summarize_infer.py \
  --input results/infer/raw/scheduler_ablation.csv \
  --output results/infer/tables/scheduler_summary.md \
  --baseline-config default_steps_50
```

### 成功标准

你应该得到一张能放进 README 的表：

```text
config_id       scheduler  steps  mean_latency_s  std_latency_s  speedup  peak_mem_gb  image
默认50步         default    50     ...             ...            1.00x    ...          ...
DPM++20步        dpmpp      20     ...             ...            ...      ...          ...
DPM++10步        dpmpp      10     ...             ...            ...      ...          ...
Euler20步        euler      20     ...             ...            ...      ...          ...
```

### 你要学会的解释

- scheduler reduction 是算法层加速，不是纯系统层加速；
- 少步会影响质量，因此写 `quality-latency trade-off`；
- latency 近似随 denoising steps 降低，但并非完全线性，因为 text encoder、VAE、postprocess 是固定成本；
- scheduler 本身计算通常不是主耗时，主耗时仍是每步 denoiser forward。

---

## A10. Codex 任务 A7：结果汇总和展示材料

### 给 Codex 的 prompt

```text
完善 scripts/summarize_infer.py 和 RESULTS.md。

要求：
1. summarize_infer.py 能读取一个或多个 CSV。
2. 按 config_id 聚合：count、mean_latency_s、std_latency_s、median_latency_s、mean_cuda_event_s、mean_peak_memory_gb。
3. 计算 speedup，baseline 由 --baseline-config 指定。
4. 输出 Markdown 表和 CSV 表。
5. RESULTS.md 包含：
   - 实验环境
   - benchmark methodology
   - baseline breakdown
   - optimization ablation
   - profiler trace 截图位置
   - what worked
   - what did not work / caveats
6. 不要写不存在的数字；如果某个结果文件不存在，留 TODO。
```

### RESULTS.md 结构

```markdown
# Results

## Environment

## Methodology
- fixed prompt / seed / resolution / batch / steps
- warmup runs excluded
- CUDA event timing and wall timing
- peak memory from torch.cuda.max_memory_allocated

## Inference baseline breakdown

## Profiling traces
- torch.profiler trace: ...
- Nsight Systems report: ...
- screenshots: ...

## Inference ablation

## Key observations
1. ...
2. ...
3. ...

## Caveats
- This is a demo-scale benchmark.
- Quality is judged only by visual inspection unless otherwise noted.
- compile cold-start is excluded from steady-state latency.
```

### 最终简历 bullet 草稿

```text
扩散模型推理性能剖析与加速实验 | PyTorch, Diffusers, torch.profiler, Nsight Systems, Perfetto
- 基于 Diffusers 搭建 Stable Diffusion 端到端推理 benchmark，拆解 text encoder、denoising loop、scheduler step、VAE decode 等模块；使用 torch.profiler 与 Nsight Systems + NVTX 导出 trace，定位 GPU idle、kernel launch gap、显存峰值与端到端延迟瓶颈。
- 在 Quadro RTX 8000 上完成主 ablation，并在 A100-SXM4 受限显存环境下做 optional bf16/对照实验；比较 fp16/bf16、channels_last、SDPA、torch.compile、prompt embedding cache、scheduler step reduction 等策略的 latency、throughput、peak memory 与 quality-latency trade-off。
- 区分 torch.compile cold-start 与 steady-state latency，分析固定 shape 下编译收益及 dynamic shape / resolution 变化导致 recompile 的部署影响。
```

等你有真实数字后，可以把第二条改成：

```text
- 将 [模型/分辨率/步数] 的平均推理延迟从 [A]s 降至 [B]s，峰值显存 [下降/基本持平]；保留 profiler trace 与可复现实验脚本。
```

---

# Part B：扩散模型 LoRA 训练吞吐与显存优化实验

## B1. Demo 目标

训练 demo 只需要证明你理解训练性能结构。目标不是训出好看的 LoRA。

必须展示：

1. LoRA fine-tuning 能跑通；
2. 能记录 `it/s`、`samples/s`、`peak memory`；
3. 能比较 AMP、gradient checkpointing、batch size、gradient accumulation、dataloader workers；
4. 如有时间，能用 2×/4×Quadro RTX 8000 跑 DDP，并解释通信和小 batch 下扩展效率可能不好；
5. 能用 nsys 或 torch.profiler 看 forward / backward / optimizer / dataloader。

最终结果表长这样：

```text
config_id                 gpu       precision  bs  grad_accum  ckpt  workers  it_s  samples_s  peak_mem_gb  note
single_fp16_bs1           q8000     fp16       1   1           off   4        ...   ...        ...          baseline
single_fp16_ckpt          q8000     fp16       1   1           on    4        ...   ...        ...          lower memory, maybe slower
single_fp16_bs2           q8000     fp16       2   1           off   4        ...   ...        ...          batch scaling
single_bf16_bs1_a100      A100-25G  bf16       1   1           off   4        ...   ...        ...          optional; constrained free memory
2xq8000_ddp_bs1_each      2xq8000   fp16       1   1           off   4        ...   ...        ...          optional
4xq8000_ddp_bs1_each      4xq8000   fp16       1   1           off   4        ...   ...        ...          optional if time
```

---

## B2. 训练 demo 路线选择

有两种实现方式。

### 路线 1：优先推荐，复用 Diffusers 官方 LoRA 训练脚本

优点：快、可信、接近真实工程。  
缺点：脚本较长，你需要通过阅读关键段落理解训练 loop。

做法：

1. 把 Diffusers 官方 `train_text_to_image_lora.py` 复制到 `third_party/diffusers_examples/`；
2. 记录来源、diffusers 版本、是否改动；
3. 先不改脚本，跑 baseline；
4. 再让 Codex 加少量 profiling hooks。

### 路线 2：自写极简 LoRA 训练 loop

优点：教学性强。  
缺点：2–3 天内容易踩 diffusers/PEFT API 坑。

建议：只有在路线 1 跑通后再做。

本计划以路线 1 为主。

---

## B3. Codex 任务 B0：准备本地训练数据集

### 目标

为了不依赖外部数据集，先用推理 demo 生成的图片构造一个小型 imagefolder 数据集。这个数据集只用于性能测试，不用于宣称模型质量。

### 给 Codex 的 prompt

```text
实现 scripts/prepare_lora_dataset.py，用于构造 Diffusers LoRA 训练可用的本地 imagefolder 数据集。

输入方式：
1. 如果 --source-images 指定目录，则复制该目录下 png/jpg 图片到输出目录。
2. 如果没有 source-images，则生成 N 张简单 PIL 图像作为 fallback。fallback 图像只用于性能 smoke test。
3. 为每张图片写 metadata.jsonl，每行包含 file_name 和 text 字段。
4. 支持 --caption-template，例如 "a photo of sks object, sample {i}"。
5. 输出目录结构：
   data/lora_tiny/
     image_000.png
     image_001.png
     metadata.jsonl
6. README 写明：该数据集仅用于训练吞吐/显存测试，不用于评价 LoRA 质量。
```

### 你运行

用推理 demo 图片：

```bash
python scripts/prepare_lora_dataset.py \
  --source-images results/infer/images \
  --output-dir data/lora_tiny \
  --caption-template "a small red robot reading a book, high quality, sample {i}"
```

fallback：

```bash
python scripts/prepare_lora_dataset.py \
  --output-dir data/lora_tiny \
  --num-images 32 \
  --caption-template "a colorful geometric pattern, sample {i}"
```

### 成功标准

```bash
ls data/lora_tiny
head data/lora_tiny/metadata.jsonl
```

你应看到图片和 captions。

### 你要学会的解释

- Diffusers text-to-image LoRA 脚本需要 image + caption；
- `metadata.jsonl` 把图片文件名和文本 caption 对齐；
- 这个数据集只用于性能路径，不说明模型效果。

---

## B4. Codex 任务 B1：接入官方 LoRA 训练脚本

### 给 Codex 的 prompt

```text
为训练 demo 接入 Diffusers 官方 train_text_to_image_lora.py。

要求：
1. 在 third_party/diffusers_examples/README.md 写明：脚本来自 Hugging Face Diffusers examples，记录获取日期和 diffusers 版本。
2. 如果当前环境没有该脚本，不要自动乱下载；请给我明确命令，让我手动 clone 或复制。
3. 创建 scripts/run_train_lora_baseline.sh，使用 accelerate launch 启动 LoRA 训练。
4. baseline 使用本地 data/lora_tiny 数据集，max_train_steps 先设为 20 或 50。
5. 参数至少包括：
   - pretrained_model_name_or_path
   - train_data_dir
   - resolution 512
   - train_batch_size 1
   - gradient_accumulation_steps 1
   - learning_rate
   - max_train_steps
   - mixed_precision fp16
   - output_dir outputs/lora/baseline
6. 训练日志保存到 results/train/raw/baseline.log。
7. README 写明如何运行 accelerate config；如果不想交互配置，给出最小 accelerate launch 参数。
```

### 你运行

如果需要配置 accelerate：

```bash
accelerate config
```

先跑 20 step smoke test：

```bash
bash scripts/run_train_lora_baseline.sh
```

如果脚本需要模型访问权限，先使用和推理 demo 同一个 `model-id`。

### 成功标准

- 输出目录有 LoRA 权重或 checkpoint；
- log 中有 loss 和 step；
- 没有 OOM；
- 可以看到训练速度或自己计算 step time。

### 你要学会的解释

- LoRA 只训练低秩 adapter，不更新完整 UNet 权重；
- 训练每步通常包括 VAE encode、加噪、UNet forward、loss、backward、optimizer step；
- text encoder 是否训练取决于脚本参数；demo 默认不训练 text encoder。

---

## B5. Codex 任务 B2：训练日志解析与显存记录

### 目标

官方脚本日志不一定直接给你想要的 CSV。你需要一个解析器，把训练日志变成表。

### 给 Codex 的 prompt

```text
实现 scripts/summarize_train.py 和必要的日志规范。

要求：
1. 读取 results/train/raw/*.log 或自定义 CSV。
2. 尽量解析 step、loss、step_time、it/s、samples/s。
3. 如果官方 log 无法解析 step_time，则在 run_train_lora_baseline.sh 外层用 /usr/bin/time 和 nvidia-smi 快照作为 fallback，并在结果里标注 method=fallback。
4. summarize_train.py 输出 results/train/tables/train_summary.md 和 CSV。
5. 表字段包括：config_id、gpu、precision、batch_size、grad_accum、gradient_checkpointing、num_workers、max_train_steps、total_time_s、mean_step_time_s、it_s、samples_s、peak_memory_gb、notes。
6. 如果缺字段，不要编造，填 NA。
```

### 更好的做法：改造 profile 版训练脚本

如果 baseline 跑通，让 Codex 继续：

```text
复制官方 LoRA 训练脚本为 third_party/diffusers_examples/train_text_to_image_lora_profiled.py，并做最小侵入改造：
1. 新增 --metrics-csv 参数，每个 optimizer step 追加一行 metrics。
2. 每行包含 step、loss、step_time_s、lr、peak_memory_gb。
3. 在每个 step 开始前 reset_peak_memory_stats，结束后 synchronize。
4. 新增 --profile-torch、--profile-output、--profile-wait、--profile-warmup、--profile-active 参数。
5. 使用 torch.profiler.profile 包裹训练 loop，并在每个 train step 调 prof.step()。
6. 给关键阶段加 record_function：vae_encode、noise_sample、text_encode、unet_forward、loss_compute、backward、optimizer_step。
7. 保持原脚本训练逻辑不变；如果无法安全插入，就停止并说明原因。
```

### 你要学会的解释

- `it/s = optimizer steps per second`；
- `samples/s = it/s × batch_size × world_size`，如果有 gradient accumulation 要说明统计口径；
- peak memory 要按每个进程/每张卡看；
- 如果日志无法精确记录，不要假装精确。

---

## B6. Codex 任务 B3：训练 ablation 脚本

### 给 Codex 的 prompt

```text
创建 scripts/run_train_lora_ablation.sh，顺序运行一组小规模 LoRA 训练 ablation。

要求：
1. 每个 config max_train_steps 设为 50 或 100，保证时间可控。
2. 每个配置写不同 output_dir 和 metrics/log 路径。
3. 至少包含：
   - fp16_bs1_no_ckpt
   - fp16_bs1_ckpt
   - fp16_bs2_no_ckpt
   - fp16_bs1_grad_accum4
   - fp16_bs1_workers0
   - fp16_bs1_workers4
4. 如果 A100 当前 free memory 足够，增加 a100_bf16_bs1_no_ckpt optional；运行前记录 free memory，不作为主结果。
5. 如果单卡训练表已经完成，增加 ddp_2xq8000_bs1_each optional；4×Quadro DDP 作为更后置 optional，默认注释掉。
6. 每个 config 开始前打印 config_id，结束后打印 log 路径。
7. 运行失败不要吞掉错误。
```

### 你运行

```bash
bash scripts/run_train_lora_ablation.sh
python scripts/summarize_train.py \
  --input-dir results/train/raw \
  --output-md results/train/tables/train_summary.md
```

### DDP optional 命令形态

只用 2×Quadro RTX 8000；不要混入 A100：

```bash
CUDA_VISIBLE_DEVICES=0,1 accelerate launch \
  --multi_gpu \
  --num_processes 2 \
  third_party/diffusers_examples/train_text_to_image_lora_profiled.py \
  ...
```

不要把 A100 和 Quadro RTX 8000 混在一起做正式 scaling 表。A100 只做单卡 optional 对照。

### 你要学会的解释

| 配置 | 预期解释 |
|---|---|
| gradient checkpointing | 降低 activation 显存，但 backward 要重算，可能降低吞吐 |
| gradient accumulation | 模拟更大有效 batch；不等于单步更快 |
| batch size 增大 | 可能提高 GPU 利用率，但显存上升 |
| dataloader workers | 太低可能 CPU 供数慢，太高也可能 overhead |
| DDP | 每张卡各跑一份模型，梯度同步；小 batch/小模型/PCIe 下 scaling 可能一般 |
| bf16 vs fp16 | bf16 动态范围更大，A100 上作为 optional；Quadro 主线使用 fp16，不把 bf16 当主结论 |

---

## B7. Codex 任务 B4：训练 nsys / torch profiler trace

### nsys prompt

```text
创建 scripts/run_train_profile_nsys.sh，对一个 20 step LoRA 训练做 Nsight Systems profile。

要求：
1. 使用 nsys profile -t cuda,nvtx,cudnn,cublas,osrt。
2. 输出到 traces/train/nsys/。
3. 训练 steps 限制为 20，避免 trace 太大。
4. 如果使用 profile 版训练脚本，要保留 NVTX/record_function 阶段名：vae_encode、unet_forward、backward、optimizer_step。
5. README 写明如何打开报告以及重点看什么。
```

### torch.profiler prompt

```text
如果 train_text_to_image_lora_profiled.py 已经支持 --profile-torch，请创建 scripts/run_train_profile_torch.sh。
要求：
1. active steps 不超过 3，避免 trace 太大。
2. 输出 trace 到 traces/train/torch/lora_train_trace.json。
3. README 写明：profile_memory 和 with_stack 会增加开销，不用于最终 throughput 统计。
```

### 你要截图

```text
results/train/images/train_nsys_overview.png
results/train/images/train_backward_optimizer_zoom.png
```

### 你要学会的解释

- 训练比推理多了 backward 和 optimizer；
- LoRA 只训练少量参数，但 forward/backward 仍要穿过 UNet；
- checkpointing 主要影响 activation memory；
- DDP trace 里可能出现 NCCL all-reduce 或等待。

---

## B8. Codex 任务 B5：训练 RESULTS 和简历 bullet

### 给 Codex 的 prompt

```text
完善 RESULTS.md 中的训练部分，并创建 docs/resume_bullets.md。

训练部分包括：
1. 训练实验环境。
2. 数据集说明：本地 tiny dataset，仅用于 throughput/memory。
3. benchmark methodology：max_train_steps、warmup、统计口径、samples/s 计算方式。
4. ablation 表。
5. profile trace 截图路径。
6. observations：AMP、checkpointing、batch size、dataloader、DDP optional。
7. caveats：小数据集、小步数、质量不作为指标。

resume_bullets.md 生成中文简历 bullet，但不要填不存在的数字。数字位置用 [A] [B] 占位。
```

### 简历 bullet 草稿

```text
扩散模型 LoRA 训练吞吐与显存优化实验 | PyTorch, Diffusers, Accelerate, AMP, DDP
- 复现 Diffusers LoRA fine-tuning 流程，使用 torch.profiler / Nsight Systems 拆解 VAE encode、UNet forward、backward、optimizer、dataloader 与 CUDA kernel 时间占比，记录 it/s、samples/s 与 peak memory。
- 比较 AMP、gradient checkpointing、gradient accumulation、dataloader workers、batch size 与 2×/4×Quadro DDP 对训练吞吐和显存的影响，分析显存-吞吐 trade-off 及通信等待造成的扩展效率损失。
```

有真实数字后：

```text
- 在单张 Quadro RTX 8000 上将 LoRA 训练吞吐从 [A] samples/s 提升到 [B] samples/s / 或将峰值显存从 [C]GB 降至 [D]GB，并保留可复现日志与 profile trace。
```

---

# Part C：Codex 逐任务 Prompt 清单

下面是建议你直接复制给 Codex 的任务序列。每次只复制一个任务。

## C0. 初始化项目

```text
请按照我提供的 plan 初始化 diffusion-perf-demo repo。先创建 AGENTS.md、README.md、RESULTS.md、LEARNING_LOG.md、requirements.txt、scripts/env_check.py、src/diffperf/env.py、timing.py、metrics.py、nvtx.py。

重点：不要写 benchmark 主逻辑，先把环境检查、计时、CSV/JSON 工具打牢。完成后告诉我运行 python scripts/env_check.py 的命令和预期输出。
```

## C1. 端到端推理 benchmark

```text
请实现 Diffusers StableDiffusionPipeline 的端到端推理 benchmark：src/diffperf/infer/benchmark_pipeline.py。
要求支持 dtype、height/width、steps、guidance、batch size、warmup、measure runs、seed、CSV 输出、图片保存、CUDA event timing、peak memory。
不要做手动 pipeline 拆解。完成后更新 README 的运行示例。
```

## C2. 手动拆 SD1.5 pipeline

```text
请实现 src/diffperf/infer/benchmark_manual_sd15.py，手动执行 SD1.5 pipeline 并做分段计时。必须有 text_encode、prepare_latents、denoising_loop、unet_forward、cfg_combine、scheduler_step、vae_decode、postprocess 的 profile_range。支持 prompt embedding cache 和 scheduler 切换。
完成后更新 README，解释 manual 脚本只用于 SD1.5/StableDiffusionPipeline。
```

## C3. torch.profiler 推理 trace

```text
请实现 src/diffperf/infer/profile_torch.py 和 scripts/run_infer_profile_torch.sh，对手动 SD1.5 pipeline 生成 torch.profiler trace JSON。支持 wait/warmup/active/repeat、record_shapes、profile_memory、with_stack。完成后 README 写明如何用 Perfetto/Chrome trace 打开。
```

## C4. nsys 推理 trace

```text
请创建 scripts/run_infer_profile_nsys.sh，用 Nsight Systems 对 benchmark_manual_sd15.py 采集 CUDA/NVTX/cuDNN/cuBLAS/osrt timeline。输出到 traces/infer/nsys。脚本要检查 nsys 是否存在，不存在就给出提示。
```

## C5. 推理优化开关

```text
请为 benchmark_manual_sd15.py 增加推理优化开关：channels_last、compile_unet、compile_vae、compile_mode、disable_safety_checker、attention_backend、attention_slicing、vae_slicing。每个开关都写入 CSV。不要默认启用。注意 compile cold-start 不计入 measured run。
```

## C6. 推理 ablation runner

```text
请创建 scripts/run_infer_ablation.sh，系统运行 baseline、channels_last、compile_unet、prompt_cache、不同 scheduler/steps 的 ablation。每个 config 使用 config_id 写入同一个 CSV。再实现 scripts/summarize_infer.py，把结果聚合成 Markdown 表和 CSV 表。
```

## C7. 推理结果文档

```text
请根据现有脚本完善 RESULTS.md 的 inference 部分。不要填任何不存在的数字，缺结果用 TODO。结构包括 Environment、Methodology、Baseline breakdown、Profiler traces、Ablation、Key observations、Caveats。
```

## C8. 准备 LoRA 数据集

```text
请实现 scripts/prepare_lora_dataset.py，生成 Diffusers imagefolder 格式的小数据集。支持从 results/infer/images 复制图片，也支持生成 fallback PIL 图。输出 metadata.jsonl，字段包含 file_name 和 text。更新 README 训练数据准备说明。
```

## C9. 接入 LoRA 训练脚本

```text
请为训练 demo 接入 Diffusers 官方 train_text_to_image_lora.py。不要自动从不可信来源下载；如果脚本不存在，请给出我需要手动执行的命令。创建 third_party/diffusers_examples/README.md 记录来源。创建 scripts/run_train_lora_baseline.sh，用 accelerate launch 跑本地 data/lora_tiny，max_train_steps=20 起步，日志保存到 results/train/raw/baseline.log。
```

## C10. 训练 metrics 和 profiler 改造

```text
请复制官方 LoRA 脚本为 third_party/diffusers_examples/train_text_to_image_lora_profiled.py，并做最小侵入 profiler 改造：新增 --metrics-csv，每个 optimizer step 记录 loss、step_time_s、peak_memory_gb；新增 --profile-torch 和 profile schedule 参数；给 vae_encode、noise_sample、text_encode、unet_forward、loss_compute、backward、optimizer_step 加 record_function。保持原训练逻辑不变。若 API 复杂无法安全修改，请停止并解释。
```

## C11. 训练 ablation runner

```text
请创建 scripts/run_train_lora_ablation.sh 和 scripts/summarize_train.py。ablation 包含 q8000_fp16_bs1_no_ckpt、q8000_fp16_bs1_ckpt、q8000_fp16_bs2_no_ckpt、q8000_fp16_bs1_grad_accum4、workers0、workers4。DDP 2xq8000 作为注释掉的 optional block；4xq8000 作为更后置 optional。A100 bf16 单卡作为注释掉的 optional block，运行前检查 free memory。summarize_train.py 输出 results/train/tables/train_summary.md 和 CSV。
```

## C12. 训练 nsys/torch profiler trace

```text
请创建 scripts/run_train_profile_nsys.sh 和可选 scripts/run_train_profile_torch.sh。训练 steps 限制为 20，输出 traces/train/nsys 和 traces/train/torch。README 写明如何打开 trace，以及重点看 forward/backward/optimizer/dataloader/NCCL。
```

## C13. 最终文档和讲解稿

```text
请完善 README.md、RESULTS.md、docs/interview_notes.md、docs/resume_bullets.md、docs/troubleshooting.md。要求：
1. 不填不存在的实验数字。
2. 明确哪些结果已跑，哪些是 optional。
3. interview_notes.md 用中文写 3–5 分钟讲解稿。
4. resume_bullets.md 给出有数字版和无数字版两种写法。
5. troubleshooting.md 收集 Hugging Face 模型权限、CUDA OOM、torch.compile 慢、trace 太大、xformers 安装失败、DDP 卡住等问题。
```

---

# Part D：实验命令模板

## D1. 环境检查

```bash
python scripts/env_check.py
```

## D2. 推理 baseline

```bash
PYTHONPATH=. python src/diffperf/infer/benchmark_pipeline.py \
  --model-id runwayml/stable-diffusion-v1-5 \
  --prompt "a small red robot reading a book, high quality" \
  --height 512 \
  --width 512 \
  --num-inference-steps 20 \
  --guidance-scale 7.5 \
  --batch-size 1 \
  --dtype fp16 \
  --warmup-runs 1 \
  --measure-runs 3 \
  --seed 42 \
  --output-dir results/infer/images \
  --csv-path results/infer/raw/pipeline_baseline.csv
```

## D3. 手动 pipeline baseline

```bash
PYTHONPATH=. python src/diffperf/infer/benchmark_manual_sd15.py \
  --model-id runwayml/stable-diffusion-v1-5 \
  --prompt "a small red robot reading a book, high quality" \
  --height 512 \
  --width 512 \
  --num-inference-steps 20 \
  --guidance-scale 7.5 \
  --batch-size 1 \
  --dtype fp16 \
  --warmup-runs 1 \
  --measure-runs 5 \
  --seed 42 \
  --scheduler default \
  --config-id manual_baseline \
  --output-dir results/infer/images \
  --csv-path results/infer/raw/manual_ablation.csv
```

## D4. 推理 profile

```bash
bash scripts/run_infer_profile_torch.sh
bash scripts/run_infer_profile_nsys.sh
```

## D5. 推理 ablation

```bash
bash scripts/run_infer_ablation.sh
python scripts/summarize_infer.py \
  --input results/infer/raw/manual_ablation.csv results/infer/raw/scheduler_ablation.csv \
  --output-md results/infer/tables/infer_summary.md \
  --output-csv results/infer/tables/infer_summary.csv \
  --baseline-config manual_baseline
```

## D6. LoRA 数据集

```bash
python scripts/prepare_lora_dataset.py \
  --source-images results/infer/images \
  --output-dir data/lora_tiny \
  --caption-template "a small red robot reading a book, high quality, sample {i}"
```

## D7. LoRA baseline

```bash
bash scripts/run_train_lora_baseline.sh
```

## D8. LoRA ablation

```bash
bash scripts/run_train_lora_ablation.sh
python scripts/summarize_train.py \
  --input-dir results/train/raw \
  --output-md results/train/tables/train_summary.md \
  --output-csv results/train/tables/train_summary.csv
```

## D9. LoRA profile

```bash
bash scripts/run_train_profile_nsys.sh
bash scripts/run_train_profile_torch.sh
```

---

# Part E：结果解释模板

## E1. 推理实验讲解模板

```text
我做了一个 Diffusers Stable Diffusion 推理性能剖析 demo。先用高层 pipeline 得到端到端 baseline，然后手动拆了 SD1.5 的推理过程，把一次生成分成 text encoder、prepare latents、denoising loop、scheduler step、VAE decode 和 postprocess。

计时上我没有只用 Python time.time，而是 warmup 后用 CUDA event 和显式 synchronize 统计 GPU 时间，同时记录 torch.cuda.max_memory_allocated 的峰值显存。之后用 torch.profiler 导出 trace JSON，并用 Perfetto 查看 CPU/GPU timeline；另外用 Nsight Systems + NVTX 看系统级 timeline。

优化上我做了一因素一变的 ablation，包括 fp16/bf16、channels_last、SDPA/xformers optional、torch.compile、prompt embedding cache，以及 scheduler/step reduction。我的结论是：denoising loop 仍是主要耗时，降低 steps 会显著降低 latency，但这是质量-速度 trade-off；torch.compile 需要区分首次编译和 steady-state；channels_last/attention 优化收益依赖模型和硬件；prompt cache 对多次复用 prompt 更有意义。
```

## E2. 训练实验讲解模板

```text
训练侧我做了一个小规模 LoRA fine-tuning 性能 demo，目标不是训练出高质量风格，而是理解训练吞吐和显存瓶颈。我用本地 imagefolder 数据集跑 Diffusers LoRA 脚本，记录每步耗时、it/s、samples/s 和 peak memory。

我比较了 AMP、gradient checkpointing、gradient accumulation、batch size、dataloader workers，并可选跑 2×/4×Quadro DDP。我的重点观察是：LoRA 虽然只训练少量参数，但 forward/backward 仍穿过 UNet；gradient checkpointing 通常降低 activation 显存但会增加重算；batch size 增大可能提高利用率但受显存限制；DDP 在小 batch 下可能被通信和同步开销影响。
```

---

# Part F：学习检查表

每完成一个任务，在 `LEARNING_LOG.md` 填下面模板。

```markdown
## Task: ...

### Commands
```bash
...
```

### Observed results
- Latency:
- Peak memory:
- Generated files:
- Error / warning:

### What I learned
1. ...
2. ...
3. ...

### What I can explain in interview
1. ...
2. ...
3. ...

### Still unclear
- ...
```

## 推理侧检查表

- [ ] 我能解释 StableDiffusionPipeline 的主要模块。
- [ ] 我能解释 denoising loop 为什么最耗时。
- [ ] 我能解释 CFG 和 guidance scale。
- [ ] 我能解释 scheduler step reduction 为什么是质量-速度 trade-off。
- [ ] 我能解释 CUDA event timing。
- [ ] 我能打开 torch.profiler trace。
- [ ] 我能打开 nsys report。
- [ ] 我能解释 torch.compile cold-start。
- [ ] 我能解释 channels_last 是否一定有效。
- [ ] 我知道 VAE slicing/offload 可能省显存但变慢。

## 训练侧检查表

- [ ] 我能解释 LoRA 训练了哪些参数。
- [ ] 我能解释 VAE encode、加噪、UNet forward、loss、backward、optimizer step。
- [ ] 我能解释 AMP 对吞吐和显存的影响。
- [ ] 我能解释 gradient checkpointing 的 trade-off。
- [ ] 我能解释 gradient accumulation 的统计口径。
- [ ] 我能解释 DDP 的基本同步逻辑。
- [ ] 我能在 trace 里找到 forward/backward/optimizer。
- [ ] 我不会把小数据集 LoRA demo 包装成高质量训练成果。

---

# Part G：Troubleshooting 预案

## G1. Hugging Face 模型无法访问

处理顺序：

1. 确认是否需要 `huggingface-cli login`；
2. 换成你已有缓存的模型；
3. 换 tiny stable diffusion 模型先验证代码；
4. README 写明最终正式结果使用哪个模型。

## G2. CUDA OOM

推理侧：

```text
降低 resolution
降低 batch size
用 fp16
启用 attention slicing / VAE slicing，注意这可能变慢
换 SD1.5，不要一开始上 SDXL
```

训练侧：

```text
train_batch_size=1
gradient_checkpointing
mixed_precision=fp16/bf16
降低 resolution
减少 dataloader workers
```

## G3. torch.compile 很慢

解释：

```text
第一次运行包含编译开销，不代表 steady-state latency。
必须 warmup 后再统计 measured run。
固定 shape 更适合 compile；动态 resolution/batch 可能触发 recompile。
```

## G4. trace 太大打不开

处理：

```text
减少 active steps
关闭 with_stack
关闭 profile_memory
steps 从 20 降到 5 或 10
只 profile 一次推理或少量训练 step
```

## G5. xformers 安装失败

处理：

```text
不强依赖 xformers。
优先使用 PyTorch 2 的 SDPA。
README 里把 xformers 标为 optional。
```

## G6. DDP 卡住

处理：

```text
先单卡跑通。
只用 2×或 4×Quadro RTX 8000，不混 A100。
设置 CUDA_VISIBLE_DEVICES=0,1。
检查 accelerate config。
降低 num_workers。
用 NCCL_DEBUG=INFO 看日志。
如果仍失败，把 DDP 标为 attempted optional，不写进主结果。
```

---

# Part H：最终提交物清单

## 最低可展示版本

```text
[ ] README.md：能跑命令
[ ] RESULTS.md：有环境、方法、至少一张推理 ablation 表
[ ] results/infer/raw/*.csv
[ ] results/infer/tables/*.md
[ ] traces/infer/torch/*.json
[ ] traces/infer/nsys/*
[ ] results/infer/images/*.png，包括生成图和 trace 截图
[ ] docs/resume_bullets.md
[ ] docs/interview_notes.md
```

## 加强版

```text
[ ] data/lora_tiny/metadata.jsonl
[ ] results/train/raw/*.log 或 *.csv
[ ] results/train/tables/train_summary.md
[ ] traces/train/nsys/*
[ ] traces/train/torch/*.json
[ ] docs/troubleshooting.md
[ ] 2×/4×Quadro DDP optional 结果或 failure analysis
```

---

# Part I：面试时不要说错的话

## 可以说

```text
我做的是 demo-scale profile-guided optimization，不是生产级系统。
我重点保证 benchmark 方法可信：固定 prompt/seed/shape，区分 warmup 和 measured runs，用 CUDA events 和 profiler trace。
我在推理侧做了 dtype、memory format、compile、scheduler reduction 和 cache 的 ablation。
训练侧我跑了 LoRA fine-tuning，关注 throughput 和 peak memory，不把它包装成高质量模型训练。
```

## 不要说

```text
我精通 diffusion 训练。
我精通 CUDA kernel 优化。
我做过 H200 大规模训练。
我这个优化无损。
我随便开几个 flag 就加速了。
```

---

# Part J：官方资料索引

这些资料用于你理解概念，不需要全文读完。

## Codex

- OpenAI Codex app / web / CLI 官方页面：用于理解 Codex 的工作方式和本地/云端差异。
- OpenAI Codex GitHub README：用于安装和使用 Codex CLI。

## PyTorch / Profiling

- PyTorch profiler tutorial：了解 trace JSON、Perfetto / Chrome trace。
- PyTorch `torch.compile` tutorial：了解 graph capture、graph break、cold-start。
- PyTorch AMP docs：了解 fp16/bf16 mixed precision。
- PyTorch DDP docs：了解数据并行和梯度同步。

## Diffusers

- Diffusers inference optimization docs：了解 `torch.compile`、channels_last、attention、VAE 等优化。
- Diffusers LoRA training docs：了解 LoRA fine-tuning 的官方流程。

## NVIDIA

- Nsight Systems User Guide：了解 CUDA/NVTX timeline。

---

# Part K：一页执行摘要

时间不够时，只按这个顺序做：

```text
1. env_check.py
2. benchmark_pipeline.py：pipe() 端到端 baseline
3. benchmark_manual_sd15.py：拆 text / denoise / scheduler / VAE
4. profile_torch.py：导出 trace JSON，截图
5. run_infer_profile_nsys.sh：导出 nsys 报告，截图
6. run_infer_ablation.sh：fp16、channels_last、compile、prompt cache、scheduler steps
7. summarize_infer.py：生成表
8. README + RESULTS + resume_bullets
9. prepare_lora_dataset.py
10. run_train_lora_baseline.sh
11. run_train_lora_ablation.sh
12. summarize_train.py
```

如果只剩 1 天，放弃训练 demo 深挖，优先把推理 demo 做扎实。这个 JD 点名 profiler，推理 profiler + ablation 比一个跑不稳的 LoRA 训练更有价值。

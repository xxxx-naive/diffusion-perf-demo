# Diffusion 性能 Demo

这个仓库用于两个小而可解释的面试项目：

1. Stable Diffusion 推理性能剖析与加速实验。
2. LoRA 训练吞吐与显存优化实验。

目标是方法正确、解释清楚，而不是追求最高速度。所有 benchmark 数字都必须由脚本生成，并保存到 `results/`。

## 当前范围

这个初始骨架提供以下公共工具：

- 环境信息快照；
- CUDA 计时与 wall-clock 计时；
- CSV/JSON 指标落盘；
- `torch.profiler.record_function` 和 NVTX range 标注；
- 导出 torch.profiler trace，方便用 Perfetto UI 查看。

## 目录结构

```text
diffusion-perf-demo/
  AGENTS.md
  README.md
  README_CN.md
  RESULTS.md
  RESULTS_CN.md
  LEARNING_LOG.md
  requirements.txt
  requirements-train.txt
  .gitignore
  .gitattributes
  scripts/
    ... benchmark、profiling、analysis、dataset preparation 入口脚本
  src/
    diffperf/
      ... timing、environment、metric、NVTX、profiler 公共工具
      infer/
        ... SD1.5 推理 benchmark 实现
  third_party/
    diffusers_examples/
      train_text_to_image_lora_profiled.py
  results/    小型 CSV/JSON/Markdown 指标与少量代表性图片
  data/       本地生成数据集和 latent cache，Git 忽略
  outputs/    本地 checkpoint 和 LoRA 权重，Git 忽略
  traces/     本地 profiler trace 和数据库，Git 忽略
```

## 仓库发布边界

GitHub 仓库只保留源码、脚本、文档和小型可复现实验记录。大型或依赖本机环境的
产物只保留在本地：

- `data/`：生成的 ImageFolder 数据集和 latent cache。
- `outputs/`：LoRA checkpoint 和权重文件。
- `traces/`：torch.profiler、Perfetto、Nsight Systems trace。
- `results/`：保留 CSV/JSON/Markdown 指标和少量代表性图片；忽略冗长日志和批量生成图片。

`RESULTS_CN.md` 中列出的路径仍然是本地复现实验的索引。clone GitHub 仓库后如果
缺少某个 trace 或生成图片，用对应脚本重新生成即可。

## 环境

使用 `AGENTS.md` 要求的 conda 环境：

```bash
conda activate diff2
python -m pip install -r requirements.txt
```

PyTorch 需要安装与机器 CUDA 匹配的版本。为了避免覆盖已有 CUDA 版 PyTorch，`requirements.txt` 中没有固定 PyTorch。

在当前服务器上，NVIDIA driver 报告支持 CUDA 12.8，本次 smoke test 使用：

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

默认 SD1.5 模型路径：

```text
~/.cache/modelscope/hub/models/AI-ModelScope/stable-diffusion-v1-5
```

## 运行环境检查

在仓库根目录运行：

```bash
conda activate diff2
python scripts/env_check.py
```

脚本会打印 Python、PyTorch、CUDA、GPU、依赖包版本和 `nsys` 是否可用。默认也会写入：

```text
results/env/env_check.json
```

常用参数：

```bash
python scripts/env_check.py --help
python scripts/env_check.py --dtype fp16 --resolution 512x512 --batch-size 1 --steps 30
python scripts/env_check.py --no-write
```

## 运行端到端 Pipeline Benchmark

这个 benchmark 使用 `diffusers.StableDiffusionPipeline` 做高层
text-to-image 端到端测试。使用 `--device cuda` 时，脚本会优先选择第一张
可见 A100；如果没有可见 A100，则使用默认 CUDA 设备。

小步数 smoke test：

```bash
conda activate diff2
python src/diffperf/infer/benchmark_pipeline.py \
  --model-id ~/.cache/modelscope/hub/models/AI-ModelScope/stable-diffusion-v1-5 \
  --prompt "a small robot reading a performance profiling report" \
  --height 512 \
  --width 512 \
  --num-inference-steps 5 \
  --guidance-scale 7.5 \
  --batch-size 1 \
  --dtype fp16 \
  --device cuda \
  --warmup-runs 1 \
  --measure-runs 3
```

原始指标会追加写入：

```text
results/infer/raw/pipeline_benchmark.csv
```

生成图片会保存到：

```text
results/infer/images/
```

## 运行手动拆分 SD1.5 分段 Benchmark

这个脚本仍然使用 `diffusers.StableDiffusionPipeline` 加载模型，但推理时手动执行
SD1.5 的主要组件，而不是直接调用 `pipe(prompt)`。它的目标是帮助理解和 profile
主要阶段，不保证完全覆盖 Diffusers pipeline 已实现的所有高级功能。

```bash
conda activate diff2
python src/diffperf/infer/benchmark_manual_sd15.py \
  --model-id ~/.cache/modelscope/hub/models/AI-ModelScope/stable-diffusion-v1-5 \
  --prompt "a sharp detailed studio photo of a small robot reading a performance profiling report" \
  --negative-prompt "blurry, low quality, distorted, noisy, low resolution" \
  --height 512 \
  --width 512 \
  --num-inference-steps 30 \
  --guidance-scale 7.5 \
  --batch-size 1 \
  --dtype fp16 \
  --device cuda \
  --scheduler default \
  --warmup-runs 1 \
  --measure-runs 3
```

prompt embedding 缓存实验：

```bash
python src/diffperf/infer/benchmark_manual_sd15.py \
  --num-inference-steps 30 \
  --dtype fp16 \
  --device cuda \
  --cache-prompt-embeds
```

支持的 scheduler：

```text
default, ddim, euler, dpmpp
```

原始指标会追加写入：

```text
results/infer/raw/manual_sd15_benchmark.csv
```

### 手动推理优化开关

manual benchmark 支持常见推理优化开关。baseline 时保持全部关闭；做 ablation
时每次只改一个选项。

可用开关：

```text
--channels-last
--compile-unet
--compile-vae
--compile-mode reduce-overhead
--disable-safety-checker
--enable-safety-checker
--enable-attention-slicing
--enable-vae-slicing
--attention-backend {default,sdpa,xformers}
```

示例：

```bash
python src/diffperf/infer/benchmark_manual_sd15.py \
  --num-inference-steps 30 \
  --dtype fp16 \
  --device cuda \
  --channels-last

python src/diffperf/infer/benchmark_manual_sd15.py \
  --num-inference-steps 30 \
  --dtype fp16 \
  --device cuda \
  --attention-backend sdpa

python src/diffperf/infer/benchmark_manual_sd15.py \
  --num-inference-steps 30 \
  --dtype fp16 \
  --device cuda \
  --compile-unet
```

`--enable-attention-slicing` 和 `--enable-vae-slicing` 是省显存配置，不默认视为
加速配置。`--attention-backend xformers` 需要可选依赖 `xformers`；如果未安装，
脚本会明确报错。

`torch.compile` 有 cold-start 开销。warmup run 不会写入 measured rows，所以首次
compile 时间会和 steady-state 测量分开。本 demo 在一次 run 内固定 resolution 和
batch size，是为了避免 dynamic shape recompile 干扰。

## 运行推理消融实验

`scripts/run_infer_ablation.py` 用手动 SD1.5 benchmark 做“一次只改一个变量”的
推理消融实验。默认 core suite 包含 8 个 case，150 个 denoising steps，每个 case
2 次 warmup、12 次 measured run。在当前 A100 服务器上，它的规模大约是 10-15
分钟。

先查看将要执行的命令，不占用 GPU：

```bash
conda activate diff2
python scripts/run_infer_ablation.py --suite core --dry-run
```

运行 core suite：

```bash
python scripts/run_infer_ablation.py \
  --suite core \
  --run-id core_20260605_001
```

原始数据会追加写入：

```text
results/infer/raw/manual_sd15_ablation.csv
```

runner 还会把本次实验 manifest 写到：

```text
results/infer/analysis/ablation_manifests/
```

汇总最新一次实验：

```bash
python scripts/analyze_infer_ablation.py \
  --csv-path results/infer/raw/manual_sd15_ablation.csv \
  --run-id latest \
  --sort-by speedup \
  --output-csv results/infer/analysis/manual_sd15_ablation_summary.csv \
  --output-json results/infer/analysis/manual_sd15_ablation_summary.json \
  --output-markdown RESULTS.md
```

`torch.compile` case 不放在默认 core suite 里，因为首次 compile 可能很慢，需要
单独解释 cold-start 与 steady-state：

```bash
python scripts/run_infer_ablation.py \
  --suite compile \
  --run-id compile_YYYYMMDD_001
```

## 运行 Scheduler / Step Reduction 消融

这个实验比较 scheduler 选择和 denoising step 数，不改模型权重。它属于
training-free 的算法层加速实验：减少步数通常能降低延迟，但图片质量没有在本
demo 中自动打分，所以只能说是 quality-latency trade-off。

运行完整网格：

```bash
bash scripts/run_infer_ablation.sh
```

脚本会跑这些 scheduler：

```text
default, ddim, euler, dpmpp
```

每个 scheduler 都会跑：

```text
50, 30, 20, 10 steps
```

每个 config 至少 1 次 warmup 和 3 次 measured run。原始数据会追加写入：

```text
results/infer/raw/scheduler_ablation.csv
```

生成图片会保存到：

```text
results/infer/images/scheduler_ablation/
```

图片文件名包含 `config_id`，例如
`manual_sd15_dpmpp_steps_10_measured_run000_...png`。

汇总表格：

```bash
python scripts/summarize_infer.py \
  --input results/infer/raw/scheduler_ablation.csv \
  --output results/infer/tables/scheduler_summary.md \
  --baseline-config default_steps_50
```

summary 会按 `config_id` 聚合，输出 mean/std latency、mean peak memory、相对
`default_steps_50` 的 speedup，并链接每个 config 的第一张图。`RESULTS.md` 会
自动更新对生成 summary 表的引用。

解释要点：

- scheduler/step reduction 是算法层加速，不是纯系统层优化。
- 少步数是 quality-latency trade-off；本脚本没有实现质量评分，所以不能声称质量保持。
- latency 会随 denoising steps 降低，但不完全线性，因为 text encoder、VAE decode、postprocess 是固定成本。
- scheduler 计算通常不是主耗时，主耗时仍然是每步 denoiser/UNet forward。

## 用 torch.profiler 和 Perfetto UI Profile 消融 Case

`benchmark_manual_sd15.py` 可以选择性地用 `torch.profiler` 包住 measured run。
这个 trace 用来解释瓶颈，不作为最终 latency 数字，因为 profiler 本身会带来额外开销。
建议保持 workload 较小：通常 `warmup-runs=1`、`measure-runs=1`，denoising steps
控制在 10-20。

Profile 代表性配置：

```bash
python scripts/profile_infer_ablation_torch.py \
  --run-id torch_profiler_core_20260605_001 \
  --cases baseline channels_last attention_slicing dpmpp_steps_20 dpmpp_steps_10 \
  --num-inference-steps 10 \
  --warmup-runs 1 \
  --measure-runs 1
```

脚本会为每个 config 写一个 Chrome trace JSON：

```text
traces/infer/torch_profiler/torch_profiler_core_20260605_001/
```

同时生成文本和 CSV 摘要：

```text
results/infer/tables/torch_profiler_summary.md
results/infer/analysis/torch_profiler_summary.csv
```

也可以直接 profile 单次 manual benchmark：

```bash
python src/diffperf/infer/benchmark_manual_sd15.py \
  --model-id ~/.cache/modelscope/hub/models/AI-ModelScope/stable-diffusion-v1-5 \
  --prompt "a sharp detailed studio photo of a small robot reading a performance profiling report" \
  --negative-prompt "blurry, low quality, distorted, noisy, low resolution" \
  --height 512 \
  --width 512 \
  --num-inference-steps 10 \
  --batch-size 1 \
  --dtype fp16 \
  --device cuda \
  --warmup-runs 1 \
  --measure-runs 1 \
  --torch-profiler \
  --torch-profiler-record-shapes \
  --torch-profiler-profile-memory
```

用 Perfetto UI 打开 JSON trace：

1. 下载类似 `traces/infer/torch_profiler/torch_profiler_core_20260605_001/baseline.json` 的 trace。
2. 在本地浏览器打开 `https://ui.perfetto.dev`。
3. 点击 `Open trace file`。
4. 选择 JSON 文件。
5. 搜索 `text_encode`、`denoising_loop`、`unet_forward`、`vae_decode`，或者
   `aten::_flash_attention_forward` 等 PyTorch op。

`torch.profiler` 和 Nsight Systems 的问题视角不同：

- `torch.profiler` 是 PyTorch 视角：op 名、tensor shape、memory event 和
  `record_function` range。
- Nsight Systems 是系统/CUDA timeline 视角：CUDA kernel、CUDA API、cuDNN/cuBLAS、
  OS runtime、GPU idle gap 和 NVTX range。

## 用 Nsight Systems Profile 消融 Case

CSV 消融实验找到值得解释的 case 后，可以用 Nsight Systems profile 代表性配置：

```bash
python scripts/profile_infer_ablation_nsys.py \
  --run-id nsys_core_20260605_001 \
  --cases baseline channels_last attention_slicing \
  --num-inference-steps 30 \
  --warmup-runs 1 \
  --measure-runs 1
```

脚本会把 `.nsys-rep`、`.sqlite` 和 `nsys stats` 文本写到：

```text
traces/infer/nsys/ablation/
```

把 NVTX range summary 解析成 CSV/JSON：

```bash
python scripts/analyze_nsys_nvtx.py \
  --stats-dir traces/infer/nsys/ablation \
  --run-id nsys_core_20260605_001 \
  --output-csv results/infer/analysis/nsys_nvtx_summary.csv \
  --output-json results/infer/analysis/nsys_nvtx_summary.json
```

## 运行 Nsight Systems Profile

`scripts/run_infer_profile_nsys.sh` 使用 Nsight Systems profile 手动 SD1.5
benchmark。它会 trace CUDA、NVTX、cuDNN、cuBLAS 和 OS runtime 事件。manual
benchmark 里已经包含 `text_encode`、`denoising_loop`、`unet_forward`、
`scheduler_step`、`vae_decode`、`postprocess` 等 NVTX range。

当前服务器上的 Nsight Systems 安装在：

```text
/home/xyf25/nsight-systems-2026.3.1
```

profile 脚本会自动把其中的 `target-linux-x64` 和 `host-linux-x64` 加入
`PATH`。如果是在交互式 shell 里手动使用，可以执行：

```bash
export PATH="$HOME/nsight-systems-2026.3.1/target-linux-x64:$HOME/nsight-systems-2026.3.1/host-linux-x64:$PATH"
```

```bash
conda activate diff2
scripts/run_infer_profile_nsys.sh
```

默认使用 10 个 denoising steps，以控制 trace 文件大小。报告会写入：

```text
traces/infer/nsys/sd15_manual.nsys-rep
```

被 profile 的 Python run 也会把原始计时数据追加写入：

```text
results/infer/raw/manual_sd15_nsys.csv
```

可以切换 scheduler 或输出前缀：

```bash
scripts/run_infer_profile_nsys.sh \
  --scheduler dpmpp \
  --output-prefix traces/infer/nsys/sd15_manual_dpmpp
```

用下面命令打开报告：

```bash
nsys-ui traces/infer/nsys/sd15_manual.nsys-rep
```

如果服务器没有 GUI，可以把 `.nsys-rep` 报告下载到本地，用本地 Nsight Systems
桌面 UI 打开。如果 `nsys` 没有安装或不在 `PATH`，脚本会给出明确错误提示。

也可以先在终端里看概要：

```bash
nsys stats traces/infer/nsys/sd15_manual.nsys-rep
```

如果 Nsight Systems 提示 CPU sampling 被禁用，可以检查：

```bash
nsys status --environment
```

## Part B：Crello LoRA 训练

训练/数据准备依赖和推理 demo 分开安装：

```bash
conda activate diff2
python -m pip install -r requirements-train.txt
```

`requirements-train.txt` 固定了 `torchvision==0.26.0+cu128`，避免把已有
`torch==2.11.0+cu128` 环境误升级到不匹配的 CUDA 版本。

从本地 Crello parquet 导出 imagefolder 子集：

```bash
python scripts/probe_crello_dataset.py \
  --dataset-root /data2/xyf25/datasets/crello_full

python scripts/prepare_crello_lora_dataset.py \
  --dataset-root /data2/xyf25/datasets/crello_full \
  --output-root data/crello_lora \
  --manifest-dir results/train/data \
  --preset all \
  --resolution 512 \
  --overwrite
```

导出结果包含 `smoke`、`pilot`、`main` 三档子集，train/validation 数量分别为
32/16、256/64、1024/128，并为每个 split 写 `metadata.jsonl`。

单 A100 smoke：

```bash
bash scripts/run_train_lora_smoke.sh
```

A100-first 消融实验：

```bash
bash scripts/run_train_lora_ablation.sh
python scripts/summarize_train.py \
  --input-dir results/train/raw \
  --output-md results/train/tables/train_summary.md \
  --output-csv results/train/tables/train_summary.csv \
  --baseline-config a100_bf16_bs1_workers4
```

### 什么是 latent？

在 Stable Diffusion 里，模型不是直接在 512x512 RGB 像素上做去噪。VAE encoder
会先把图片压到一个更小的 latent tensor；512x512 图片通常对应 `4x64x64` 的
latent。UNet 的训练目标是在 latent 空间里预测噪声；推理结束后，VAE decoder
再把最终 denoised latent 还原成像素图片。

普通 imagefolder 训练会在训练过程中反复做图片 decode/resize/crop、tokenization
和 VAE encode。latent caching 是先离线算好 VAE latents 和 token ids，训练时直接
读取 `latents.pt` 和 `input_ids.pt`。它主要是吞吐和显存消融：跳过每步 VAE encode，
并且缓存训练进程不再加载 VAE。

运行 latent cache 消融：

```bash
CUDA_VISIBLE_DEVICES=0 STEPS=120 bash scripts/run_train_latent_cache_ablation.sh
```

脚本会在缺少缓存时自动生成：

```text
data/crello_latents/pilot_train_512_bf16_center_mode/
```

为了让消融尽量只改变“是否缓存”这个因素，在线 baseline 和 cache 都使用 VAE latent
`mode`：

```text
a100_bf16_online_mode_bs1_workers4
a100_bf16_latent_cache_mode_bs1_workers4
a100_bf16_latent_cache_mode_bs1_workers0
```

输出文件：

```text
results/train/latent_cache/pilot_train_512_bf16_center_mode_metadata.json
results/train/raw/a100_bf16_online_mode_bs1_workers4.csv
results/train/raw/a100_bf16_latent_cache_mode_bs1_workers4.csv
results/train/raw/a100_bf16_latent_cache_mode_bs1_workers0.csv
results/train/tables/latent_cache_summary.md
results/train/tables/latent_cache_summary.csv
```

如果训练依赖 random crop 或 random flip 做真实数据增强，latent cache 会把这些选择
固定下来。因此这里应视为输入/VAE 侧优化实验，不是质量保持证据。

轻量质量 sanity check：

```bash
bash scripts/run_train_lora_quality.sh
```

该脚本会比较 LoRA 训练前后的 validation denoising loss，并生成固定 prompt 的
base-vs-LoRA 对比图：

```text
results/train/images/lora_comparison_grid.png
```

训练 profiler：

```bash
bash scripts/run_train_profile_torch.sh
bash scripts/run_train_profile_nsys.sh
```

DDP 诊断和 2xA100 DDP 消融：

```bash
python scripts/run_ddp_diagnostics.py --cuda-visible-devices 0,1

python scripts/run_train_lora_ablation.py \
  --steps 120 \
  --cases ddp_2xa100_bf16_bs1_each
```

这台机器上，默认 NCCL 初始化会选择本机 `irdma0`/RoCE 路径并触发 SIGSEGV。
对于单机 DDP，ablation runner 现在会在多进程 case 默认设置
`NCCL_IB_DISABLE=1`。如果后续修好了 IB/RoCE 栈，可以用 `--allow-nccl-ib`
重新测试原始路径。

调查 DataLoader worker 影响：

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/profile_train_input_pipeline.py \
  --train-data-dir data/crello_lora/pilot/train \
  --num-workers 0 4 \
  --warmup-batches 20 \
  --measure-batches 200 \
  --device cuda \
  --move-to-device \
  --output-csv results/train/input_pipeline/dataloader_probe_cuda_raw.csv \
  --summary-json results/train/input_pipeline/dataloader_probe_cuda_summary.json

python scripts/summarize_train_input_timing.py \
  --input results/train/raw/a100_bf16_workers0_timing_probe.csv \
          results/train/raw/a100_bf16_workers4_timing_probe.csv \
  --output-md results/train/tables/input_timing_summary.md \
  --output-csv results/train/tables/input_timing_summary.csv
```

生成 Perfetto 对比 trace：

```bash
CONFIG_ID=a100_bf16_workers0_torch_profile \
DATALOADER_NUM_WORKERS=0 \
TRACE_OUTPUT=traces/train/torch/workers_compare/lora_workers0_trace.json \
bash scripts/run_train_profile_torch.sh

CONFIG_ID=a100_bf16_workers4_torch_profile \
DATALOADER_NUM_WORKERS=4 \
TRACE_OUTPUT=traces/train/torch/workers_compare/lora_workers4_trace.json \
bash scripts/run_train_profile_torch.sh
```

在 `https://ui.perfetto.dev` 里选择 `Open trace file` 打开 JSON。重点看
`dataloader_wait`、`vae_encode`、`text_encode`、`unet_forward`、`backward`、
`optimizer_step` 这些 range。

生成 Nsight Systems 对比 trace：

```bash
CONFIG_ID=a100_bf16_workers0_nsys_profile \
DATALOADER_NUM_WORKERS=0 \
NSYS_OUTPUT=traces/train/nsys/workers_compare/lora_workers0 \
bash scripts/run_train_profile_nsys.sh

CONFIG_ID=a100_bf16_workers4_nsys_profile \
DATALOADER_NUM_WORKERS=4 \
NSYS_OUTPUT=traces/train/nsys/workers_compare/lora_workers4 \
bash scripts/run_train_profile_nsys.sh
```

用 Nsight Systems UI 打开 `.nsys-rep`，或者用 `nsys stats` 在终端看摘要。
这台机器的系统权限会禁用 CPU sampling/context-switch tracing，但 CUDA 和 NVTX
range 仍然可用。

## Benchmark 规则

- measured run 之前先 warmup。
- 区分 cold-start compile time 与 steady-state latency。
- GPU 计时使用 CUDA events 或显式 `torch.cuda.synchronize()`。
- 每次 ablation 只改变一个因素。
- 原始 CSV/JSON 日志保存在 `results/`。
- 只有脚本生成数据后，才把最终表格写入 `RESULTS.md`。

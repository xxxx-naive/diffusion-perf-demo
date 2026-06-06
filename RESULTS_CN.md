# 结果汇总

## 实验环境

环境快照由 `scripts/env_check.py` 生成，保存于
`results/env/env_check.json`。

| 项目 | 值 |
| --- | --- |
| Python | 3.10.20 (`/home/xyf25/miniconda3/envs/diff2/bin/python`) |
| PyTorch | 2.11.0+cu128 |
| Torch CUDA | 12.8 |
| cuDNN | 91900 |
| Diffusers | 0.38.0 |
| Transformers | 5.10.1 |
| Accelerate | 1.13.0 |
| PEFT | 0.19.1 |
| Torchvision | 0.26.0+cu128 |
| Datasets / PyArrow / Pandas | 4.8.5 / 24.0.0 / 2.3.3 |
| xformers | 未安装 |
| 最新训练 env_check 可见 GPU | 通过 `CUDA_VISIBLE_DEVICES=0` 可见 1x NVIDIA A100-SXM4-80GB |
| Benchmark 设备 | `cuda:0` / NVIDIA A100-SXM4-80GB |
| SD1.5 模型 | `~/.cache/modelscope/hub/models/AI-ModelScope/stable-diffusion-v1-5` |

注意：`env_check.json` 是 Nsight Systems 加入 `PATH` 之前记录的。之后
Nsight Systems 安装在 `/home/xyf25/nsight-systems-2026.3.1`，并已用于下面列出的
profile report。

## Benchmark 方法

- 固定 prompt：`a sharp detailed studio photo of a small robot reading a performance profiling report`。
- 固定 negative prompt：`blurry, low quality, distorted, noisy, low resolution`。
- 当前报告里的推理实验固定分辨率和 batch：512x512，batch size 1。
- 手动 SD1.5 benchmark 使用 `StableDiffusionPipeline` 加载组件，但手动执行 text encode、latent prepare、denoising、VAE decode、postprocess。
- warmup run 不写入 measured rows。
- manual benchmark 的阶段计时在 range 前后显式 CUDA synchronize。
- peak memory 来自 `torch.cuda.reset_peak_memory_stats()` 后的 `torch.cuda.max_memory_allocated()`。
- pipeline benchmark 支持 CUDA event timing；manual benchmark CSV 当前记录同步后的 wall/stage timing，所以 manual summary 中 `mean_cuda_event_s` 为空。
- torch.profiler trace 是带 profiler overhead 的解释性 run，不能替代正式 benchmark latency 表。
- 原始 CSV/JSON 保存在 `results/`；profiler report 保存在 `traces/`。

## 推理 Baseline 分段

来源：`results/infer/analysis/manual_sd15_ablation_core_20260605_001_summary.csv`。

工作负载：SD1.5 manual benchmark，512x512，batch size 1，fp16，150 denoising
steps，default scheduler，关闭 safety checker。该 baseline 来自 optimization ablation
的 `core_20260605_001`，包含 2 次 warmup 和 12 次 measured run。

| 指标 | Mean (s) |
| --- | ---: |
| total_latency_s | 4.6376 |
| text_encode_s | 0.0130 |
| prepare_latents_s | 0.0002 |
| denoising_loop_s | 4.4657 |
| unet_forward_total_s | 4.3854 |
| scheduler_step_total_s | 0.0524 |
| vae_decode_s | 0.0391 |
| postprocess_s | 0.1192 |
| peak_memory_gb | 2.6136 |

在这个 baseline 中，UNet forward 约占总 latency 的 94.56%。

## Profiling Traces

- Nsight Systems manual SD1.5 report：`traces/infer/nsys/sd15_manual.nsys-rep`。
- Nsight Systems ablation reports：
  - `traces/infer/nsys/ablation/nsys_core_20260605_001_baseline.nsys-rep`
  - `traces/infer/nsys/ablation/nsys_core_20260605_001_channels_last.nsys-rep`
  - `traces/infer/nsys/ablation/nsys_core_20260605_001_attention_slicing.nsys-rep`
- 解析后的 NVTX summary：`results/infer/analysis/nsys_nvtx_core_20260605_001_summary.csv`。
- 代表性推理配置的 torch.profiler traces：
  - `traces/infer/torch_profiler/torch_profiler_core_20260605_001/baseline.json`
  - `traces/infer/torch_profiler/torch_profiler_core_20260605_001/channels_last.json`
  - `traces/infer/torch_profiler/torch_profiler_core_20260605_001/attention_slicing.json`
  - `traces/infer/torch_profiler/torch_profiler_core_20260605_001/dpmpp_steps_20.json`
  - `traces/infer/torch_profiler/torch_profiler_core_20260605_001/dpmpp_steps_10.json`
- torch.profiler top-op summary：`results/infer/tables/torch_profiler_summary.md`。
- Perfetto UI：把 JSON trace 下载到本地，在 `https://ui.perfetto.dev` 里用 `Open trace file` 打开。
- profiler 截图：TODO，需要从 Perfetto UI 和 `nsys-ui` 或本地 Nsight Systems UI 截图。

30-step Nsight ablation trace 的 NVTX 摘要：

| Case | denoising_loop total (s) | unet_forward total (s) |
| --- | ---: | ---: |
| baseline | 2.7503 | 2.6919 |
| channels_last | 2.9083 | 2.8382 |
| attention_slicing | 4.2710 | 4.0271 |

由 `scripts/profile_infer_ablation_torch.py` 和 `scripts/analyze_torch_profiler.py`
生成的 torch.profiler 代表性 top-op 摘要（`torch_profiler_core_20260605_001`）。
这些 profiler run 每个 config 只有 1 次 measured run，range 时间可能嵌套，不能相加。

| Config | Scheduler | Steps | Top range/op | Calls | self_cuda_ms | 关键次级 op |
| --- | --- | ---: | --- | ---: | ---: | --- |
| baseline | default | 10 | `unet_forward` | 11 | 595.096 | `aten::_flash_attention_forward`，55 calls，26.473 ms |
| channels_last | default | 10 | `unet_forward` | 11 | 541.928 | `vae_decode`，55.119 ms |
| attention_slicing | default | 10 | `unet_forward` | 11 | 967.244 | `aten::_softmax`，220 calls，81.225 ms |
| dpmpp_steps_20 | dpmpp | 20 | `unet_forward` | 20 | 1092.377 | `aten::_flash_attention_forward`，100 calls，48.116 ms |
| dpmpp_steps_10 | dpmpp | 10 | `unet_forward` | 10 | 499.975 | `aten::_flash_attention_forward`，50 calls，24.069 ms |

## 推理优化消融

来源：`results/infer/analysis/manual_sd15_ablation_core_20260605_001_summary.csv`。

工作负载：SD1.5 manual benchmark，512x512，batch size 1，fp16，150 denoising
steps，每个 case 2 次 warmup、12 次 measured run。每个 case 只改变一个变量。

| Case | n | Mean latency (s) | Speedup vs baseline | Mean peak memory (GiB) | UNet mean (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| baseline | 12 | 4.6376 | 1.0000x | 2.6136 | 4.3854 |
| cache_prompt_embeds | 12 | 4.6787 | 0.9912x | 2.6137 | 4.4440 |
| channels_last | 12 | 4.9694 | 0.9332x | 2.4559 | 4.6979 |
| sdpa | 12 | 5.0702 | 0.9147x | 2.6136 | 4.8117 |
| safety_checker_enabled | 12 | 5.1663 | 0.8977x | 3.1811 | 4.8868 |
| vae_slicing | 12 | 5.2845 | 0.8776x | 2.6136 | 5.0287 |
| scheduler_dpmpp | 12 | 5.5056 | 0.8423x | 2.6135 | 5.1999 |
| attention_slicing | 12 | 8.3625 | 0.5546x | 2.6136 | 8.0870 |

## Scheduler / Step Reduction 消融

scheduler / step-reduction summary 由 `scripts/summarize_infer.py` 生成。

- Run id：`scheduler_steps_20260605_001`
- 原始 CSV：`results/infer/raw/scheduler_ablation.csv`
- Markdown 表：`results/infer/tables/scheduler_summary.md`
- CSV 表：`results/infer/tables/scheduler_summary.csv`
- Baseline config：`default_steps_50`

选取部分结果：

| config_id | scheduler | steps | count | mean_latency_s | std_latency_s | median_latency_s | speedup | mean_peak_memory_gb |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| default_steps_50 | default | 50 | 3 | 1.9261 | 0.0036 | 1.9271 | 1.00x | 2.6136 |
| default_steps_10 | default | 10 | 3 | 0.4822 | 0.0312 | 0.4643 | 3.99x | 2.6136 |
| ddim_steps_10 | ddim | 10 | 3 | 0.4727 | 0.0160 | 0.4775 | 4.07x | 2.6134 |
| euler_steps_20 | euler | 20 | 3 | 0.7595 | 0.0196 | 0.7596 | 2.54x | 2.6134 |
| dpmpp_steps_10 | dpmpp | 10 | 3 | 0.4616 | 0.0075 | 0.4594 | 4.17x | 2.6135 |

## LoRA 训练：Crello 子集

数据来源：`/data2/xyf25/datasets/crello_full`。`scripts/probe_crello_dataset.py`
的探测结果保存于 `results/train/data/crello_probe.json`。

| Split | Rows |
| --- | ---: |
| train | 19,479 |
| validation | 1,852 |
| test | 1,971 |

`scripts/prepare_crello_lora_dataset.py` 使用 `preview` 图像导出 512x512
imagefolder，caption 由 `title`、`keywords` 和可见 `text` 拼接。

| 子集 | Train images | Validation images |
| --- | ---: | ---: |
| smoke | 32 | 16 |
| pilot | 256 | 64 |
| main | 1,024 | 128 |

Manifest：`results/train/data/crello_lora_manifest_20260605T131638Z.json`。

## LoRA 训练消融

来源：`scripts/summarize_train.py` 生成的
`results/train/tables/train_summary.md`。

工作负载：SD1.5 UNet attention LoRA，Crello `pilot/train`，512x512，A100。
主消融每个配置 120 个 optimizer steps，统计时排除第一个 optimizer step 作为 warmup。

| config_id | precision | bs | grad_accum | ckpt | workers | world | samples/s | peak_mem_gb | speedup | scaling_eff |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| a100_bf16_bs1_workers4 | bf16 | 1 | 1 | False | 4 | 1 | 6.1392 | 3.0912 | 1.0000 | 1.0000 |
| a100_bf16_bs2_workers4 | bf16 | 2 | 1 | False | 4 | 1 | 11.3482 | 4.1285 | 1.8485 | 1.8485 |
| a100_bf16_bs1_ckpt | bf16 | 1 | 1 | True | 4 | 1 | 3.5341 | 2.4246 | 0.5757 | 0.5757 |
| a100_bf16_bs1_grad_accum4 | bf16 | 1 | 4 | False | 4 | 1 | 6.3966 | 3.0927 | 1.0419 | 1.0419 |
| a100_bf16_bs1_workers0 | bf16 | 1 | 1 | False | 0 | 1 | 6.6147 | 3.0912 | 1.0775 | 1.0775 |
| a100_fp16_bs1_workers4 | fp16 | 1 | 1 | False | 4 | 1 | 5.7610 | 3.1451 | 0.9384 | 0.9384 |
| ddp_2xa100_bf16_bs1_each | bf16 | 1 | 1 | False | 4 | 2 | 10.5696 | 3.0940 | 1.7217 | 0.8608 |

DDP 说明：默认 NCCL 路径选择了 `irdma0`/RoCE，并在最小 all-reduce 诊断中
SIGSEGV。对单机 DDP 设置 `NCCL_IB_DISABLE=1` 后，`scripts/ddp_smoke.py`
通过，并跑通了上表中的 2xA100 LoRA 训练。诊断日志保存在
`results/train/ddp_debug/20260605T145135Z_*`。

Profiler 输出：

- torch.profiler trace：`traces/train/torch/lora_train_trace.json`
- Nsight Systems report：`traces/train/nsys/a100_bf16_lora_train.nsys-rep`

## LoRA 训练：DataLoader Worker Probe

问题：为什么主消融里 `a100_bf16_bs1_workers0` 看起来比
`a100_bf16_bs1_workers4` 更快？

原始 `step_time_s` 在 `gradient_accumulation_steps=1` 时，是取到 batch 之后
才开始计时的，所以它主要测 batch ready 之后的 compute，而不是完整输入管线。
因此我补了 input timing 字段和单独的 DataLoader probe。

只测 DataLoader，并包含 batch 搬到 CUDA：

| config_id | measured batches | mean batch wait (s) | median (s) | batches/s |
| --- | ---: | ---: | ---: | ---: |
| workers0 | 200 | 0.007592 | 0.007400 | 131.7152 |
| workers4 | 200 | 0.003389 | 0.001317 | 295.0963 |

60-step 短训练 timing probe：

| config_id | workers | steps | legacy step_time_s | input_wait_s | end_to_end_s | input_wait_% | samples/s e2e |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| a100_bf16_workers0_timing_probe | 0 | 55 | 0.147269 | 0.010222 | 0.157492 | 6.480626 | 6.368793 |
| a100_bf16_workers4_timing_probe | 4 | 55 | 0.174583 | 0.000625 | 0.175209 | 0.357417 | 5.725278 |

解释：`workers4` 取 batch 更快，因此 `workers0` 并不是因为输入管线更快才胜出。
在这个短 LoRA run 中，`workers4` 降低了 input wait，但 compute/end-to-end step
反而更慢。可能原因包括 CPU 进程调度、worker IPC/background contention，以及短跑
波动。这个结论需要重复实验后才能作为固定调参建议。

产物：

- DataLoader probe summary：`results/train/input_pipeline/dataloader_probe_cuda_summary.json`
- 训练 input timing 表：`results/train/tables/input_timing_summary.md`
- Perfetto traces：`traces/train/torch/workers_compare/lora_workers0_trace.json`、`traces/train/torch/workers_compare/lora_workers4_trace.json`
- Nsight Systems reports：`traces/train/nsys/workers_compare/lora_workers0.nsys-rep`、`traces/train/nsys/workers_compare/lora_workers4.nsys-rep`

## LoRA 训练：Latent Cache 消融

来源：`scripts/summarize_latent_cache_ablation.py` 生成的
`results/train/tables/latent_cache_summary.md`。

缓存：`data/crello_latents/pilot_train_512_bf16_center_mode`，由
`scripts/cache_train_latents.py` 从 Crello `pilot/train` 生成。metadata 记录了
256 个样本、latent shape `[256, 4, 64, 64]`、input ids shape `[256, 77]`、
bf16 encode/cache dtype、center crop，以及 VAE latent `mode`。

工作负载：SD1.5 UNet attention LoRA，Crello `pilot/train`，512x512，A100 bf16，
batch size 1，120 个 optimizer steps。在线 baseline 也使用
`--vae_latent_stat mode`，因此这个对比主要改变的是是否预先缓存 VAE latents。

| config_id | mode | latent stat | workers | steps | step_time_s | e2e_step_s | samples/s | e2e samples/s | speedup | e2e speedup | input_wait_s | peak_mem_gb |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| a100_bf16_latent_cache_mode_bs1_workers0 | latent_cache | mode | 0 | 115 | 0.1651 | 0.1655 | 6.1254 | 6.1106 | 1.0188 | 1.0203 | 0.0004 | 2.9279 |
| a100_bf16_latent_cache_mode_bs1_workers4 | latent_cache | mode | 4 | 115 | 0.1773 | 0.1777 | 5.6930 | 5.6805 | 0.9469 | 0.9485 | 0.0004 | 2.9279 |
| a100_bf16_online_mode_bs1_workers4 | imagefolder | mode | 4 | 115 | 0.1683 | 0.1689 | 6.0121 | 5.9889 | 1.0000 | 1.0000 | 0.0006 | 3.0913 |

解释：latent cache 让训练进程不再加载/运行 VAE，峰值显存从 3.0913 GiB 降到
2.9279 GiB。吞吐这轮不是单向加速：cache+workers0 相对在线 baseline 的 e2e
约为 1.02x，cache+workers4 约为 0.95x。三行的 input wait 都很小，所以这不能
作为通用 DataLoader worker 调参结论。若要把 latent cache 当成明确加速项，需要
重复更长 run。

## LoRA 质量 Sanity Check

来源：`scripts/evaluate_lora_validation_loss.py` 和
`scripts/generate_lora_comparison_grid.py`。

工作负载：Crello `main/train` 400-step LoRA；在 64 张 held-out Crello validation
图上用固定 noise/timestep seed 评估 denoising objective。

| Variant | Validation denoising loss |
| --- | ---: |
| Base SD1.5 | 0.0714834894 |
| 400-step Crello LoRA | 0.0704046744 |

held-out denoising loss 下降约 1.51%。这只是轻量 objective check，不是
FID/CLIP/人工偏好证据。视觉对比图：
`results/train/images/lora_comparison_grid.png`。

## 关键观察

1. UNet denoising 是主耗时。150-step baseline 中，UNet forward 约占总 latency 的 94.56%。
2. prompt embedding cache 能让 measured text encoder 时间变为 0，但对 150-step workload 的总 latency 改善不明显，因为 UNet 主导。
3. `channels_last` 在本轮优化消融里降低了 peak memory（2.6136 GiB 到 2.4559 GiB），但 latency 变慢。
4. attention slicing 在 512x512 batch size 1 下没有降低 peak memory，并且显著增加 latency。
5. torch.profiler 解释了 attention slicing 变慢的原因：trace 里出现大量显式 softmax/bmm 调用，而不是更偏 flash-attention 的路径。
6. scheduler / step reduction 是目前最清晰的速度杠杆：从 `default_steps_50` 降到 10-step config，在本 demo workload 中约有 4x speedup。
7. A100 LoRA 训练中，batch size 2 提升了全局 samples/s；gradient checkpointing 降低了峰值显存，但吞吐下降。
8. 2xA100 单机 DDP 在禁用本机有问题的 NCCL IB/RoCE 路径后达到 10.5696 samples/s，相比单卡 bs1 baseline 为 1.7217x，scaling efficiency 为 0.8608。
9. DataLoader `workers4` 取 batch 更快，但短训练 timing probe 中 compute/end-to-end step 仍比 `workers0` 慢；因此之前的 `workers0` 结果应该描述为当前 workload 下的观察，不是通用建议。
10. latent cache 在 pilot LoRA 设置下降低了约 0.16 GiB 峰值显存，但吞吐结果是混合的，不是明确加速胜出。

## 有效的部分

- 手动 SD1.5 分段 benchmark，并给 text encode、denoising、UNet forward、scheduler step、VAE decode、postprocess 加 range。
- measured latency 和 memory 的原始 CSV 记录。
- 带 NVTX range 的 Nsight Systems report。
- 可以用 Perfetto UI 打开的 torch.profiler JSON traces。
- scheduler / step-reduction 消融，包含生成图片和脚本生成的 summary 表。
- DDP 排障把失败定位到 NCCL IB/RoCE 路径，并记录了可工作的单机 workaround。
- DataLoader worker timing probe 把 input wait 和 compute time 分开记录。
- latent cache 消融把 VAE/image preprocessing 从 LoRA training loop 中拆出去，并生成 raw CSV 与 summary 表。
- `scripts/summarize_infer.py` 支持按 `config_id` 聚合。

## 无效 / Caveats

- 这是 demo-scale benchmark，不是生产规模 benchmark。
- 除非特别说明，质量只靠图片人工查看，没有实现 CLIP score、FID 或人工评分协议。
- step reduction 是 quality-latency trade-off，不是质量保持优化。
- `torch.compile` cold-start 会从 steady-state methodology 中排除，但目前还没有跑专门的 compile ablation。
- `xformers` 未安装，因此没有 benchmark xformers attention。
- manual benchmark 为了分段清晰使用显式 synchronize，绝对 latency 会包含同步开销。
- 默认 NCCL 经过本机 `irdma0`/RoCE 路径仍会失败；当前 DDP 结果使用 `NCCL_IB_DISABLE=1`，不能视为多节点 IB benchmark。
- worker timing probe 目前是短跑单次结果，作为固定调参建议前应该重复实验。
- 当前 latent cache 使用固定 center crop 和 VAE latent `mode`；它是吞吐/显存实验，不是质量保持证据。
- profiler 截图仍是 TODO。

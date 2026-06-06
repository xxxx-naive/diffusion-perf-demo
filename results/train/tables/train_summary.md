# LoRA Training Summary

Baseline config for ratios: `a100_bf16_bs1_workers4`

| config_id | gpu | precision | bs | grad_accum | ckpt | workers | world | step_time_s | it/s | samples/s | peak_mem_gb | speedup | scaling_eff |
| --- | --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| a100_bf16_bs1_ckpt | NVIDIA A100-SXM4-80GB | bf16 | 1 | 1 | True | 4 | 1 | 0.2891 | 3.5341 | 3.5341 | 2.4246 | 0.5757 | 0.5757 |
| a100_bf16_bs1_grad_accum4 | NVIDIA A100-SXM4-80GB | bf16 | 1 | 4 | False | 4 | 1 | 0.6278 | 1.5991 | 6.3966 | 3.0927 | 1.0419 | 1.0419 |
| a100_bf16_bs1_workers0 | NVIDIA A100-SXM4-80GB | bf16 | 1 | 1 | False | 0 | 1 | 0.1519 | 6.6147 | 6.6147 | 3.0912 | 1.0775 | 1.0775 |
| a100_bf16_bs1_workers4 | NVIDIA A100-SXM4-80GB | bf16 | 1 | 1 | False | 4 | 1 | 0.1634 | 6.1392 | 6.1392 | 3.0912 | 1.0000 | 1.0000 |
| a100_bf16_bs2_workers4 | NVIDIA A100-SXM4-80GB | bf16 | 2 | 1 | False | 4 | 1 | 0.1769 | 5.6741 | 11.3482 | 4.1285 | 1.8485 | 1.8485 |
| a100_bf16_calibration_bs1_workers4 | NVIDIA A100-SXM4-80GB | bf16 | 1 | 1 | False | 4 | 1 | 0.1755 | 5.7222 | 5.7222 | 3.0912 | 0.9321 | 0.9321 |
| a100_bf16_profile_nsys | NVIDIA A100-SXM4-80GB | bf16 | 1 | 1 | False | 4 | 1 | 0.2320 | 4.3381 | 4.3381 | 3.0912 | 0.7066 | 0.7066 |
| a100_bf16_profile_torch | NVIDIA A100-SXM4-80GB | bf16 | 1 | 1 | False | 4 | 1 | 0.2023 | 5.0575 | 5.0575 | 3.0912 | 0.8238 | 0.8238 |
| a100_bf16_quality_main | NVIDIA A100-SXM4-80GB | bf16 | 1 | 1 | False | 4 | 1 | 0.1624 | 6.1912 | 6.1912 | 3.0912 | 1.0085 | 1.0085 |
| a100_bf16_smoke_20 | NVIDIA A100-SXM4-80GB | bf16 | 1 | 1 | False | 4 | 1 | 0.1557 | 6.4681 | 6.4681 | 3.0912 | 1.0536 | 1.0536 |
| a100_fp16_bs1_workers4 | NVIDIA A100-SXM4-80GB | fp16 | 1 | 1 | False | 4 | 1 | 0.1750 | 5.7610 | 5.7610 | 3.1451 | 0.9384 | 0.9384 |
| ddp_2xa100_bf16_bs1_each | NVIDIA A100-SXM4-80GB | bf16 | 1 | 1 | False | 4 | 2 | 0.1912 | 5.2848 | 10.5696 | 3.0940 | 1.7217 | 0.8608 |

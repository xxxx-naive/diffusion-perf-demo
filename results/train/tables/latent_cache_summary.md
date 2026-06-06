# Latent Cache Training Summary

Baseline config: `a100_bf16_online_mode_bs1_workers4`

| config_id | mode | latent stat | workers | steps | step_time_s | e2e_step_s | samples/s | e2e samples/s | speedup | e2e speedup | input_wait_s | peak_mem_gb |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| a100_bf16_latent_cache_mode_bs1_workers0 | latent_cache | mode | 0 | 115 | 0.1651 | 0.1655 | 6.1254 | 6.1106 | 1.0188 | 1.0203 | 0.0004 | 2.9279 |
| a100_bf16_latent_cache_mode_bs1_workers4 | latent_cache | mode | 4 | 115 | 0.1773 | 0.1777 | 5.6930 | 5.6805 | 0.9469 | 0.9485 | 0.0004 | 2.9279 |
| a100_bf16_online_mode_bs1_workers4 | imagefolder | mode | 4 | 115 | 0.1683 | 0.1689 | 6.0121 | 5.9889 | 1.0000 | 1.0000 | 0.0006 | 3.0913 |

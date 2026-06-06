# Local Data Directory

This directory is intentionally kept out of Git except for this note.

Use it for generated ImageFolder datasets, latent caches, and other local data
created by scripts such as:

- `scripts/prepare_crello_lora_dataset.py`
- `scripts/cache_train_latents.py`

Do not commit local datasets or cached tensors. Keep reproducible manifests and
small metric files under `results/`.

# Diffusers LoRA Training Scripts

This directory contains the training entrypoint used by Part B of the demo.

- Upstream reference: Hugging Face Diffusers `examples/text_to_image/train_text_to_image_lora.py`
- Target Diffusers version in this repository: `0.38.0`
- Upstream URL: https://raw.githubusercontent.com/huggingface/diffusers/v0.38.0/examples/text_to_image/train_text_to_image_lora.py
- Local adaptation: `train_text_to_image_lora_profiled.py` keeps the same core SD1.5 LoRA objective as the official script, but trims the interface to local imagefolder data and adds CSV metrics plus profiler ranges for this benchmark project.

The local script is not intended to be a new training framework. It is a small,
readable interview demo for measuring throughput, memory, and training stages.

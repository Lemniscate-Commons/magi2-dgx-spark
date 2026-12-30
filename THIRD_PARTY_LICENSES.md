# External Materials, Provenance & License Boundaries

[Apache-2.0](LICENSE) covers **only** the original code authored in this repository and the Apache-2.0 Wan2.2 VAE spatial-partitioning adaptation in `src/magi2_gb10/runtime/stage_c_sp4_decode.py` (with preserved upstream copyright notices in [NOTICE](NOTICE)). No model weights, third-party source trees, prebuilt binaries, private prompts, or example likeness media are bundled or redistributed here. File sizes and SHA-256 digests in [manifest.json](src/magi2_gb10/quant/manifest.json) identify official upstream checkpoint shards for integrity checking only and convey no right to redistribute them.

## 1. SandAI MAGI-2 (Strict Separation Boundary)

The reference upstream checkout is [SandAI-org/MAGI-2 at `7d76568`](https://github.com/SandAI-org/MAGI-2/tree/7d76568cc97cae2c9788b4173a9a31cbf7e2f91c). Review its [MAGI Model Community License Agreement v1.0](https://github.com/SandAI-org/MAGI-2/blob/7d76568cc97cae2c9788b4173a9a31cbf7e2f91c/LICENSE), [NOTICE](https://github.com/SandAI-org/MAGI-2/blob/7d76568cc97cae2c9788b4173a9a31cbf7e2f91c/NOTICE), and [THIRD_PARTY_LICENSES.md](https://github.com/SandAI-org/MAGI-2/blob/7d76568cc97cae2c9788b4173a9a31cbf7e2f91c/THIRD_PARTY_LICENSES.md) before downloading or executing any MAGI materials.

- **Non-commercial use**: Permitted under the upstream agreement for personal, academic, and non-profit research.
- **Commercial use**: Requires a separate written commercial license from SandAI, including internal evaluation by a for-profit organization or hosted inference services.
- **Derivative / quantized checkpoints**: Locally packed NVFP4 / MXFP8 shards (`quant_46/`) generated from SandAI's checkpoints remain derivative materials governed by the MAGI Model Community License Agreement v1.0. This repository ships only runtime orchestration, quantization, and kernel code—never converted weights or MAGI-licensed source files.

### Checkpoint Integrity & Deserialization Security Notice

- `src/magi2_gb10/quant/manifest.json` pins SHA-256 digests for shards 1–40 and `base/audio_latent_stats.safetensors`. **Shard 41** (`base/model-00041-of-00041.safetensors`) is checked structurally by `stage.py` (safetensors header/key match) because no digest for shard 41 is in that subset; verify shard 41 against the official Hugging Face revision separately.
- Upstream `inference/model/ear_vae.py` deserializes `ear_vae/pretrained_weight/ear_vae_44k.pyt` with `torch.load(..., weights_only=False)`. Obtain `ear_vae_44k.pyt` and `vae/Wan2.2_VAE.pth` strictly from trusted official revisions and verify their checksums before executing Stage A or Stage C.

## 2. Separately Obtained Open-Source Components

All software dependencies and auxiliary codecs below are obtained separately by the user under their respective licenses:

| Component | Role & Upstream Source | Verified License |
|---|---|---|
| **SandAI MAGI-2 & TurboVAED** | [DiT](https://huggingface.co/sand-ai/MAGI-2) & [optional decoder](https://huggingface.co/sand-ai/MAGI-2-TurboVAED) | MAGI Model Community License v1.0 |
| **Qwen3.5-27B** | [Qwen/Qwen3.5-27B](https://huggingface.co/Qwen/Qwen3.5-27B), multimodal text encoder | Apache-2.0 (verify model card at downloaded revision) |
| **Wan2.2 VAE** | [Wan-AI/Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) & [Wan-Video/Wan2.2](https://github.com/Wan-Video/Wan2.2) (`vae2_2.py`, Copyright 2024–2025 Alibaba Wan Team Authors; Modifications Copyright 2025–2026 SandAI) | Apache-2.0 |
| **EAR-VAE** | [Eps-Acoustic-Revolution-Lab/EAR_VAE](https://github.com/Eps-Acoustic-Revolution-Lab/EAR_VAE), stereo audio codec | Apache-2.0 |
| **Comfy Kitchen** | [Comfy-Org/comfy-kitchen](https://github.com/Comfy-Org/comfy-kitchen), SM121 MXFP8 / CUDA ops | Apache-2.0 |
| **SageAttention** | [thu-ml/SageAttention](https://github.com/thu-ml/SageAttention), SageAttention team, version 2.2.0, dense interiors of v1.1 steps 2 and 3 | [Apache-2.0](https://github.com/thu-ml/SageAttention/blob/main/LICENSE) |
| **FlashInfer** | [flashinfer-ai/flashinfer](https://github.com/flashinfer-ai/flashinfer), optional grouped FP4 benchmarks | Apache-2.0 |
| **PyTorch & Triton** | [pytorch/pytorch](https://github.com/pytorch/pytorch) & [triton-lang/triton](https://github.com/triton-lang/triton) | BSD-3-Clause / MIT |
| **Transformers & FFmpeg** | [huggingface/transformers](https://github.com/huggingface/transformers) & [FFmpeg](https://ffmpeg.org/) | Apache-2.0 / build-specific LGPL or GPL |
| **RIFE (optional post-process)** | [nihui/rife-ncnn-vulkan](https://github.com/nihui/rife-ncnn-vulkan) & [hzwer/ECCV2022-RIFE](https://github.com/hzwer/ECCV2022-RIFE) (not bundled) | MIT |

Review NVIDIA CUDA and NCCL license terms in your installed driver/runtime environment before redistributing container images.

## 3. Research Acknowledgments & Adaptation Provenance

The v1.1 dense adapter calls the public `sageattn_qk_int8_pv_fp8_cuda` API from a separately installed SageAttention build. The runtime performs its own sign-Hadamard transform, natural-log correction, sink scaling and BF16 audio/text overwrite. The protected sparse kernel was implemented independently in Triton. The v1.0 profile does not import the SageAttention CUDA API. See [NOTICE](NOTICE) for attribution and [LICENSE](LICENSE) for the Apache License 2.0 text.

- **Wan2.2 VAE SP-4 adaptation (`stage_c_sp4_decode.py`)**: Adapts the Apache-2.0 `Decoder3d` temporal-cache forward loop from `Wan2.2` (`vae2_2.py`, Alibaba Wan Team Authors / SandAI Apache-2.0 modifications) and its published 48-channel latent statistics for 4-node spatial halo strip decoding.
- **[Four Over Six](https://arxiv.org/abs/2512.02010)** motivates dual-divisor (`4` vs `6`) NVFP4 block scaling selection in `quant/packing.py`.
- **[LightX2V](https://github.com/ModelTC/LightX2V)** (Apache-2.0) informs multimodal sparse attention and progressive video inference design.
- **DeepSeek mHC** research informs our fused four-stream manifold-constrained hyper-connection Triton kernels in `runtime/p0_kernels.py`.
- **Log-SNR secant residual extrapolation & feedback**: Publicly described at [ai4ai-for-anything.github.io/blog/magi-2](https://ai4ai-for-anything.github.io/blog/magi-2/) (associated with `DAGroup-PKU/RBA-MAGI-2`, which is governed by MAGI Community License v1.0). Our `runtime/snapshot.py`, `runtime/magcache.py`, and `runtime/flow.py` were authored independently from standard mathematical formulas without consulting or copying `RBA-MAGI-2` source code.

# External materials and acknowledgments

[Apache-2.0](LICENSE) covers original contributions in this repository. No model weights, third-party source trees, media or prebuilt kernels are distributed here. File sizes and digests in the [manifest](src/magi2_gb10/quant/manifest.json) identify external checkpoint files. They convey no right to obtain or redistribute them.

## SandAI MAGI-2

The reference checkout is [SandAI-org/MAGI-2 at 7d76568](https://github.com/SandAI-org/MAGI-2/tree/7d76568cc97cae2c9788b4173a9a31cbf7e2f91c). Consult its [MAGI Model Community License Agreement v1.0](https://github.com/SandAI-org/MAGI-2/blob/7d76568cc97cae2c9788b4173a9a31cbf7e2f91c/LICENSE), [NOTICE](https://github.com/SandAI-org/MAGI-2/blob/7d76568cc97cae2c9788b4173a9a31cbf7e2f91c/NOTICE) and [component terms](https://github.com/SandAI-org/MAGI-2/blob/7d76568cc97cae2c9788b4173a9a31cbf7e2f91c/THIRD_PARTY_LICENSES.md) before downloading or using any materials.

SandAI describes permitted non-commercial uses and requires a separate written license for commercial use, including internal evaluation by a for-profit organization and hosted services. Review the acceptable-use annex, restrictions on training other models with MAGI materials or outputs, and derivative and redistribution obligations. Retain applicable notices, identify modifications and comply with the upstream naming and recipient requirements if distributing derivatives. Locally quantized files remain subject to the applicable upstream terms. This summary does not replace the agreement.

## Separately obtained components

| Component | Role and source | Terms to review |
|---|---|---|
| SandAI MAGI-2 and TurboVAED | [DiT](https://huggingface.co/sand-ai/MAGI-2) and [optional decoder](https://huggingface.co/sand-ai/MAGI-2-TurboVAED) | MAGI agreement and individual distribution notices |
| Qwen team | [Qwen3.5-27B](https://huggingface.co/Qwen/Qwen3.5-27B), multimodal conditioning | Model card and license at the downloaded revision |
| Wan team | [Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B), Wan2.2 VAE | Model license and [Wan2.2](https://github.com/Wan-Video/Wan2.2) notices |
| Eps-Acoustic-Revolution-Lab | [EAR-VAE](https://huggingface.co/earlab/EAR_VAE), stereo codec | Weight terms and [implementation](https://github.com/Eps-Acoustic-Revolution-Lab/EAR_VAE) notices |
| [PyTorch](https://github.com/pytorch/pytorch) and [Triton](https://github.com/triton-lang/triton) | Tensor operations and kernel compiler | BSD-style and MIT licenses respectively, with bundled notices |
| [FlashInfer](https://github.com/flashinfer-ai/flashinfer) | Optional grouped NVFP4 GEMM | Apache-2.0 and backend notices |
| [Comfy Kitchen](https://github.com/Comfy-Org/comfy-kitchen) | MXFP8 and parity operations | Installed distribution and CUDA component notices |
| [Transformers](https://github.com/huggingface/transformers), [FFmpeg](https://ffmpeg.org/) | Qwen runtime and media output | Apache-2.0 and the license of the specific FFmpeg build |

Review the license shipped with each dependency, including NVIDIA CUDA and NCCL, before deploying or redistributing an environment.

## Research references

[Four Over Six](https://arxiv.org/abs/2512.02010) motivates the two scaling candidates. [LightX2V](https://github.com/ModelTC/LightX2V) informs progressive video generation and sparse attention experiments. [DeepSeek](https://github.com/deepseek-ai) research on manifold-constrained hyper-connections informs the four-stream kernel roadmap. These references are acknowledgments. No external research implementation or measured speedup is implied by a roadmap entry.

# MAGI-2 on 4× GB10

English · [简体中文](README_zh.md)

[![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB)](pyproject.toml) [![Hardware](https://img.shields.io/badge/GB10-4%20%C3%97%20SM121-467A18)](docs/ARCHITECTURE.md) [![Original code](https://img.shields.io/badge/Original%20code-Apache--2.0-235789)](LICENSE) [![MAGI materials](https://img.shields.io/badge/MAGI%20materials-Community%20v1.0-AC5517)](THIRD_PARTY_LICENSES.md)

Run SandAI’s 482B MAGI-2 video and audio model across four NVIDIA GB10 systems. This project partitions the encoder and expert weights, streams the DiT from local NVMe and forwards traffic across a switchless ConnectX-7 ring. Input media stays on rank 0.

**Start with W4A16 experts, a BF16 split projection and Wan FP32 decoding.** This combination completed a five-second 720p run at 25 fps with 128,334 valid positions and zero additional Stage B swap-out across all four nodes.

> **License boundary.** Apache-2.0 covers original code here. Obtain [SandAI’s code](https://github.com/SandAI-org/MAGI-2) and [weights](https://huggingface.co/sand-ai/MAGI-2) separately. Read the [MAGI Model Community License Agreement v1.0](https://github.com/SandAI-org/MAGI-2/blob/7d76568cc97cae2c9788b4173a9a31cbf7e2f91c/LICENSE) before use. Commercial use of MAGI materials requires a separate written license. No upstream code tree, checkpoints or example media are bundled.

## Measured progression

Historical two-second input at 720 × 1280, 25 fps and 16 denoising steps. The changes reduced load time by **13.3×** and mean step time by **2.52×**. The initial mean covers four ranks and later means use rank 0.

| Configuration | Cold load | Mean step |
|---|---:|---:|
| Initial mapped loader (720p, 2 s, 25 fps) | 298.52 s | 86.12 s |
| Buffered streaming and grouped W4A16 (720p, 2 s, 25 fps) | 63.95 s | 36.67 s |
| O_DIRECT, fused QK and PyTorch grouped GEMM (720p, 2 s, 25 fps) | 22.40 s | 34.12 s |
| 540p baseline (512 × 896, 2 s, 25 fps, W4A16) | 22.98 s | 17.04 s |
| 540p baseline (512 × 896, 5 s, 25 fps, W4A16, shared load) | 0 s (resident) | 53.71 s |

At 540p, a single `O_DIRECT` Stage B load ran 2 s (272.66 s denoise), 5 s (859.50 s denoise, **2.28× faster** than 720p) and a 15 s @ 12.5 fps two-step probe (75.17 s/step, 107.16 GiB peak) back-to-back with **zero new swap-out pages** across all four nodes and **zero allocator growth** across three hot-idle checkpoints (21.30–23.28 GiB available). See [measurements and limitations](docs/BENCHMARKS.md) for full operator breakdowns, quality metrics, decoder comparisons, hot-idle residency numbers and 720p/540p capacity probes.

## Hardware and execution model

```mermaid
flowchart TB
    M["10 GbE · enP7s7 · Gloo / rendezvous"]
    A["Rank 0 · GB10 · NVMe"]
    B["Rank 1 · GB10 · NVMe"]
    C["Rank 2 · GB10 · NVMe"]
    D["Rank 3 · GB10 · NVMe"]
    M -.-> A
    M -.-> B
    M -.-> C
    M -.-> D
    A <-->|200 GbE| B
    B <-->|200 GbE| C
    C <-->|200 GbE| D
    D <-->|200 GbE| A
```

The dotted links carry control traffic. Each solid edge is a physical 200 GbE link. Opposite ranks split payloads across both neighbors. Rank order must follow the cables. Each node has one CUDA device, a unified memory pool and local NVMe. Linux reported 121.63 GiB per node in the historical run.

1. **Encode** with Qwen3.5-27B TP4, release the encoder and save conditioning on rank 0.
2. **Denoise** with EP4 and sequence parallelism. Each rank loads 85.34 GiB of model tensors with the default split.
3. **Decode** on rank 0 with Wan2.2 VAE and EAR-VAE after all DiT workers exit.

[Architecture notes](docs/ARCHITECTURE.md) cover routing, precision layouts, page-aligned I/O, Triton kernels and phase boundaries.

## Quickstart

Use Bash on four Linux aarch64 hosts with compatible CUDA, PyTorch, Triton, Comfy Kitchen, NCCL/RoCE and FFmpeg with H.264/AAC support. The measured setup used Python 3.12, PyTorch 2.13.0, Transformers 5.17.0 and NCCL 2.31.2. Use matching GB10 wheels. The Python installer does not provision drivers or network interfaces.

### 1. Configure each host and obtain external assets

```bash
cp configs/cluster.example.env configs/cluster.env
# Edit configs/cluster.env on each host before continuing.
source scripts/env.sh
bash scripts/setup_upstream.sh --instructions
```

Set the short hostnames and control IPs in physical ring order, a distinct `MAGI2_RANK` from 0 to 3, and the actual HCA names. Reserve TCP ports 29742–29744 or adjust `MASTER_PORT`. Use absolute paths outside this checkout.

| Variable | Contents |
|---|---|
| `MAGI2_UPSTREAM_DIR` | Separate SandAI checkout at `7d76568cc97cae2c9788b4173a9a31cbf7e2f91c` |
| `MAGI2_SOURCE_DIR` | Complete shared or mounted source tree with `base/`, `text_encoder/`, `vae/`, `ear_vae/` and optional `turbo_vae/` |
| `MAGI2_MODEL_DIR` | Local rank files under `ep4_ready/rankN/` and rank-zero codecs |
| `MAGI2_RUN_DIR` | Local receipts, timing JSON, latents and output video |

The instructions command prints separate Git and Hugging Face CLI commands. Review terms first. Use an acquisition shell with `HF_HUB_OFFLINE` unset, then source the environment again for inference. Plan for roughly 1.03 TB of original assets plus about 279 GB for quantization and BF16 splits. Allow at least 120 GB of local staging space per rank plus outputs. Use one writer for each destination.

### 2. Install on each host

```bash
bash scripts/setup_env.sh
source scripts/env.sh
"$MAGI2_PYTHON" scripts/deps.py
"$MAGI2_PYTHON" tests/test_portable.py
```

Set `SYSTEM_SITE_PACKAGES=1` for an image with preinstalled compatible CUDA packages. For a local wheel directory set `PIP_NO_INDEX=1` and `PIP_FIND_LINKS` before setup. Stage B uses private ATen operations. Recheck parity whenever the software stack changes.

### 3. Prepare the source tree once

Run on one host with write access to the shared source. The packer reads the original BF16 files and creates `quant_46/`. Checkpoint downloads must be complete. The supplied digest list covers shards 1–40 and audio statistics. Verify shard 41 and auxiliary models independently against trusted sources. Audit checks all 41 headers and the index.

```bash
(
export CUDA_VISIBLE_DEVICES=""
"$MAGI2_PYTHON" -m magi2_gb10.quant.watcher --self-test
"$MAGI2_PYTHON" -m magi2_gb10.quant.watcher --once
"$MAGI2_PYTHON" scripts/stage_ep4_cluster.py audit
"$MAGI2_PYTHON" scripts/stage_ep4_cluster.py extract-bf16-split
)
```

### 4. Stage and check each rank

Run the following on each host. The staging tool reads mounted files directly. It creates no remote sessions. Start the final communication command on all four hosts together. Confirm NET/IB transport and increasing port counters. Run `bash scripts/run_node.sh "$MAGI2_RANK" verify` on one host with the complete source mounted to inspect layer-02 parity before generating.

```bash
"$MAGI2_PYTHON" scripts/stage_ep4_cluster.py stage --rank "$MAGI2_RANK" --dry-run
"$MAGI2_PYTHON" scripts/stage_ep4_cluster.py stage --rank "$MAGI2_RANK"
bash scripts/run_node.sh "$MAGI2_RANK" cpu
bash scripts/run_node.sh "$MAGI2_RANK" bench
```

### 5. Launch a 540p image-to-audio-video run

Supply your own first frame on rank 0 at `inputs/waterfall-portrait.png`. Launch the same commands from the repository root on all four hosts with one new run ID. A dry run prints the planned commands without touching the GPU. The 540p preset maps to 512 × 896 in portrait and 896 × 512 in landscape.

```bash
bash scripts/run_benchmark_540p.sh --run-id waterfall01 --aspect 9:16 --dry-run
bash scripts/run_benchmark_540p.sh --run-id waterfall01 --aspect 9:16
```

For the 720p landscape example, supply the wide image and use a fresh ID.

```bash
bash scripts/run_benchmark_540p.sh --run-id waterfall02 --aspect 16:9 \
    --config configs/sample_720p_i2av.example.json --image inputs/waterfall-wide.png
```

Read `$MAGI2_RUN_DIR/waterfall01/rank0/output.mp4` and the phase JSON receipts in each rank directory. Check exit codes, swap deltas, NCCL logs and timing records. A missing log leaves transport unverified. Use `--timeout` to change the per-phase limit of 7,200 seconds.

## Precision guide

| Choice | Scope | Advice |
|---|---|---|
| `w4a16` | Four-over-six NVFP4 weights unpacked for BF16 grouped GEMM | Default and fastest in the controlled comparison |
| `flashinfer_hybrid` | A16 for steps 1–2, then A4 video and A16 audio/text | Experimental, 42.74 s per step |
| `flashinfer_w4a4` | FP4 expert activations throughout | Experimental, 41.44 s per step |
| `--split-dtype mxfp8` | Replace the BF16 router input projection | Saves about 1.63 GiB per rank, recheck routing |
| `--video-decoder turbo` | Optional TurboVAED | Faster decode, compare detail using identical latents |

Use `"$MAGI2_PYTHON" -m magi2_gb10.runtime.stage_b_dit_ep4 --help` for Stage B options on a configured cluster. FlashInfer requires the optional `flashinfer` extra and compatible CUDA binaries. Run the ABI probe and parity tests before relying on it. The baseline launcher fixes W4A16 and Wan FP32.

## Tests and next experiments

Run `PYTHONPATH=src python tests/test_portable.py` without model dependencies. With the full environment, the standalone programs in [tests](tests) cover CPU handoffs, four-process Gloo TP/SP, source headers, unpacking, QK packing and grouped kernels. GPU and live-header checks require the corresponding hardware or assets. Keep test outputs local.

The [roadmap](docs/ROADMAP.md) covers progressive resolution, cross-job residency, Blackwell kernels and native 1080p refinement. Proposed gains await measurements.

## Attribution

Original contributions are released under [Apache-2.0](LICENSE). See [NOTICE](NOTICE) and [third-party terms](THIRD_PARTY_LICENSES.md) for SandAI, Qwen3.5, Wan2.2, EAR-VAE, Triton, FlashInfer, LightX2V and DeepSeek. This is an independent integration.

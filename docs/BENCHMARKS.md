# Four-Node Measurements (`magi2-4xgb10` v1.0)

All measurements below were collected on a four-node NVIDIA DGX Spark (GB10, Blackwell SM 12.1, `aarch64`, 121.63 GiB Linux `MemTotal` / node, dual-port 200 GbE switchless ConnectX-7 ring, 10 GbE `enP7s7` control plane, CUDA 13.0, PyTorch `2.13.0+cu130`, Triton `3.7.1`, Comfy Kitchen `0.2.31`, NCCL `2.31.2`). Private prompts, reference portraits, and raw media are excluded; public configs provide sanitized replacement templates.

---

## 1. v1.0 Headline Progression (15 s · 12.5 fps · 16 Steps · 5-Shot Multi-Ref I2AV)

Measured on **30 December 2026** using the identical 5-shot multimodal prompt, 6 reference images + 1 first frame, seed `121`, `189` native frames, `Wan2.2_VAE FP32`, and `EAR-VAE` stereo audio. Stage times report the slowest rank; wall time covers four-rank launch through worker exit (excluding optional local RIFE interpolation and loudness remux).

| Run / Release | Resolution (Tokens) | Cache Skips | Load (s) | Stage A (s) | Stage B (s) | Stage C (s) | **Total Wall** | Resident DiT / Rank | Peak System / Min Free | New Swap-Out |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| v0 Baseline (3-proc, dense) | 540p (`112,725`) | none | — | 121.34 | 1,649.38 | 89.98 | **31m 01s** | 85.34 GiB | 110.54 / 11.09 GiB | 0 |
| Resident v0.9 (replicated dense) | 540p (`112,725`) | `6, 8` | 22.54 | 29.79 | 1,096.45 | 40.05 | **20m 01s** | 85.34 GiB | 110.46 / 11.16 GiB | 0 |
| **v1.0 `unified_resident`** | **540p (`112,725`)** | `6, 8, 10, 12` | **17.99** | **30.26** | **802.15** | **39.27** | **15m 07s (`2.05×`)** | **69.24 GiB** | **92.81 / 28.82 GiB** | **0** |
| **v1.0 `unified_resident`** | **Native 720p (`199,509`)** | `6, 8, 10, 12` | **17.79** | **30.95** | **1,921.04** | **67.70** | **34m 15s** | **69.24 GiB** | **99.92 / 21.70 GiB** | **0** |

### Per-Step Operator Breakdown (Rank 0 CUDA Events, Mean of Active Non-Skipped Steps)

Communication is deducted from parent scopes (`Attention` includes FlashAttention / Sparse Triton; `MoE` includes `split`, routed experts, `merge`, shared, and modality experts).

| Run | Active Steps | Mean Full Step (s) | Attention (ms) | MoE (ms) | MoE / Layer (ms) | Comm (ms) | mHC (ms) | Dense MLP (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 540p Resident v0.9 | 14 | 77.959 | 33,994.50 | 35,887.67 | 996.88 | 4,549.14 | 2,108.61 | 1,012.86 |
| **540p v1.0** | 12 | **65.883** | 35,932.91 | **20,688.11** (`1.735×`) | **574.67** | 5,501.75 | 2,131.12 | 1,056.38 |
| **Native 720p v1.0** | 12 | **157.911** | **104,944.37** (`66.5%`) | **36,982.24** | **1,027.28** | 9,016.56 | 3,738.09 | 1,856.04 |

**Native 720p step-by-step wall times (16 steps)**:
- **Dense steps (`0, 1, 2, 3, 15`)**: `215.00 / 214.82 / 214.38 / 214.49 / 214.51 s` (mean **`214.641 s`**).
- **30% Sparse steps (`4, 5, 7, 9, 11, 13, 14`)**: `117.28 / 117.60 / 117.28 / 117.40 / 117.51 / 117.46 / 117.21 s` (mean **`117.390 s`**).
- **Skipped steps (`6, 8, 10, 12` — Layer 0 + Layer 39 only)**: **`6.35 / 6.35 / 6.36 / 6.35 s`** (mean **`6.353 s`**).

At native 720p (`199,509` tokens: `172,800` video + `652` audio + `1,441` text + `24,616` ref, padded to `199,512`), **attention consumes 66.5% of active step time**, making SM121 low-precision attention the #1 v1.1 optimization target.

---

## 2. Native 720p Stage-by-Stage UMA & Zero-Leak Telemetry

Sampled at `50 ms` intervals across all 4 nodes (`MemTotal - MemAvailable`). All 4 ranks recorded `VmSwap peak = 0` and `0 B` resident growth from Stage B through Stage C:

| Stage | Slowest Rank (s) | Peak PyTorch Alloc (GiB) | Peak System UMA (GiB) | Worst Min Available (GiB) | Post-Stage Idle Alloc (4 Ranks, GiB) | New Swap-Out Pages |
|---|---:|---:|---:|---:|---|---|
| `load` | 17.793 | 69.236 | 81.705 | 39.921 | `69.236 / 69.236 / 69.236 / 69.236` | `[0, 0, 0, 0]` |
| `stage_a` | 30.950 | 72.274 | 88.599 | 33.026 | `69.267 / 69.267 / 69.267 / 69.267` | `[0, 0, 0, 0]` |
| `stage_b` | 1,921.037 | 81.465 | **99.922** | **21.703** | `69.267 / 69.267 / 69.267 / 69.267` | `[0, 0, 0, 0]` |
| `stage_c` | 67.698 | 78.599 | 97.190 | 24.435 | `69.267 / 69.267 / 69.267 / 69.267` | `[0, 0, 0, 0]` |

- **B → C hot-idle delta**: `[0, 0, 0, 0]` bytes across all 4 nodes.
- **FP8 snapshot savings at 720p**: Saved `3.318 / 3.318 / 3.318 / 3.178 GiB` per rank vs holding three full BF16 residual snapshots.
- **CX7 RDMA verification**: `128–136` `NET/IB` channels active on every rank, zero socket fallback.

---

## 3. Component Microbenchmarks & Bit-Exact Proofs

### 3.1 Four-Node Dense Weight Sharding (`FlatShards`)

| Metric | Measurement |
|---|---|
| Shared tensors verified byte-for-byte against source | `964` tensors (`26,099,877,376 B` = `24.307 GiB`) + `72` router tensors (`75,644,928 B`) |
| Bytewise & 2-step forward parity (1 dense + 1 sparse) | **`max_abs = 0.0`**, `byte_identical = true`, identical latent SHA-256 |
| Per-rank owned weights + scratch buffer | `66.898 GiB + 2.338 GiB = 69.236 GiB` (**`-16.104 GiB/rank`** vs `85.339 GiB`) |
| Warm standalone gather median (42 full / 4 skip groups) | `992.35 ms` / `178.91 ms` (`19,574,908,032 B` / rank = **`19.73 GB/s`**, `78.9%` of nominal 200 Gb/s) |
| Live weight gather share of full step (540p / 720p) | `956.73 ms` (`1.45%`) / `998.35 ms` (**`0.63%`**) |

### 3.2 Fused Triton W4A16 MoE (`p0_route_fused.py`, Layer 02 Real Weights)

Median of 4 runs per rank averaged across all 4 nodes (`k32` schedule: `BLOCK_K = 32`, `num_stages = 3`, `indirect = True` in production):

| Padded Tokens | Unfused W4A16 (ms) | Fused Initial (ms) | **Fused `k32` (ms)** | **Speedup** | Min Output Cosine | Top-8 / Prob Exact |
|---:|---:|---:|---:|---:|---:|---|
| `112,728` (1 block) | 865.370 | 476.998 | **433.329** | **`1.997×`** | **`0.999999998`** | `True / True` |
| `199,512` (2 blocks) | 1,585.033 | 856.014 | **783.323** | **`2.023×`** | **`0.999999998`** | `True / True` |

Live Layer-02 sub-phase means (720p full steps): `router 85.74 ms`, `sort 13.30 ms`, `unpack 68.22 ms`, `index 2.22 ms`, `gate_up+SwiGLU7 376.56 ms`, `down 205.01 ms`, `gather 32.78 ms`.

### 3.3 Paired 5-Second MagCache Calibration Gate (540p · 25 fps · `70,478` Tokens)

Shared single load & shared condition bundle; `flat` (0 skips) verified against prior `cal5b`, then 3-skip and 4-skip evaluated against `flat`:

| Variant | Reference | Denoise (s) | PSNR (dB) | PCM Cosine | SFace Delta | Faces Detected | Motion MAD |
|---|---|---:|---:|---:|---:|---:|---:|
| `flat` (0 skips, sharded+fused) | prior `cal5b` | 541.91 | 31.78 | 0.99825 | +0.00672 | 114 / 125 | 3.731 |
| `even3` (3 skips) | `flat` | 457.23 | **38.07** | **0.99564** | +0.00423 | 115 / 125 | 3.730 |
| `even4` (`[6, 8, 10, 12]`) | `flat` | **428.90** | **38.01** | **0.99532** | +0.00197 | 114 / 125 | 3.707 |

*(15-second cross-version 540p control comparing prior 2-skip vs v1.0 4-skip + fused kernels measured `PSNR 20.65 dB`, `PCM cos 0.98933` because both kernels and skip schedules changed simultaneously; isolated cache quality is governed by the paired 5-second gate above.)*

### 3.4 SP-4 `Wan2.2_VAE FP32` Strip Decoder Exactness

| Resolution & Strip Layout | Comparison Reference | Identical RGB Channels | Max Channel / Seam Delta | PSNR |
|---|---|---:|---:|---:|
| 540p 189 frames (`[34, 22, 22, 34]`, halo `±12`) | Single-node FP32 Wan2.2 | `99.6491%` | `1 / 255` (`<= 1 ULP`) | **`72.68 dB`** |
| 720p 2-latent-frame control (`[46, 34, 34, 46]`, halo `±12`) | Single-node FP32 Wan2.2 | `99.5801%` | `1 / 255` (`<= 1 ULP`) | — |

---

## 4. Historical v0 Baselines & Precision Ablations (29 December 2026)

### 4.1 2-Second 720p Load & Step Progression (`51,348` Tokens, 25 fps)

| Revision | Cold Load (s) | Mean Step (s) | MoE (s/step) | Observation |
|---|---:|---:|---:|---|
| Initial mmap loader | 298.52 | 86.12 | 56.88 | Severe Linux page-cache pressure |
| Buffered streaming + Triton grouped W4A16 | 63.95 | 36.67 | 17.06 | 5 swap-out pages |
| `O_DIRECT` + fused QK + PyTorch grouped W4A16 | **22.40** (`13.3×`) | **34.12** (`2.52×`) | 16.48 | 0 Stage B swap-out pages |

### 4.2 Expert Precision A/B (Why W4A16 Beat W4A4 on SM121)

Matched 2-second 720p input, seed `121`, `Wan2.2_VAE FP32`:

| Expert Execution | Step (s) | MoE (s) | Peak System (GiB) | PSNR vs W4A16 (dB) | SSIM | PCM Cosine |
|---|---:|---:|---:|---:|---:|---:|
| **W4A16 (Default)** | **36.67** | **17.06** | **103.61** | Reference | Reference | Reference |
| FlashInfer Hybrid (A16 + A4) | 42.74 | 23.02 | 103.96 | 25.74 | 0.843 | 0.99386 |
| FlashInfer W4A4 | 41.44 | 21.96 | 103.70 | 23.49 | 0.776 | 0.98711 |

On GB10 (`273 GB/s` UMA), dynamic activation quantization and padding overhead made W4A4 both slower and significantly noisier (`23.49 dB`) than W4A16.

### 4.3 Layer-02 Quantization Parity & CX7 Transport

- **Layer-02 NVFP4 W4A16 + MXFP8 dense vs original BF16** (`500/512` valid positions): **`cos = 0.982728`**, **`SNR = 14.64 dB`**, router top-8 overlap **`95.61%`**.
- **FlashAttention vs FP32 reference**: `cos = 0.999999`, `SNR = 57.81 dB`, max absolute LSE error `6.68 × 10⁻⁶`.
- **Switchless CX7 ring** (`64 MiB` bidirectional median of 8): `17.92–22.51 GB/s` adjacent per direction, `10.95–11.00 GB/s` diagonal across two hops (`136` `NET/IB` channels).
- **Decoder isolation (2 s 720p, 49 native frames)**: `TurboVAED BF16` `9.19 s` (`12.12 GiB`) vs `TurboVAED FP32` `12.63 s` (`20.73 GiB`) vs `Wan2.2_VAE FP32` `40.52 s` (`22.53 GiB`; higher regional sharpness across all three tested crops: `+16.7% / +68.8% / +54.0%`).
- **540p v0 3-workload single-load baseline (25 fps / 12.5 fps probe)**:
  - 2 s (`27,844` tok): `17.04 s/step` (`272.66 s` denoise, `102.94 GiB` peak, `0` swap).
  - 5 s (`70,478` tok): `53.71 s/step` (`859.50 s` denoise, `105.74 GiB` peak, `0` swap).
  - 15 s 2-step probe (`91,129` tok): `75.17 s/step` (`107.16 GiB` peak, `0` swap), hot-idle `85.871 GiB` steady across 3 sequential jobs (`0 B` leak).

---

## 5. Verification Boundaries

- **Local CI vs Live Cluster**: Portable unit tests (`tests/test_portable.py`) verify module AST imports, safetensors headers, shard staging, `FlatShards` / SP-4 geometry math, and `--dry-run` CLI contracts on CPU-only hosts without PyTorch or CUDA. All GPU/distributed numbers above were collected directly on the 4× GB10 cluster.
- **No End-to-End Lossless Claim**: Bit-exactness applies specifically to `FlatShards`, streaming Qwen, and `≤ 1 ULP` SP-4 decoding; see [docs/ERROR_BUDGET.md](ERROR_BUDGET.md) for the exact tiering of every component.
- **No 1080p or 15 s @ 25 fps Result**: Sequences above `200k` tokens have not yet been validated end-to-end.

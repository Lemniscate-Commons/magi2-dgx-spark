# MAGI-2 on NVIDIA DGX Spark (`magi2-dgx-spark` v1.5.0)

English · [简体中文](README_zh.md)

**v1.5.0** keeps the bit-exact v1.4.1 numerical engine (no solver, routing, kernel, or CX7 topology changes) and adds production workflow and public verification tooling:
[conditioning reuse](docs/STAGE_A_CACHE.md), [reversible shots](docs/HARD_CUTS.md),
[30-second delivery and Chinese prompts](docs/EXACT_DELIVERY.md), and
[preview, cancellation and pack recovery](docs/DIRECTOR.md).

Use [public receipt collection](docs/ARCHITECTURE.md#public-receipts) for single
requests and queues. The launcher records per-rank exits. `magi2-collect`
assembles the evidence and `--issue` verifies it. Choose `--audio-policy`
explicitly before editing. The [Lantern Alley](configs/public/zh_lantern_alley_540p5.json)
example provides a second Chinese prompt with its own sound design.

[![CI](https://github.com/Lemniscate-Commons/magi2-dgx-spark/actions/workflows/ci.yml/badge.svg)](https://github.com/Lemniscate-Commons/magi2-dgx-spark/actions/workflows/ci.yml) [![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB)](pyproject.toml) [![Hardware](https://img.shields.io/badge/DGX%20Spark-GB10%20SM121-467A18)](docs/ARCHITECTURE.md) [![Repo code](https://img.shields.io/badge/Repo%20code-Apache--2.0-235789)](LICENSE) [![MAGI materials](https://img.shields.io/badge/MAGI%20materials-Community%20v1.0-AC5517)](THIRD_PARTY_LICENSES.md)

The performance and residency figures in this introduction come from v1.4.0. Run SandAI’s **482B** (`~27B` active, 40-layer, `64 Q / 8 KV` GQA, `16 MoE heads × 256 experts top-8`) **MAGI-2** joint video+audio DiT at **native 720p (`720 × 1280`) and 540p (`512 × 896`) for 15-second multi-shot clips** across four NVIDIA DGX Spark (GB10, Blackwell SM 12.1, 128 GB UMA) nodes wired in a switchless 200 GbE ConnectX-7 ring—with **one single-process resident load (`69.24 GiB/rank`), zero new swap-out pages, zero memory leak, and receipt-backed measurements (`26m 12.56s` Quality / `19m 56.90s` Draft at 720p 15 s 7-ref)**.

> **Strict License Boundary.** [Apache-2.0](LICENSE) applies **only** to the original code authored in this repository and the Apache-2.0 Wan2.2 VAE spatial adaptation in `stage_c_sp4_decode.py` (with preserved upstream notices in [NOTICE](NOTICE)). Obtain [SandAI’s code](https://github.com/SandAI-org/MAGI-2) (`7d76568`) and [weights](https://huggingface.co/sand-ai/MAGI-2) separately under the [MAGI Model Community License Agreement v1.0](https://github.com/SandAI-org/MAGI-2/blob/7d76568cc97cae2c9788b4173a9a31cbf7e2f91c/LICENSE). Commercial use of MAGI materials (including internal evaluation by for-profit organizations) requires a separate written license from SandAI. No MAGI-licensed source files, weights, quantized shards, or private media are bundled here. See [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).

## Choose a Preset (`v1.5.0`)

`v1.4.0` separates the engine stack (`--profile v1.4`, default) from the sampling schedule (`--preset quality|draft`, default `quality`). Both presets enable three **bit-identical** systems upgrades—async **BF16 Local-Q** (`runtime/local_q.py`), **peer-major QK/gate Ulysses layout** (`qk96.py` / `cx7_ring.py`), and **P1-05 lazy INT8 MoE scratch allocation** (`int8_moe.py`, `-304 MiB` peak/call)—while retaining `30%` Path 1A sparse attention, protected SM121 INT8 MoE (`<= 200,000` padded tokens on both presets), mixed BF16-conv SP-4 VAE, and lockstep UMA hygiene.

| Preset | CLI | Solver / Steps / Layers | 720p 15s 7-Ref | 720p 15s T2V | 540p 15s T2V | Best For & Honest Trade-Offs |
|---|---|---|---:|---:|---:|---|
| **`quality`** *(default)* | `--profile v1.4 --preset quality` | Paired Euler · 16 steps (`13` full + `3` cache skips, **526** layers) | **26m 12.56s** | **21m 03.58s** | **8m 20.21s** | **Final production.** Bit-identical (`0`-bit latent/video/audio diff) to `v1.3-rc` across all 4 tested workloads while running `-14.7 s` to `-28.5 s` faster (`-79.2 s` faster than `v1.2.0`). |
| **`draft`** *(opt-in)* | `--profile v1.4 --preset draft` | Paired UniPC2 · 10 steps (`0` skips, **400** layers) | **19m 56.90s** (`-23.9%`) | **16m 04.99s** (`-23.6%`) | **6m 23.90s** (`-23.3%`) | **Rapid previews & T2V ideation.** **Outside the `0.025` per-look small-face identity gate on 3/4 looks** (`-0.0456 / -0.0462 / -0.0268`; 540p Chrome `-0.0832`), warmer/darker audio after `-14 LUFS` matching (`-1.61` to `-1.69 dB` at `>= 4 kHz`, `0 ms` lag), and **produces a different take from the same seed** (not a lossless fast-render of Quality). |

- **Timing convention**: Every headline time is **warm `A + B + C`** summing the slowest rank of each stage (excluding one-time `~17.3 s` cold weight load, process exit, and optional post-processing).
- **Clean-commit verification (`ba53376`)**: All 15 `v1.4.0` seal runs completed with `0` new swap-out pages, `0 B` resident growth across multi-job queues, `100%` finite 4-rank consensus, exact `526 / 400` layer dispatch counts, and **`8/8` cryptographic 0-bit-diff parity** against historical `v1.3-rc` and Wave 1–3 baselines. Clean-commit `gates.py receipt` passed on the flagship 720p 15 s 7-ref Quality run.
- **Reproducibility check (540p 5 s T2V, `seed=121`, `30,986` valid tokens)**: On the pinned stack, `quality` runs in `3m 01.44s` (`latents_sha256: 8249edb0...b3a7d7`, `output_sha256: 21ee684d...0b862`) and `draft` runs in `2m 16.63s` (`latents_sha256: 6833540d...363a0f`, `output_sha256: 1554a9ec...2b8a6`).
- **Profile & override guardrails**: Historical `--profile v1.3`, `v1.2`, `v1.1`, and `v1.0` remain intact. Under `--profile v1.4`, named presets (`quality`, `draft`) reject silent `--steps` / `--solver` / `--step-schedule` overrides; pass `--preset custom` (plus `--allow-uncalibrated` for uncalibrated schedules) for expert ablations such as experimental `UniPC2-12` (`--preset custom --solver unipc2 --steps 12`) or equal-NFE `Euler-10`. `UniPC2` always hard-rejects `--cache-steps`.

## v1.4.0 · Measured Clean-Commit Benchmarks (`ba53376`)

All rows below are **measured** on the clean `v1.4.0` code commit (`ba53376`, `185.63 min` across 5 GPU sessions / `186.62 min` including post-processing, `0` new swap-out, `0 B` resident growth, `116.2–116.6 GiB` idle `MemAvailable` post-run). 7-ref rows use private inputs (not bundled; token counts and receipts only).

| Workload (15 s · 12.5 fps · `seed=121`) | Valid / Padded Tokens | `v1.4.0 quality` Warm (A / B / C s) | `v1.4.0 draft` Warm (A / B / C s) | Draft vs Quality |
|---|---:|---:|---:|---:|
| **720p 7-ref five-look** *(private)* | `199,509 / 199,512` | **26m 12.56s** (`29.2 / 1493.7 / 49.7`) | **19m 56.90s** (`30.7 / 1116.5 / 49.7`) | **-23.89%** (`1.314×`) |
| **720p text only · Tokyo Rain** *(public)* | `173,839 / 173,840` | **21m 03.58s** (`10.3 / 1204.0 / 49.3`) | **16m 04.99s** (`10.3 / 903.1 / 51.6`) | **-23.63%** (`1.309×`) |
| **720p text only · Clockwork Forge** *(public, non-human)* | `173,787 / 173,788` | **21m 05.53s** (`10.3 / 1205.5 / 49.8`) | **16m 01.15s** (`10.2 / 901.5 / 49.5`) | **-24.05%** (`1.317×`) |
| **540p 7-ref five-look** *(private)* | `112,725 / 112,728` | **11m 48.48s** (`28.0 / 651.3 / 29.1`) | **9m 06.06s** (`29.6 / 487.3 / 29.2`) | **-22.93%** (`1.297×`) |
| **540p text only · Tokyo Rain** *(public)* | `87,055 / 87,056` | **8m 20.21s** (`10.4 / 461.3 / 28.5`) | **6m 23.90s** (`10.1 / 345.0 / 28.9`) | **-23.25%** (`1.303×`) |

- **Equal-NFE control (`400` layers each, `dense_steps=[0,1,9]`, `0` skips)**: On `540p 15 s 7-ref`, `draft` (`UniPC2-10`, `9m 06.06s`) outperforms `Euler-10` (`9m 04.80s`) against `quality` on PSNR (`18.93` vs `18.53 dB`), raw PCM cosine (`0.9751` vs `0.9552`), and onset F1 (`0.8696` vs `0.8090`), holding Look-4 framing where `Euler-10` drifts. On `540p 15 s` text-only Tokyo Rain, both tie visually (`21.40` vs `21.37 dB`), with `Euler-10` retaining local wins (higher raw PCM cosine `0.9870` and opposite bright/cool spectral tilt). Most of `draft`'s `~23–24%` speedup comes from executing `400` vs `526` transformer layers (`-23.95%`). See [benchmarks](docs/BENCHMARKS.md) and [error budget](docs/ERROR_BUDGET.md) for full details and rejected experiments (`Grow K=2`, `18% V-aware`, `EP overlap`, `flat prefetch`).

## v1.3.0 · Protected SM121 INT8 MoE, Mixed BF16-Conv SP-4 VAE & Lockstep UMA Hygiene

`v1.3.0` promotes three verified systems upgrades onto the `v1.2.0` resident architecture without altering the attention schedule or weight residency (`69.24 GiB/rank`, one load per queue, `0 B` live growth, `0` new swap-out pages across all four nodes):

1. **Protected SM121 Native INT8 Routed MoE (`runtime/int8_moe.py`)**: On interior steps (`2..steps-2`), routed `gate_up` runs row/channel INT8 and `down` runs `K64` absmax INT8 lowering directly to native SM121 **`IMMA.16832.S8.S8.SAT`** tensor-core instructions (`SwiGLU7` clamped in FP32). Steps `0`, `1`, and `steps-1` stay in exact W4A16. Enforces an explicit pre-Stage-B **`200,000` padded-token cap** (`validate_int8_moe_tokens`); pass `--profile v1.2` or `--moe-precision w4a16` for longer sequences up to `262,144` valid tokens.
2. **Mixed BF16-Conv / FP32-Norm SP-4 `Wan2.2_VAE` (`runtime/stage_c_sp4_decode.py`, `--vae-dtype bf16_conv`)**: Casts `Conv2d`/`Conv3d` layers to BF16 while preserving residual paths, temporal `feat_cache`, global attention, `RMSNorm`, and SP-4 strip assembly in FP32, and hoists per-latent finite checks into one host sync (`PSNR = 55.08 dB` on identical 189-frame 720p latents vs FP32, cutting Stage C video decode from `62.84 s → 43.51 s` at 720p and `35.52 s → 24.44 s` at 540p).
3. **3-Phase Lockstep UMA Hygiene**: Synchronizes allocator trims after Stage A, Stage B, and Stage C, adds a cluster-wide `global_low_memfree` guard (`min MemFree < 8 GiB` and `max allocator slack > 2 GiB`), tracks `min_free` independently of `MemAvailable` in `telemetry.py`, and applies `fdatasync` + `POSIX_FADV_DONTNEED` to rank-0 written artifacts.

All warm measurements below come from the byte-equivalent `v1.3-rc` candidate on four GB10 nodes (16 steps, 15 s request / 189 native frames @ 12.5 fps, seed `121`, zero new swap-out, zero thermal throttling). Clean-tag post-release smoke receipts will be appended separately.

| Workload (15 s · 12.5 fps · 16 steps) | Valid Tokens | v1.2.0 Warm | **v1.3-rc Warm** | Saved | Stage A / B / C (s) |
|---|---:|---:|---:|---:|---|
| **540p text only** | 87,055 | 9m 11.65s | **8m 34.90s** | **-36.75 s (-6.66%)** | `11.29 / 474.36 / 29.25` |
| **540p 2-ref portrait** | 95,435 | 10m 19.63s | **9m 40.70s** | **-38.94 s (-6.28%)** | `22.85 / 528.79 / 29.06` |
| **540p 7-ref five-look** | 112,725 | 12m 42.75s | **12m 04.23s** | **-38.52 s (-5.05%)** | `28.57 / 666.32 / 29.34` |
| **720p 7-ref five-look** | 199,509 | 27m 31.78s | **26m 41.02s** | **-50.76 s (-3.07%)** | `29.65 / 1,522.21 / 49.17` |

- **720p paired quality vs `v1.2.0`**: Fixed 4-look small-face median `0.6481 → 0.6521` (`+0.0040`), zero cut-frame drift, raw PCM cosine `0.99695`, onset F1 `0.99237`, same-latent mixed-VAE vs FP32 `55.08 dB` (`MAE 0.197/255`).
- **Profile fallback**: Default is `--profile v1.4` (`--moe-precision int8 --vae-dtype bf16_conv`). Pass `--profile v1.2` for W4A16 MoE + FP32 VAE, `--profile v1.1` for C1 + dense BF16 final step, or `--profile v1.0` for original BF16 attention. See [benchmarks](docs/BENCHMARKS.md) and [error budget](docs/ERROR_BUDGET.md) for per-shot details and caveats.

## v1.2.0 · Warm generation on four GB10 nodes

The headline time adds the slowest rank in each of encoding, denoising and decoding with mux. Startup, weight loading, exit, file transfer and optional post-processing are separate. These native 12.5 fps measurements use 16 steps and a 15 s request (189 frames or 15.12 s).

| Workload | Warm A + B + C | Seconds |
|---|---:|---:|
| 540p text only | **9m 18s** | 557.85 |
| 720p text only | **22m 47s** | 1,367.33 |
| 720p first frame and six reference groups | **27m 44s** | 1,664.12 |
| Same 720p input after the driver update, before cooling adjustment | **27m 52s** | 1,672.46 |
| Same 720p input after cooling and allocator changes | **27m 32s** | 1,651.78 |

On the clean v1.2.0 code checkout (`df980f84db`), the guided job took 30.74 s for A, 1,552.35 s for B and 68.69 s for C. Minimum available memory was 21.12 GiB. The fourth node peaked at 76 °C with no recorded thermal throttling. Both cooling and software changed, so this pair cannot isolate their individual effects. A 65-frame 540p text-only smoke test followed in the same workers in 204.94 s, with unchanged weight addresses, 0 B of live allocation growth and zero new swap-out on all four hosts.

Before the cooling change, the two 720p jobs after the update ran in one session, reference first, with **50m 40s** of warm work, one weight load and **0 B** growth in live CUDA allocations on all ranks. Driver 580.178.04 and 580.196.11 produced identical latents, RGB and PCM on this one fixed reference input. The slowest node previously reached 87 °C. Hardware, prompt length, cooling and cache state matter. The text-only cases have fewer tokens and no identity anchor.

The default uses the IEEE router (tile 8), Path 1A sparse attention at 30% with two leading identity references protected where available, and potential cache reuse at steps 6, 8 and 10. Steps 0 and 1 use BF16. Steps 2, 3 and 15 use SageAttention in the middle 36 layers. Choose `--profile v1.1` for C1 and a full BF16 last step or `--profile v1.0` for the original BF16 attention path. See [benchmarks](docs/BENCHMARKS.md) for the scope and limits of the quality checks.

## v1.1.0 Release

On four GB10 nodes the five-look 720p benchmark took **30m 46s** (1,845.60 s), down **10.2%** from 34m 15s. The busiest node reached 99.24 GiB of system memory. All four reported zero new swap-out pages and zero bytes of growth in live CUDA allocations between the idle samples after denoising and decoding. These figures come from the measured integration run. Release-tree smoke tests use shorter inputs. Interpolation and loudness processing are separate.

The v1.1 profile protects the first two image references as identity portraits. Put those images first in the request. If the references have a different role, choose `--no-protect-id-refs`. Steps 0, 1 and 15 stay dense BF16. At steps 2 and 3, SageAttention 2.2.0 runs the middle 36 layers. Other active steps use 30% protected sparse attention with INT8 QK and BF16 PV. Only steps 6, 8 and 10 may reuse the cache.

**Review status** — Full-speed blind A/B review completed (minor small-face consistency edge remains on `v1.0`, overall perceptual difference is small). Known look-level notes: the Chrome mirror can cover the eyes and the Magenta turn can sweep hair across the face. See the [paired measurements](docs/BENCHMARKS.md) and [quality limits](docs/ERROR_BUDGET.md). Use `--profile v1.0` for the original BF16 attention, router schedule and four cache positions without SageAttention.

## v1.0 Headline Measurements (4× GB10 · 15 s @ 12.5 fps · 16 Steps)

The first row is the original three-process phase-separated v0 baseline; the remaining three rows execute **Stage A + Stage B + Stage C inside one persistent four-rank process** (identical 5-shot multimodal prompt, 6 reference images, seed 121, 189 native frames, Wan2.2 VAE FP32, zero new swap-out pages across all 4 nodes):

| Run / Configuration | Valid Tokens | Cache Skips | Load | Stage A (Qwen) | Stage B (DiT) | Stage C (VAE) | **Total Wall** | Resident DiT / Rank | Worst Peak / Min Free | New Swap-Out |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 540p v0 baseline (3-proc) | 112,725 | none | — | 121.34 s | 1,649.38 s | 89.98 s | **31m 01s** | 85.34 GiB | 110.54 / 11.09 GiB | 0 |
| 540p resident (replicated dense) | 112,725 | `6, 8` | 22.54 s | 29.79 s | 1,096.45 s | 40.05 s | **20m 01s** | 85.34 GiB | 110.46 / 11.16 GiB | 0 |
| **540p v1.0 (`unified_resident`)** | 112,725 | `6, 8, 10, 12` | 17.99 s | 30.26 s | **802.15 s** | 39.27 s | **15m 07s (`2.05×`)** | **69.24 GiB** | **92.81 / 28.82 GiB** | **0** |
| **Native 720p v1.0 (`unified_resident`)** | **199,509** | `6, 8, 10, 12` | **17.79 s** | **30.95 s** | **1,921.04 s** | **67.70 s** | **34m 15s** | **69.24 GiB** | **99.92 / 21.70 GiB** | **0** |

### Six Core v1.0 Engineering Pillars

1. **4-Node Bit-Exact Dense Weight Sharding (`FlatShards`, `--shard-dense`)**: Shards `24.31 GiB` of replicated dense weights (`964` tensors across `pre`, layers `0–39`, `post`) across 4 nodes via synchronous 200 GbE CX7 `all_gather_into_tensor` (`998 ms/step` = **`0.63%`** of a 720p step; `19.57 GB/rank` transferred in `992.35 ms` warm median = **`19.73 GB/s`**, `78.9%` of nominal 200 Gb/s). Drops resident DiT from **`85.34 → 69.24 GiB/rank` (`-16.10 GiB/rank`)** while keeping boundary layers `0, 1, 38, 39` and all 36 `split_linear` projections in **original lossless BF16** (`max_abs = 0.0` byte-exact & forward-exact).
2. **Mathematically Equivalent Fused Triton W4A16 MoE (`p0_route_fused.py`)**: Single-pass NVFP4 expert unpack + fused `gate_up + SwiGLU7` + direct-write `down` (`2.02×` single-layer routed speedup at `199,512` tokens, **`cos = 0.999999998`** vs unfused W4A16; `1.73×` end-to-end MoE speedup at 540p: `35.89 → 20.69 s/step`).
3. **Same-Process 2-Layer Streaming BF16 Qwen3.5-27B TP-4 (`streaming_qwen_tp4.py`)**: Streams 2 layers at a time via zero-mmap `preadv` + `POSIX_FADV_DONTNEED` + encoder-only Wan2.2 VAE (`0.41 GiB`) while the DiT stays resident (`121.34 → 30.26–30.95 s`, **`4.0×`**, **`max_abs = 0.0`** bit-exact parity).
4. **Multimodal-Protected Branchless SM121 Sparse Triton Attention (`sparse_attn_sm121.py`)**: `30%` block-sparse KV selection with exact mandatory protection for Audio/Text queries (`100%` dense BF16), first-frame I2V anchor, `[t-1, t+1]` local window, reference spans, and native learnable per-head attention sinks (`sigmoid(lse - sinks)`).
5. **FP8 Log-SNR Secant `MagCache` (`magcache.py`, `snapshot.py`, `flow.py`)**: Rank-synchronous Layer-0 probe gating (`max(rel, video_err, audio_err) <= thresh`), isolated skips only (`max_consec = 1`), protected early/late steps `[0, 1, 2, 3, 14, 15]`, FP8 block-scaled residual snapshots (`-3.32 GiB` saved at 720p), and modality-split Log-SNR extrapolation (`PSNR = 38.01 dB`, `PCM cos = 0.9953` on paired 5 s gate).
6. **Same-Process 4-Node SP-4 `Wan2.2_VAE FP32` Strip Decoder (`stage_c_sp4_decode.py`)**: Replicates coarse `conv1 → middle (global attn) → upsamples[0]`, then splits the longer spatial axis into 4 load-balanced strips with exact `±12`-row receptive-field halos and streams `uint8` chunks to rank 0 (`89.98 → 39.27 s` at 540p / `67.70 s` at 720p, **`PSNR = 72.68 dB`**, `100% <= 1 ULP`, `0` seams, `0 B` resident leak).

> **Equivalence Precision Note.** Do not treat the entire pipeline as end-to-end lossless: dense sharding, streaming Qwen, and SP-4 decoding are bit-exact / `≤ 1 ULP`, and fused W4A16 is equivalent to unfused NVFP4 W4A16 (Layer-02 NVFP4 W4A16 + MXFP8 vs BF16 measures `cos = 0.982728`, `SNR = 14.64 dB`, top-8 overlap `95.61%`), whereas 30% sparse attention and MagCache are bounded approximations. See the complete [4-Tier Error Budget & Equivalence Ledger](docs/ERROR_BUDGET.md).

## Single-Process Resident Topology

```mermaid
flowchart TB
    M["10 GbE · enP7s7 · Gloo / Rendezvous"]
    A["Rank 0 · GB10 · 69.24 GiB DiT + Media I/O"]
    B["Rank 1 · GB10 · 69.24 GiB DiT"]
    C["Rank 2 · GB10 · 69.24 GiB DiT"]
    D["Rank 3 · GB10 · 69.24 GiB DiT"]
    M -.-> A
    M -.-> B
    M -.-> C
    M -.-> D
    A <-->|200 GbE CX7| B
    B <-->|200 GbE CX7| C
    C <-->|200 GbE CX7| D
    D <-->|200 GbE CX7| A
```

Inside one persistent 4-rank NCCL world (`run_unified.sh`):
1. **Load once (`~17.8 s`)**: `O_DIRECT` streams `60.75 GiB` EP-4 NVFP4 experts + `1/4` of `24.31 GiB` dense weights + one reusable `2.34 GiB` gather scratch buffer (`69.24 GiB/rank`).
2. **Stage A (`~30.9 s`)**: 2-layer streaming BF16 Qwen3.5-27B TP-4 + rank-0 encoder-only Wan2.2 VAE (`0.41 GiB`).
3. **Stage B (`~13.4 min` 540p / `~32.0 min` 720p)**: 16-step denoising with `FlatShards`, fused W4A16 MoE, branchless sparse SM121 attention, Fused mHC, and FP8 Log-SNR `MagCache`.
4. **Stage C (`~39.3 s` 540p / `~67.7 s` 720p)**: 4-node SP-4 FP32 Wan2.2 VAE strip decode + rank-0 EAR-VAE audio + FFmpeg mux, returning cleanly to `69.27 GiB` (`0 B` leak).

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for deep dives.

## v1.0 Hardware & Scope Matrix

| Workload (4× GB10, 128 GB UMA/node) | Valid Tokens | Status | Measured Peak System / Min Free | Notes |
|---|---:|---|---|---|
| **540p 2 s / 5 s @ 25 fps** | 27.8k / 70.5k | Verified | `~88–93 GiB` / `28+ GiB` | Fast iteration & paired calibration gate (`~4.5–7.1 min`) |
| **540p 15 s @ 12.5 fps** | 112,725 | Verified | **`92.81 GiB` / `28.82 GiB`** | **`15m 07s`** end-to-end, `0` swap |
| **Native 720p 15 s @ 12.5 fps** | **199,509** | **Verified** | **`99.92 GiB` / `21.70 GiB`** | **`34m 15s`** end-to-end, `0` swap, `0 B` leak |
| Native 720p 15 s @ 25 fps / 1080p | ~372k–450k | Untested | — | Requires attention quantization + schedule tuning (see [Roadmap](docs/ROADMAP.md)) |

## Quickstart

Requires four Linux `aarch64` GB10 nodes with CUDA 13.0, PyTorch 2.13.0, Triton 3.7.1, Comfy Kitchen 0.2.41, Transformers 5.17.0, NCCL 2.31.2 (RoCEv2 over dual-port CX7 ring), and FFmpeg (H.264/AAC).

### 1. Clone, configure hosts & obtain external assets separately

```bash
git clone https://github.com/Lemniscate-Commons/magi2-dgx-spark.git
cd magi2-dgx-spark
cp configs/cluster.example.env configs/cluster.env
# Edit configs/cluster.env on each host in physical CX7 ring order (ranks 0..3).
source scripts/env.sh
bash scripts/setup_upstream.sh --instructions
```

The bundled source manifest pins 69 files (computed on a local staging host, including shard 41, raw text encoder files and codec weights). Cross-verify raw downloads against official upstream digests and run a deep audit on trusted sources before staging. EAR uses upstream deserialization with `weights_only=False`. TP-4 staging needs the `runtime` extra for Transformers as well as `quant`.

| Variable | Purpose |
|---|---|
| `MAGI2_UPSTREAM_DIR` | Separate SandAI checkout at `7d76568cc97cae2c9788b4173a9a31cbf7e2f91c` |
| `MAGI2_SOURCE_DIR` | Complete source tree (`base/`, `text_encoder/`, `vae/`, `ear_vae/`) |
| `MAGI2_MODEL_DIR` | Local rank files (`ep4_ready/rankN/`, `vae/Wan2.2_VAE.pth`, `ear_vae/`) |
| `MAGI2_RUN_DIR` | Receipts, UMA telemetry, timings JSON, and output MP4 |

Set `MAGI2_NCCL_LIBRARY` to the absolute path of NCCL 2.31.2 on each node. The launcher checks the version and provider of the loaded symbol. Verify the two-HCA template against `rdma link` and select the commented four-HCA alternative only when applicable. Keep private addresses in an untracked configuration. `MAGI2_CACHE_ROOT` isolates CUDA and Triton build caches per rank. Use `PYTORCH_ALLOC_CONF=backend:native`. The launcher rejects conflicting aliases and expandable segments. The dependency report lists duplicate metadata separately. In the tested installation the active Comfy Kitchen files matched 0.2.41 even though a stale 0.2.31 record remained.

### 2. Install & verify portable tests on each host

```bash
bash scripts/setup_env.sh
# Use a compatible SM121 build of SageAttention 2.2.0.
source scripts/env.sh
"$MAGI2_PYTHON" scripts/deps.py
PYTHONPATH=src "$MAGI2_PYTHON" -m unittest -v tests/test_portable.py
```

### 3. Pack NVFP4/MXFP8 shards once & stage per rank

```bash
# Once on a host with write access to MAGI2_SOURCE_DIR:
(
export CUDA_VISIBLE_DEVICES=""
"$MAGI2_PYTHON" -m magi2_gb10.quant.watcher --self-test
"$MAGI2_PYTHON" -m magi2_gb10.quant.watcher --once
"$MAGI2_PYTHON" scripts/stage_ep4_cluster.py audit
"$MAGI2_PYTHON" scripts/stage_ep4_cluster.py extract-bf16-split
)

# On each rank (0..3):
"$MAGI2_PYTHON" scripts/stage_ep4_cluster.py stage --rank "$MAGI2_RANK"
bash scripts/run_node.sh "$MAGI2_RANK" cpu
bash scripts/run_node.sh "$MAGI2_RANK" bench   # launch together on all 4 ranks; verify NET/IB
```

### 4. Native generation and audio delivery

`v1.5.0` defaults to `--profile v1.4 --preset quality`. Run each command on all four hosts. The public [Tokyo Rain](configs/public/tokyo_rain_540p5.json) example uses seed 121 and no reference assets. For image conditioning, supply `inputs/sample-portrait.png` on rank 0. The [six-group example](configs/six_groups.example.json) contains placeholders only.

Use `--loudnorm` to prevent clipping. With it disabled, peaks above 0 dBTP trigger a warning. Clips below three seconds use peak-constrained linear gain. Longer clips try −14, −16 and −18 LUFS with an AAC readback ceiling of −1.5 dBTP. Silence has a separate status. Raw PCM, aligned PCM and the final file have distinct checks. Publication waits for all four ranks.

```bash
bash scripts/run_unified.sh --run-id tokyo5 --profile v1.4 --preset quality --config configs/public/tokyo_rain_540p5.json --loudnorm

# Dry-run (validates profile, preset, and resolved schedule without initializing CUDA):
bash scripts/run_unified.sh --run-id demo720 --profile v1.4 --preset quality \
    --resolution 720p --aspect 9:16 --seconds 15 --fps 12.5 --config configs/sample_720p_i2av.example.json --image inputs/sample-portrait.png --loudnorm --dry-run

# Live 4-node Native 720p 15s Quality (v1.4 default: Euler-16 + BF16 Local-Q + Peer-QK + P1-05 INT8 MoE + mixed VAE):
bash scripts/run_unified.sh --run-id demo720 --profile v1.4 --preset quality \
    --resolution 720p --aspect 9:16 --seconds 15 --fps 12.5 --config configs/sample_720p_i2av.example.json --image inputs/sample-portrait.png --loudnorm

# Live 4-node Native 720p 15s Draft preview (~19m 57s 7-ref / ~16m 05s T2V, paired UniPC2-10, see trade-offs above):
bash scripts/run_unified.sh --run-id demo720_draft --profile v1.4 --preset draft \
    --resolution 720p --aspect 9:16 --seconds 15 --fps 12.5 --config configs/sample_720p_i2av.example.json --image inputs/sample-portrait.png --loudnorm

# Fallback to W4A16 MoE + FP32 VAE (or sequences > 200,000 padded tokens):
bash scripts/run_unified.sh --run-id demo720_v12 --profile v1.2 --resolution 720p --aspect 9:16 --seconds 15 --fps 12.5 \
    --config configs/sample_720p_i2av.example.json --image inputs/sample-portrait.png --loudnorm

# Live 4-node 540p 15s (~8m 20s Quality / ~6m 24s Draft for T2V):
bash scripts/run_unified.sh --run-id demo540 --profile v1.4 --preset draft --resolution 540p --aspect 9:16 \
    --seconds 15 --fps 12.5 --config configs/public/tokyo_rain_540p15.json --loudnorm
```

The original three-process phase-separated launcher remains available as a reference control via `bash scripts/run_benchmark_540p.sh --run-id demo540`.

### 5. Run a queue on the same four workers

Copy [the queue example](configs/jobs.example.json), set your media on rank 0 and pass the same queue to each rank. Use a fresh run ID. Results go under `MAGI2_RUN_DIR/<run-id>/<id>`.

```bash
bash scripts/run_unified.sh --run-id pair --jobs configs/jobs.example.json --loudnorm --dry-run
bash scripts/run_unified.sh --run-id pair --jobs configs/jobs.example.json --loudnorm --save-artifacts
```

A job accepts inline fields or `{"id":"shot","config":"request.json"}`. Use `"image":null` and `"reference_groups":[]` for unanchored text-to-video. A group can contain an image, audio, video or a paired video and audio within the upstream model limits. The runner preserves the prompt. Use `--no-protect-id-refs` for unrelated leading references. Override geometry with `--geometry 512 896 65` (width and height in multiples of 16, then exact frames). Choose `--steps N` or a strictly decreasing unshifted curve such as `--step-schedule 1 0.8 0.45 0`. Global CLI overrides affect every job. Short custom schedules need their own quality testing. `--save-artifacts` retains private conditioning and raw arrays. Keep those outside the checkout.

Explicit frames and seconds must agree. For 65 frames at 12.5 fps, omit seconds or use 5.2. The `--exact-steps` list excludes dense Sage subject to the tail override. Sparse attention and MagCache have separate controls. For verification, use an independently pinned `--weight-manifest` and `--weight-sha256` as described in [architecture](docs/ARCHITECTURE.md).

## Documentation & Verification

- [Architecture (`docs/ARCHITECTURE.md`)](docs/ARCHITECTURE.md) — `FlatShards`, streaming Qwen TP-4, branchless sparse Triton attention, fused W4A16 MoE, `MagCache`, SP-4 VAE, and switchless CX7 ring.
- [Benchmarks (`docs/BENCHMARKS.md`)](docs/BENCHMARKS.md) — v1.2 and prior 540p/720p timings, weight budgets, Layer-02 parity, cache gates, and UMA residency logs.
- [Error Budget & Troubleshooting (`docs/ERROR_BUDGET.md`)](docs/ERROR_BUDGET.md) — 4-tier equivalence ledger, anti-compounding firewalls, perceptual QA rubric, and known cluster failure modes.
- [Roadmap](docs/ROADMAP.md) — measured progress toward the 25–27 minute goal.

## Attribution

Original code is licensed under [Apache-2.0](LICENSE). See [NOTICE](NOTICE) and [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) for all upstream licenses and clean-room research acknowledgments.

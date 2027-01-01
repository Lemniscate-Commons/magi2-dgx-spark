# Four-node measurements

## v1.4.1 · Regression procedure

Use the [540p 5 s seed-121 request](../configs/public/tokyo_rain_540p5.json) and the 15-second text inputs beside it. Compare both latent digests against the same preset in the v1.4.0 ledger below. The private guided workloads require the original input bytes. Replacing the six placeholder groups cannot reproduce their hashes. Report the new receipt independently of this baseline.

All measurements below were collected on a four-node NVIDIA DGX Spark (GB10, Blackwell SM 12.1, `aarch64`, 121.63 GiB Linux `MemTotal` / node, dual-port 200 GbE switchless ConnectX-7 ring, 10 GbE `enP7s7` control plane, CUDA 13.0, PyTorch `2.13.0+cu130`, Triton `3.7.1`, Comfy Kitchen `0.2.41` (current file audit), NCCL `2.31.2`). Private prompts, reference portraits, and raw media are excluded; public configs provide sanitized replacement templates.

---

## v1.4.0 (Clean-Commit Seal Suite · `ba53376`) · BF16 Local-Q, Peer-Major QK Gate, P1-05 MoE & Paired UniPC2 Draft Tier

All measurements below were collected directly on the clean `v1.4.0` code checkout (`ba53376e3fb76353b762fa29bbdf568e254bcc03`, identical tarball SHA-256 across all 4 GB10 nodes, Linux `tests/test_cpu.py` exit `0`, 5 GPU sessions = `11,137.62 s` / `185.63 min`; `186.62 min` including post-processing; `15/15` clips finished with `0` new swap-out pages, `0 B` inter-job & post-queue resident growth, `100%` 4-rank latent consensus, and `116.2–116.6 GiB` idle `MemAvailable` after exit). The flagship 720p 15 s 7-ref Quality run passed `gates.py receipt` (`PASS receipt`) against `ba53376`.

### Complete Clean-Commit Warm Benchmark Matrix (Slowest Rank per Stage `A + B + C`)

| Workload (`seed=121`) | Preset / Solver | Steps / Layers (`BF16 / Sage / PathA`) | Valid / Padded Tokens | A (s) | B (s) | C (s) | **Warm `A+B+C`** | Min Avail / Free (GiB) | Notes |
|---|---|---|---:|---:|---:|---:|---:|---|---|
| **720p 15s 7-ref** *(private)* | `quality` / `euler` | 16 / `526` (`92/108/326`) | `199,509 / 199,512` | 29.23 | 1,493.67 | 49.67 | **1,572.56 s (26m 12.56s)** | `24.98 / 6.95` | 0-bit vs `v1.3-rc` (`-28.46 s` / `-1.78%`); `gates.py receipt PASS` |
| **720p 15s 7-ref** *(private)* | `draft` / `unipc2` | 10 / `400` (`84/36/280`) | `199,509 / 199,512` | 30.72 | 1,116.46 | 49.72 | **1,196.90 s (19m 56.90s)** | `25.38 / 6.16` | 0-bit vs Wave 1 `U10` (`-13.19 s` / `-1.09%`); `-23.89%` vs Quality |
| **720p 15s T2V · Tokyo Rain** *(public)* | `quality` / `euler` | 16 / `526` (`92/108/326`) | `173,839 / 173,840` | 10.28 | 1,204.02 | 49.28 | **1,263.58 s (21m 03.58s)** | `26.57 / 7.38` | Lead public portrait showcase |
| **720p 15s T2V · Tokyo Rain** *(public)* | `draft` / `unipc2` | 10 / `400` (`84/36/280`) | `173,839 / 173,840` | 10.26 | 903.13 | 51.60 | **964.99 s (16m 04.99s)** | `27.16 / 7.94` | `-23.63%` vs Quality; PSNR `23.91 dB`, PCM `0.9855`, F1 `0.9412` |
| **720p 15s T2V · Clockwork Forge** *(public)* | `quality` / `euler` | 16 / `526` (`92/108/326`) | `173,787 / 173,788` | 10.26 | 1,205.50 | 49.77 | **1,265.53 s (21m 05.53s)** | `27.00 / 8.74` | Public non-human material/audio showcase |
| **720p 15s T2V · Clockwork Forge** *(public)* | `draft` / `unipc2` | 10 / `400` (`84/36/280`) | `173,787 / 173,788` | 10.16 | 901.50 | 49.49 | **961.15 s (16m 01.15s)** | `27.19 / 7.96` | `-24.05%` vs Quality; PCM `0.9716`, F1 `0.9130`, LUFS14 `>=4k` `-0.79 dB` |
| **540p 15s 7-ref** *(private)* | `quality` / `euler` | 16 / `526` (`92/108/326`) | `112,725 / 112,728` | 28.04 | 651.35 | 29.10 | **708.48 s (11m 48.48s)** | `30.15 / 10.98` | 0-bit vs `v1.3-rc` (`-15.74 s`) |
| **540p 15s 7-ref** *(private)* | `draft` / `unipc2` | 10 / `400` (`84/36/280`) | `112,725 / 112,728` | 29.57 | 487.26 | 29.24 | **546.06 s (9m 06.06s)** | `30.91 / 11.69` | 0-bit vs Wave 1 `U10` (`-10.46 s`); `-22.93%` vs Quality |
| **540p 15s 7-ref** *(equal-NFE control)* | `custom` / `euler` | 10 / `400` (`84/36/280`) | `112,725 / 112,728` | 29.84 | 485.56 | 29.40 | **544.80 s (9m 04.80s)** | `30.79 / 11.55` | Matched-compute `Euler-10` ablation |
| **540p 15s T2V · Tokyo Rain** *(public)* | `quality` / `euler` | 16 / `526` (`92/108/326`) | `87,055 / 87,056` | 10.41 | 461.29 | 28.52 | **500.21 s (8m 20.21s)** | `31.84 / 13.80` | 0-bit vs `v1.3-rc` (`-14.69 s`) |
| **540p 15s T2V · Tokyo Rain** *(public)* | `draft` / `unipc2` | 10 / `400` (`84/36/280`) | `87,055 / 87,056` | 10.07 | 344.96 | 28.87 | **383.90 s (6m 23.90s)** | `32.26 / 13.77` | 0-bit vs Wave 3 `k30_base` (`-5.83 s`); `-23.25%` vs Quality |
| **540p 15s T2V · Tokyo Rain** *(control)* | `custom` / `euler` | 10 / `400` (`84/36/280`) | `87,055 / 87,056` | 11.00 | 343.37 | 28.79 | **383.17 s (6m 23.17s)** | `32.83 / 13.95` | Matched-compute `Euler-10` ablation |
| **540p 5s T2V · Tokyo Rain** *(SHA anchor)* | `quality` / `euler` | 16 / `526` (`92/108/326`) | `30,986 / 30,988` | 11.48 | 157.55 | 12.41 | **181.44 s (3m 01.44s)** | `33.14 / 14.88` | 0-bit vs `v1.3-rc` (`-2.32 s`) |
| **540p 5s T2V · Tokyo Rain** *(SHA anchor)* | `draft` / `unipc2` | 10 / `400` (`84/36/280`) | `30,986 / 30,988` | 10.97 | 113.53 | 12.13 | **136.64 s (2m 16.64s)** | `33.21 / 14.47` | 0-bit vs Wave 2 stack (`+0.69 s` single-run noise) |
| **720p 2s I2AV 1-Ref** *(anchor test)* | `draft` / `unipc2` | 10 / `400` (`84/36/280`) | `51,171 / 51,172` | 22.81 | 194.25 | 15.26 | **232.31 s (3m 52.31s)** | `28.16 / 8.67` | `first_frame_exact=True`, `frame0_replaced=True`, `S % 4 != 0` |

### Traceable 8/8 Cryptographic 0-Bit-Diff Parity Ledger (`v1.4.0` vs Historical Baselines)

Every zero-loss systems upgrade (`BF16 Local-Q`, `01_peer_major_qk_gate`, `P1-05`) reproduced identical `latents_sha256`, `video_sha256`, and `audio_sha256` across all 8 previously archived baselines:

| Clean `v1.4.0` Run | Historical Baseline | `latents_sha256` (Prefix) | `video / audio` 0-Bit Match | Historical → `v1.4.0` Warm |
|---|---|---| :---: |---:|
| `w0_q_540p5_tokyo` | `v1.3-rc` (`W1_E16_v13rc`) | `8249edb054f37e10...` | **Exact / Exact** | `183.76 s → 181.44 s` |
| `w0_d_540p5_tokyo` | Wave 2 stack (`W2_540p_U10_stack`) | `6833540d0db16075...` | **Exact / Exact** | `135.95 s → 136.64 s` |
| `w1_q_720p15_7ref_five15` | `v1.3-rc` 720p 15s 7-ref | `46ab70963c082099...` | **Exact / Exact** | `1,601.02 s → 1,572.56 s` (`-28.46 s`) |
| `w2_d_720p15_7ref_five15` | Wave 1 `U10` 720p 15s 7-ref | `0ef9be35f37a9739...` | **Exact / Exact** | `1,210.09 s → 1,196.90 s` (`-13.19 s`) |
| `w1_q_540p15_7ref_five15` | `v1.3-rc` 540p 15s 7-ref | `35e5c6b1e3f991ed...` | **Exact / Exact** | `724.22 s → 708.48 s` (`-15.74 s`) |
| `w2_d_540p15_7ref_five15` | Wave 1 `U10` 540p 15s 7-ref | `b70700d726781b6b...` | **Exact / Exact** | `556.52 s → 546.06 s` (`-10.46 s`) |
| `w1_q_540p15_t2v_tokyo` | `v1.3-rc` 540p 15s T2V | `03a0b71a5a2246ba...` | **Exact / Exact** | `514.90 s → 500.21 s` (`-14.69 s`) |
| `w2_d_540p15_t2v_tokyo` | Wave 3 `k30_base` 540p 15s T2V | `9d4a6814999f6f45...` | **Exact / Exact** | `389.73 s → 383.90 s` (`-5.83 s`) |

### Cross-Tier (`quality` vs `draft`) & Equal-NFE (`UniPC2-10` vs `Euler-10`) Objective Summary

Target loudness for review renders was `-14 LUFS` (measured `-14.88` to `-15.01 LUFS` on the four 720p T2V renders and `-13.94` to `-14.18 LUFS` on the 7-ref renders). All pairs had `0 ms` global audio lag:

| Pair (`Reference → Candidate`) | Full PSNR (dB) | Raw PCM Cosine | Onset F1 (`ref/cand/match`) | Raw Total / `>=4k` ΔdB | Loudness-Matched `>=4k / >=8k` ΔdB |
|---|---:|---:| :---: |---:|---:|
| `720p 15s 7-ref` (`quality → draft`) | 19.834 | 0.97229 | `0.9268` (`39/43/38`) | `+1.534 / -0.040` | `-1.606 / -2.221` |
| `540p 15s 7-ref` (`quality → draft`) | 18.928 | 0.97509 | `0.8696` (`46/46/40`) | `+1.332 / -0.225` | `-0.883 / -1.712` |
| `720p 15s T2V Tokyo` (`quality → draft`) | **23.907** | **0.98551** | **`0.9412`** (`8/9/8`) | `+2.569 / +1.761` | `-1.085 / -1.306` |
| `720p 15s T2V Forge` (`quality → draft`) | 18.155 | 0.97160 | `0.9130` (`22/24/21`) | `+1.842 / +0.250` | `-0.792 / -0.776` |
| `540p 15s T2V Tokyo` (`quality → draft`) | 21.401 | 0.96127 | `0.6667` (`6/9/5`) | `+2.178 / +2.314` | `-0.179 / +0.078` |
| `540p 15s 7-ref` (`quality → Euler-10`) | 18.530 | 0.95518 | `0.8090` (`46/43/36`) | `-0.287 / +0.038` | `+0.565 / +0.636` |
| `540p 15s T2V Tokyo` (`quality → Euler-10`) | 21.371 | **0.98705** | `0.6000` (`6/14/6`) | `-1.211 / -1.017` | `+0.838 / +0.818` |

- **Cross-resolution screening observation (`540p draft` → `720p quality`)**: On Tokyo Rain, `540p draft` (`6m 23.90s`, `30.4%` of `720p quality`'s `21m 03.58s`) faithfully previews mood, lighting, and turn-to-camera arc, making 2-to-1 screening (`33m 51s` vs `42m 07s` for two 720p renders) net compute-positive, but does **not** lock left/right facing or exact crop framing across resolutions.

---

## v1.3.0 (v1.3-rc sign-off) · Protected SM121 INT8 MoE & Mixed BF16-Conv SP-4 VAE

All measurements below come from the byte-equivalent `v1.3-rc` candidate running on the four-node GB10 cluster (16 steps, 15 s request / 189 native frames @ 12.5 fps, seed `121`, cache skips `[6, 8, 10]`, W4A16 on steps `0, 1, 15`, protected native INT8 on the 10 active interior steps `2, 3, 4, 5, 7, 9, 11, 12, 13, 14` = `360` routed calls/job/rank, `cuobjdump`-verified `IMMA.16832.S8.S8.SAT` in both `gate_up` and `down` CUBINs, mixed BF16-conv / FP32-norm SP-4 VAE with 1 host finite sync).

### Paired 15-Second Warm Timings vs `v1.2.0`

| Workload | Valid Tokens | A (s) | B (s) | C (s) | v1.3-rc Warm | v1.2.0 Warm | Saved | Min Available / Peak Alloc (GiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 540p text only | 87,055 | 11.293 | 474.359 | 29.251 | **514.904 s (8m 34.90s)** | 551.652 s (9m 11.65s) | -36.748 s (-6.66%) | `30.903 / 74.731` |
| 540p 2-ref portrait | 95,435 | 22.850 | 528.790 | 29.055 | **580.695 s (9m 40.70s)** | 619.632 s (10m 19.63s) | -38.937 s (-6.28%) | `29.285 / 75.205` |
| 540p 7-ref five-look | 112,725 | 28.572 | 666.317 | 29.340 | **724.230 s (12m 04.23s)** | 762.747 s (12m 42.75s) | -38.518 s (-5.05%) | `28.390 / 76.230` |
| **720p 7-ref five-look** | **199,509** | **29.646** | **1,522.205** | **49.170** | **1,601.021 s (26m 41.02s)** | **1,651.778 s (27m 31.78s)** | **-50.757 s (-3.07%)** | **`20.394 / 81.466`** |
| 720p 1-ref diagnostic | 179,044 | 22.516 | 1,287.710 | 48.855 | 1,359.081 s (22m 39.08s) | — | — | `22.297 / 80.236` |

- **720p 7-ref kernel breakdown (`v1.2.0` → `v1.3-rc`)**: 4-rank mean routed MoE across active INT8 steps dropped from `233.134 s → 192.344 s` (`-40.79 s`, total 4-rank mean routed `304.078 s → 263.821 s`); Stage C video-only decode dropped from `62.840 s → 43.508 s` (`-19.33 s`).
- **540p 3-job queue residency**: Single `17.49 s` load, `74,374,756,864 B` resident on all four ranks, `0 / 0 / 0 B` growth across all three jobs, `0` new swap-out pages, `64/0` IB channels/fallbacks, `0/0` SW/HW thermal events (`76–78 °C` peak).
- **720p 2-job queue residency**: Single `17.33 s` load, `74,374,756,864 B` resident, `0 / 0 B` growth across both jobs and the post-queue FP32 decoder audit, `0` new swap-out pages, `136/0` IB logs/fallbacks, `0/0` SW/HW thermal events (`75–78 °C` peak).

### Paired Quality & Decoder Isolation (`v1.3-rc` vs `v1.2.0`)

| Paired Control | Full / Face PSNR (dB) | Raw PCM Cosine | Onset F1 (±40 ms) | Identity / Look Notes |
|---|---:|---:|---:|---|
| **720p 7-ref five-look** | `25.73 / 26.17` | **0.99695** | **0.99237** | Fixed 4-look small-face `0.6481 → 0.6521` (`+0.0040`, 103/105); eye/mouth sharpness ratios `0.974–1.070`; 0-frame cut drift |
| **720p same-latent VAE isolation** (`bf16_conv` vs `fp32`, 189 frames) | **`55.08` raw / `55.11` anchor-restored** | — | — | Worst frame `52.16 dB`, `MAE = 0.1965/255`, max channel delta `22/255`; isolated 4-look SFace delta `+0.00039` |
| 540p text only | `25.77 / 29.21` | **0.99868** | **0.97959** | Same-frame face cosine `0.9383` (189/189); `0.000 ms` lag |
| 540p 2-ref portrait | `24.95 / 34.64` | **0.99379** | `0.83761` | Whole-clip SFace median `0.7965 → 0.7776`, p10 `0.6856 → 0.6880`; `0.000 ms` lag (global peak rose `16.62 → 20.06`, raising fixed onset threshold) |
| 540p 7-ref five-look | `23.72 / 21.02` | `0.98736` | **0.99174** | Fixed 4-look SFace `0.5528 → 0.6025` (`+0.0496`; `+0.0295` on 92 co-detected); look-4 white-entry min dipped `0.1976 → 0.1326` |

- **Known caveats**: Each configuration was measured once on a fixed seed (`121`); single-portrait 720p (`0.5079` 4-look score vs `0.6521` with 7 references) changes framing and wardrobe detail and is kept for style exploration only. Sequences above `200,000` padded tokens require `--profile v1.2` or `--moe-precision w4a16`.

---

## v1.2 warm integration controls

The three-stage sum uses the maximum per phase across the four ranks. A 15-second, 16-step request emitted 189 frames at 12.5 fps. The previous tables include startup or loading where stated. Those totals use a different clock.

| Input | Warm seconds | Notes |
|---|---:|---|
| 540p text | 557.85 | No visual tokens from references |
| 720p text | 1,367.33 | Second request, same four workers |
| 720p guided | 1,664.12 | 199,509 tokens, seed 121 |
| Guided after driver update | 1,672.46 | First request, before cooling adjustment |

The last two 720p requests on the updated driver took 3,039.79 s warm in aggregate (3,072.18 s including start and exit). All ranks loaded once, returned to their initial live allocations and recorded zero additional swap-out. On this fixed guided sample all 189 RGB frames, the latent arrays and PCM matched across drivers. The hottest node reached 87 °C, with 230 software and 11 hardware thermal event samples at roughly one-second intervals. The lowest available memory was 15.45 GiB.

The guided small-face score averages four look medians on a fixed subject cohort. The result was 0.648116, close to the v1.0 control of 0.6484. Chrome remains sensitive to reflections and occlusion. A matching file on one input does not establish perceptual equivalence across other prompts. Pure text has no fixed identity target. The old Comfy Kitchen 0.2.31 metadata disagreed with the live files. Current version checks use the imported path and the package RECORD.

## Clean v1.2.0 code verification after the cooling change

Four clean clones of `df980f84db` ran one queue with no lab overlay. One worker on each node loaded the model once. The reference and text jobs shared the same worker PIDs and model storage addresses. The second request specified 512 × 896 and 65 frames at 12.5 fps (5.20 s), with no image, reference groups or frame-zero replacement. At 32,129 tokens the nominal budget was 151 blocks and the selector used 171 of 503. The mask needed up to 139 mandatory blocks and reserved 32 more for dynamic selection, raising retention to 34.0%. This is a smoke test only.

| Run | A (s) | B (s) | C (s) | Warm (s) | Minimum available (GiB) |
|---|---:|---:|---:|---:|---:|
| 720p guided, original | 30.228 | 1,565.501 | 68.396 | 1,664.125 | 20.012 |
| 720p guided, updated driver | 30.126 | 1,573.605 | 68.733 | 1,672.463 | 15.452 |
| 720p guided, after cooling and allocator changes | 30.740 | 1,552.351 | 68.687 | 1,651.778 | 21.117 |
| 540p text only, 65-frame smoke | 10.744 | 178.575 | 15.616 | 204.935 | 29.028 |

The queue took 1,856.713 s warm. The longest start-to-exit worker time was 1,887.503 s, including a single 17.394 s load. Guided throughput changed by +0.75% against the original and +1.25% against the pre-cooling run. Headroom changed by +5.665 GiB against the latter. All ranks executed the four scheduled allocator releases with 622.0 ms mean total release time per worker for the guided job.

| Node | Busy SM MHz before → after | Peak °C | Thermal events SW / HW |
|---|---:|---:|---:|
| 1 | 2295.6 → 2305.8 | 84 → 78 | 0 / 0 → 0 / 0 |
| 2 | 2315.9 → 2337.9 | 85 → 75 | 0 / 0 → 0 / 0 |
| 3 | 2318.8 → 2336.3 | 83 → 76 | 1 / 0 → 0 / 0 |
| 4 | 2216.8 → 2264.0 | 87 → 76 | 230 / 11 → 0 / 0 |

GPU telemetry was sampled about once a second. Busy samples require at least 80% utilization. The comparison changes both airflow and runtime. It is a single paired reproduction with no isolated estimate of the cooling effect. All four hosts recorded zero swap-out, zero network socket fallback and zero additional live CUDA bytes between requests and after the final decode. Allocation invariance does not imply constant allocator reserves or physical memory use.

The original latent archive, all 189 RGB frames, raw audio and native MP4 were bit-identical. The small-face mean was 0.648116 on 103 matched frames out of 105. The conditioning archive represents the requested duration as a float instead of an integer. The eight conditioning tensor payloads are identical.

## v1.1.0 historical · 720p integration benchmark

The candidate policy was measured in the integration runner with the same five-shot input, six image references, first frame, seed 121, 199,509 valid tokens, 12.5 fps and 16 steps. Times below include process startup and exit. Stage times are separate maxima across ranks. Interpolation, loudness calibration and transfer are outside the native wall time. The packaged runner has separate short smoke tests.

| Configuration | Load s | Stage A s | Stage B s | Stage C s | Wall s | Peak / minimum available GiB |
|---|---:|---:|---:|---:|---:|---:|
| v1.0 | 17.79 | 30.95 | 1,921.04 | 67.70 | 2,055.03 | 99.92 / 21.70 |
| v1.1 nativeid | 18.15 | 30.19 | 1,716.62 | 67.26 | **1,845.60** | **99.24 / 22.38** |

**30m 46s** represents **10.2% less wall time** than 34m 15s. The run reached 189 native frames. Each node reported zero new swap-out pages, zero B→C idle allocation growth and a matching combined latent digest. The step means below count the flash span within attention, and include synchronous weight gathers in communication.

| Rank 0 events | Steps | Mean wall s | Attention ms | Flash ms | MoE ms | mHC ms | Comm ms | Dense ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Active | 13 | 130.708 | 82427.19 | 75933.62 | 31845.57 | 3766.55 | 9423.02 | 1852.26 |
| Dense attention | 5 | 182.340 | 133579.04 | 127070.46 | 31796.55 | 3765.92 | 10072.69 | 1853.98 |
| Sparse attention | 8 | 98.438 | 50457.28 | 43973.09 | 31876.21 | 3766.94 | 9016.98 | 1851.19 |
| Cache reuse | 3 | 5.628 | 2655.27 | 2238.75 | 0.00 | 200.28 | 491.02 | 928.18 |

### One change per experiment

All five measurements share a byte-identical conditioning package. The comparison fixes 107 small-face timestamps on v1.0 at a maximum face height of one eighth of the frame. The three 30% reference policies below each matched 106 of those timestamps. We report the unweighted mean of per-look medians across looks 2–5, recalculating the common timestamp set for each contrast.

| Run | Wall s | Change from the named control | Result |
|---|---:|---|---|
| nativebase | 1,847.44 | Original reference quota with three reuses | Small-face score 0.6097 |
| **nativeid** | **1,845.60** | Protect the leading portrait pair | **0.6333** on the same 106 timestamps, compared with 0.6484 on v1.0 |
| nativeall | 1,849.59 | All six spans protected | 0.6215, lower than nativeid |
| nativeid4 | 1,754.34 | Also reuse step 4 | Rejected. Onset F1 0.928 and Chrome mouth ratio 0.895 against v1.0 |
| native24 | 1,780.25 | 748 of 3,118 blocks with the portrait pair | Rejected. Against nativeid, small-face score fell from 0.6333 to 0.6231 and Chrome small-face p10 from 0.2023 to 0.1576 |

The 24% run saved 65.35 s against nativeid. Its paired PCM cosine was 0.99795, onset F1 was 0.98462 and all eye/mouth ratios were within 0.92–1.08. Cobalt, Chrome and Laser whole-look p10 dropped by 0.0369, 0.0482 and 0.0763. The four cuts stayed aligned. No 24% preset was promoted.

### Short controls and precision

With only the routing and normalization changes enabled, two paired five-second controls matched the previous latent bytes, RGB frames, PCM and H.264/AAC file hashes. Denoising dropped from 541.91 to 522.31 s without skips and from 428.90 to 414.20 s with the legacy four skips. At full length the corrected Sage path reached at least 1.934× on captured layer-2 data with worst LSE error 0.07529 or less. C1 reached 1.287× on the slowest of four rank slices, counting selection and protected audio/text rows. These are kernel measurements.

Full-length identity and timing regressions remain in the [error budget](ERROR_BUDGET.md). The earlier 540p time belongs to v1.0. No new full-length 540p number is claimed.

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
- **No 1080p or 15 s @ 25 fps Result**: Sequences above `200,000` padded tokens are rejected pre-Stage-B under the default `v1.4` Quality and optional Draft protected INT8 MoE presets (fallback to `--profile v1.2` / `--moe-precision w4a16` supports up to `262,144` valid tokens, though sequences above `200k` tokens have not yet been validated end-to-end).

The published warm measurements above belong to their stated release trees.
For `v1.5.0`, the core numerical engine and Tier-0 kernels remain identical to
`v1.4.1` (bit-exact latent/RGB/PCM/MP4 parity verified on the public 540p 5 s
Tokyo Rain anchor). Report cache hits, preview overhead and cancelled jobs
separately when comparing warm runs.

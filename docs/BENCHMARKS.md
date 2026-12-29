# Four-node measurements

These are historical measurements from 29 December 2026, transcribed from the initial run, optimization comparison, capacity probes and final regression reports. The public examples use new inputs. Private prompts, media and raw logs are excluded. The repackaged launcher has no new GPU result here.

## Load and step progression

The two-second input produced 51,348 valid positions at 720 × 1280, 25 fps, seed 121 and 16 denoising calls. The initial step average spans four ranks. Later averages use rank 0, including initial compilation. Cold load is the Stage B load and synchronization interval, without a system-wide cache flush.

| Revision | Cold load (s) | Mean step (s) | MoE (s/step) | Observation |
|---|---:|---:|---:|---|
| Initial mapped loader | 298.52 | 86.12 | 56.88 | Page pressure during loading |
| Buffered streaming and grouped W4A16 | 63.95 | 36.67 | 17.06 | Five new swap-out pages across the run |
| Direct I/O, fused QK and PyTorch grouped W4A16 | 22.40 | 34.12 | 16.48 | Zero new Stage B swap-out pages |

**13.3× lower load time and 2.52× faster steps** are ratios of the first and last observations. Multiple changes landed together. Final denoising took 545.90 s. A mean step included 12.39 s attention, 2.13 s communication, 0.46 s dense MLP and 2.66 s other work alongside MoE. System use peaked at 104.62 GiB. Communication timing includes layout and waits and is removed from the enclosing operator.

## Precision comparison

Matched input, seed and Wan FP32 decode. All three runs used the earlier Triton grouping configuration. The later 34.12 s result belongs to a separate regression.

| Expert execution | Step (s) | MoE (s) | Peak tensors (GiB) | Peak system (GiB) | PSNR (dB) | SSIM | PCM cosine |
|---|---:|---:|---:|---:|---:|---:|---:|
| W4A16 | 36.67 | 17.06 | 89.48 | 103.61 | Reference | Reference | Reference |
| FlashInfer hybrid | 42.74 | 23.02 | 89.74 | 103.96 | 25.74 | 0.843 | 0.99386 |
| FlashInfer W4A4 | 41.44 | 21.96 | 89.55 | 103.70 | 23.49 | 0.776 | 0.98711 |

PSNR and SSIM compare decoded BT.709 BGR frames to W4A16. Audio cosine uses 88,200 stereo sample times before AAC. Hybrid used A16 for the first two steps and 348 audio/text positions thereafter, with 51,000 video positions on A4. W4A16 was fastest on this input. These metrics characterize a single run and do not certify perceptual quality.

## Decoder isolation

The same stored latents produced 49 native frames. Frame 50 in the two-second export was an explicit duplicate. The three regions below are fixed crops of native frame 26, measured before video encoding. Laplacian variance depends on image content and can also increase with noise.

| Decoder | Decode (s) | Peak tensors (GiB) | Laplacian variance, regions A / B / C |
|---|---:|---:|---:|
| TurboVAED BF16 | 9.19 | 12.12 | 18 / 247 / 124 |
| TurboVAED FP32 | 12.63 | 20.73 | 18 / 245 / 123 |
| Wan2.2 VAE FP32 | 40.52 | 22.53 | 21 / 417 / 191 |

Wan FP32 increased the three regional values by approximately 16.7%, 68.8% and 54.0% relative to Turbo BF16. The available report gives no reproducible aggregation for a single **+49.5%** Laplacian figure. That figure remains unverified. Several low-motion intervals persisted with all three decoders.

## Capacity and full run

Worst node unless indicated. System use is MemTotal minus MemAvailable, sampled every 200 ms. Allocator peaks count live tensors. Linux pswpout deltas are host-wide, summed across the four nodes. Brief peaks can fall between samples.

| Valid / padded positions | Steps timed (s) | Peak tensors (GiB) | Peak system (GiB) | Minimum available (GiB) | Minimum CUDA free (GiB) | New swap-out |
|---|---|---:|---:|---:|---:|---:|
| 94,630 / 94,632 | 80.82, 78.69 | 92.51 | 107.88 | 13.75 | 3.22 | 4 KiB |
| 177,913 / 177,916 | 205.07, 203.31 | 98.36 | 114.73 | 6.90 | 2.32 | 8 KiB |

Both probes reused conditions and ran only the first two scheduled steps after one shared load. Neither passed a strict zero-swap gate. The larger probe exceeded the 110 GiB system target. There is no 348k result.

**Five seconds at 720 × 1280 and 25 fps** completed with 128,334 valid positions and 125 native frames. Audio contained 220,500 stereo sample times at 44.1 kHz. Stage A took 121.85 s, Stage B 1,988.90 s including 22.39 s loading and 1,956.84 s denoising, and Stage C 114.71 s including 103.10 s Wan decode. The sum was 37 min 05 s excluding handoffs. All four nodes recorded zero additional Stage B swap-out, with no NCCL socket fallback. Peak tensor allocation was 94.88 GiB. The 111.96 GiB peak system use exceeded the 110 GiB target, leaving 9.67 GiB available.

## Transport and parity

The median of eight bidirectional transfers of 64 MiB per direction gave 17.92–22.51 GB/s per direction on adjacent links and 10.95–11.00 GB/s across the diagonals. Each rank reported 136 NET/IB channels in the transport check. Confirm counter increases on both ports before interpreting throughput.

With 500 valid positions out of 512, layer 02 W4A16 plus MXFP8 dense versus BF16 gave cosine 0.982728, SNR 14.64 dB and top-eight overlap 95.61%. Flash attention versus the FP32 reference gave cosine 0.999999 and maximum absolute LSE error 6.68 × 10⁻⁶. A later 51,348-position expert replay measured median grouped times of 403.11 ms for PyTorch and 407.80 ms for Triton over eight alternating trials.

## 540p baseline and hot-idle residency

Measured on 29 December 2026 at 512 × 896 (9:16), W4A16, BF16 split projection, Wan2.2 VAE FP32 and seed 121. Stage A encoded all three condition bundles once (137.44 s slowest rank) and exited cleanly. Stage B loaded weights once across all four nodes via `O_DIRECT` (22.98–23.00 s; 87.69 GB direct I/O + 3.94 GB boundary/small reads per rank) and executed all three workloads sequentially inside one persistent four-rank process (`--cond-list`), followed by Stage C decoding on rank 0 (52.56 s for 5 s video, 20.86 s for 2 s video).

| Target | Steps | Valid / padded positions | Mean step (s) | Speedup vs 720p | Denoise total (s) | Peak tensors (GiB) | Peak system (GiB) | Min available (GiB) | New swap-out |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 2 s, 25 fps | 16 | 27,844 / 27,844 | 17.039 | 2.00× | 272.660 | 87.83 | 102.94 | 18.68 | 0 pages |
| 5 s, 25 fps | 16 | 70,478 / 70,480 | 53.714 | 2.28× | 859.501 | 90.82 | 105.74 | 15.89 | 0 pages |
| 15 s, 12.5 fps (probe) | 2 | 91,129 / 91,132 | 75.170 | 2.72× | 150.339 (proj. 20.01 min / 16 steps) | 92.27 | 107.16 | 14.46 | 0 pages |

Operator breakdown (rank 0 CUDA events, ms/step; communication deducted from attention and MoE):

| Target | Step (ms) | MoE (ms) | Attention (ms) | mHC (ms) | Comm (ms) | Dense (ms) | Other (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2 s, 25 fps (16-step mean) | 17,039.0 | 9,899.3 | 4,185.3 | 1,382.7 | 1,248.4 | 254.8 | 68.6 |
| 5 s, 25 fps (16-step mean) | 53,714.5 | 24,501.2 | 22,147.3 | 3,432.1 | 2,868.2 | 629.2 | 136.4 |
| 15 s, 12.5 fps (step 2) | 75,032.2 | 30,014.1 | 35,862.0 | 4,468.6 | 3,705.4 | 816.3 | 165.8 |

Note that at 91k positions (15 s @ 12.5 fps), attention (35.86 s/step) overtakes MoE (30.01 s/step) as the single largest bottleneck—directly motivating sparse / FP4-quantized attention kernels for longer clips.

### Verified batch-resident hot-idle UMA

Sampled across all four ranks immediately after Stage B load (cold-idle) and after each job (`torch.cuda.synchronize()`, delete job tensors, `gc.collect()`, `torch.cuda.empty_cache()`, four-rank barrier):

| Checkpoint | Worst-node `MemAvailable` (GiB) | Per-rank PyTorch allocated (GiB) | Per-rank PyTorch reserved (GiB) | New swap-out pages (all 4 nodes) |
|---|---:|---:|---:|---:|
| Cold-idle (post-load) | 23.19 | 85.340 | 85.357 | 0 |
| Hot-idle #1 (after 2 s) | 21.33 | 85.871 | 85.965–85.984 | 0 |
| Hot-idle #2 (after 5 s) | 21.30 | 85.871 | 85.965–85.984 | 0 |
| Hot-idle #3 (after 15 s probe) | 21.32 | 85.871 | 85.965–85.984 | 0 |

Warming the first job established 570.4 MB of persistent runtime workspaces per rank (85.340 → 85.871 GiB allocated). Across Hot-Idle #1 → #2 → #3, allocated and reserved bytes showed **zero growth (0 B leak)** and worst-node available UMA stayed steady at **21.30–21.33 GiB** (~100.3 GiB total host footprint).

For each run retain the configuration, software versions, frame dimensions, valid and padded counts, phase receipts, per-rank timings and NCCL transport evidence locally. Compare matching conditions and seeds. Report rank aggregation, cold or warm state, audio sample count and any duplicated frames explicitly.

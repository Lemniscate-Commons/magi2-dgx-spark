# 4-Tier Equivalence Ledger, Perceptual QA & Troubleshooting

## 1. 4-Tier Equivalence & Error-Budget Ledger

Running a 482B joint video-audio DiT on 512 GB total UMA requires combining memory engineering with bounded compute approximations. To prevent misleading "lossless" claims and prevent compounding errors across layers and denoising steps, every module in `magi2-4xgb10` is explicitly classified into one of four tiers:

| Tier | Classification | Modules | Measured Accuracy Boundary | Allowed in Master Preset? |
|---|---|---|---|---|
| **Tier 0** | **Bit-Exact / Near-Exact (`<= 1 ULP`)** | `flat_shards.py` (4-node dense sharding), `streaming_qwen_tp4.py` (2-layer BF16 Qwen + encoder-only Wan2.2), `stage_c_sp4_decode.py` (SP-4 Wan2.2 FP32), `stream_load.py` (`O_DIRECT`) | Sharding `max_abs = 0.0` (bytes & 2-step forward); Qwen `max_abs = 0.0`; SP-4 `PSNR = 72.68 dB`, `99.58–99.65%` exact, `100% <= 1/255` | **Always ON** |
| **Tier 1** | **Numerically Equivalent to Base Quantization** | `p0_route_fused.py` (fused Triton W4A16 MoE vs unfused NVFP4 W4A16), `p0_kernels.py` (fused mHC / QK-Norm / RoPE / SwiGLU7) | Fused W4A16 `min_cos = 0.999999998`, exact top-8 & routing probabilities; base Layer-02 NVFP4 W4A16 + MXFP8 vs original BF16: **`cos = 0.982728`, `SNR = 14.64 dB`, top-8 overlap `95.61%`** | **Always ON** |
| **Tier 2** | **Same-Trajectory Bounded Approximation** | `magcache.py` + `snapshot.py` + `flow.py` (FP8 residual snapshots + Log-SNR secant skip); future v1.1 SM121 `SageAttention2` (`INT8 QK / FP8 PV`) | 5 s paired gate (`[6, 8, 10, 12]` vs `flat`): **`PSNR = 38.01 dB`, `PCM cos = 0.99532`, `SFace +0.00197`**; single-node v1.1 SA2 gate: `cos = 0.9999935`, `SNR = 48.50 dB` | **ON with hard firewalls** |
| **Tier 3** | **Trajectory-Shaping Approximation** | `sparse_attn_sm121.py` (`30%` block-sparse KV selection on steps `4..14`), dense-step reductions, external RIFE frame interpolation | 5 s 30% sparse + dense `[0,1,2,3,15]`: `PCM cos = 0.977` (25% dropped to `0.918` with color shift); cross-resolution / multi-change 15 s pixel PSNR is not comparable | **Gated per resolution & reference count** |

---

## 2. Anti-Compounding Firewalls

Quantization noise, block sparsity, and step caching compound nonlinearly when stacked carelessly. Every v1.0 default enforces six structural firewalls:

1. **Boundary & Split Precision Lock**: Layers `0, 1, 38, 39` and all 36 `split_linear` projections stay in **original BF16** (made affordable by `FlatShards`). Never quantize boundary layers or `split_linear` to MXFP8/FP4 while stacking sparse attention and caching.
2. **Dense Early & Final Anchors**: Steps `[0, 1, 2, 3, 15]` run full dense attention. Cutting dense anchors to `[0, 15]` destabilizes cross-shot color and composition.
3. **100% Dense Audio & Text Queries**: In `sparse_attn_sm121.py`, every audio and text query row runs exact full-sequence BF16 FlashAttention so speech rhythm, stereo correlation, and prompt adherence never degrade from spatial block pruning.
4. **Native Attention Sink Preservation**: Every attention kernel **must** return exact `LSE` for MAGI-2's `out * sigmoid(lse - sinks[h])`. Kernels lacking `LSE` (e.g. `comfy_kitchen.sol_attn`) are strictly banned.
5. **Isolated Cache Skips Only (`max_consec = 1`)**: Early steps `[0..3]` and late steps `[14..15]` cannot be skipped; two consecutive steps cannot both be skipped; all 4 ranks sum per-modality squared norms globally (`dist.all_reduce(stats)`) and confirm unanimous skip decisions via `dist.all_reduce(flag)`.
6. **Zero-Swap & Pointer-Stability Gate**: `unified_resident.py` enforces `delta pswpout == 0` after every stage (unless explicitly bypassed with `--allow-swap`) and fails fast if resident DiT tensor pointers change.

---

## 3. Perceptual & Audio QA Gate Protocol

When testing any new kernel or schedule change, test **same-trajectory levers before trajectory-changing levers** and gate on a fast 5-second paired run before committing to a 15-second 720p render:

| Check | Paired 5 s Acceptance Gate | Notes |
|---|---|---|
| **Pixel fidelity (same-trajectory)** | `PSNR >= 25.0 dB` (target `>= 35 dB` for cache-only) | Compare pre-H.264 RGB frames against matched unskipped baseline |
| **Audio alignment** | Raw float PCM `cosine >= 0.96`, RMS delta `<= 1.0 dB`, true peak `<= -1.5 dBTP` after loudnorm | Inspect spectrogram `>= 4 kHz` and trailing silence/tail behavior |
| **Face identity & detection** | Per-look median SFace drop `<= 0.025` (target `<= 0.01`), p10 drop `<= 0.02`, detected frames loss `<= 1` | Always inspect per-shot metrics; whole-clip medians can hide a single degraded shot |
| **Local sharpness & motion** | Matched-frame face Laplacian ratio `>= 90%`, motion MAD delta `<= 15%` | Check distant/small faces, eyelashes, hair edges, and scene cuts (`<= 1` native frame lag) |
| **Optional RIFE 25 fps check** | Audit high-motion cut frames manually | Native `12.5 fps` outputs can show motion ghosting or limb stretch across rapid cuts when interpolated blindly |

---

## 4. Troubleshooting & Known GB10 Failure Modes

### Swap-Out (`delta pswpout > 0`) or UMA OOM at 720p
- **Cause**: Running without `--shard-dense` (`85.34 GiB/rank` leaves only `~11–12 GiB` free at 720p) or leaving background models/desktop caches resident on one node.
- **Fix**: Confirm `--shard-dense` is active (`69.24 GiB/rank`), verify `MemAvailable >= 115 GiB` on all 4 nodes before launch, and ensure `MAGI_IO_DIRECT=1` is active so loading does not flood Linux page cache.

### NCCL Timeout or Socket Fallback (`NET/Socket` instead of `NET/IB`)
- **Cause**: Wrong `NCCL_IB_HCA` device name (host NIC names and RDMA HCA names can differ on GB10), wrong physical CX7 ring order in `configs/cluster.env`, or `GLOO_SOCKET_IFNAME` pointing at Wi-Fi instead of `enP7s7`.
- **Fix**: Run `bash scripts/run_node.sh "$MAGI2_RANK" bench` on all 4 hosts simultaneously and verify `128–136` `NET/IB` channels with `~18–22 GB/s` adjacent throughput before launching Stage B.

### `O_DIRECT` Error (`EINVAL`) During Load
- **Cause**: Running from a filesystem (e.g. tmpfs, overlayfs, or certain NFS mounts) that rejects `O_DIRECT` aligned reads.
- **Fix**: Export `MAGI_IO_DIRECT=0` before running `run_unified.sh` and note the override in your benchmark log (expect higher page-cache churn during initial load).

### Non-Contiguous Tensor Crashes in Custom Attention Kernels
- **Cause**: Ulysses sequence-to-head permutation yields non-contiguous `[S, H_local, D]` views.
- **Fix**: Always call `.contiguous()` on Q/K/V before invoking custom Triton or SageAttention CUDA kernels, and verify rank-0..3 latent hashes match on a 2-step smoke check.

### Audio Clipping (`> 0 dBTP`) or Tail Frame Duplication
- **Cause**: Raw EAR-VAE output can exceed `0 dBTP` (e.g. `+1.87 dBTP` measured on native 720p); 25 fps short clips whose native frame count is 1 short of `round(seconds * fps)` (e.g. 49 vs 50 frames at 2 s) duplicate the tail frame by default.
- **Fix**: Pass `--loudnorm` to `unified_resident.py` or `stage_c_decode.py` (two-pass FFmpeg linear `loudnorm=I=-14:TP=-1:LRA=11` from raw float PCM; verify the encoded AAC true peak afterwards), and pass `--trim-tail-dup` when you want exact native frame counts without tail duplication.

### Audio / End-of-Clip Prompt Drift
- **Observation**: At 15 s 720p, MAGI-2's joint audio head can occasionally synthesize rhythmic vocal-like phrasing even when instrumental audio or late-clip silence is requested, and final frames can fade near black.
- **Mitigation**: Validate both native RGB and float PCM streams directly (`--raw` in Stage C or inspect pre-mux outputs) rather than assuming prompt-specified silence or instrumental-only behavior.

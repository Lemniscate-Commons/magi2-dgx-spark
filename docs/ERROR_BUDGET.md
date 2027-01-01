# 4-Tier Equivalence Ledger, Perceptual QA & Troubleshooting

## v1.4.1 · Current acceptance limits

Preserve each v1.4.0 video and audio latent bit for bit. Reject swap-out, resident growth or Socket transport. The effective stereo sample count is round(frames × 44100 / fps). For calibrated programmes of at least three seconds, accept the highest passing tier within 0.10 LU, true peak at most −1.5 dBTP, limiter reduction at most 3 dB and minimum channel correlation 0.95. Report compression separately. Keep silent and short clips separate. Listening and visual approval remain human decisions.

## v1.4.0 · Zero-Loss Systems Stack, `draft` Tier Trade-Offs & Rejected Experiments

- **Tier 0 / Bit-Exact Systems Upgrades (`local_q.py`, `qk96.py`/`cx7_ring.py` peer-major layout, `int8_moe.py` P1-05)**: Verified `0`-bit-diff (`latents_sha256`, `video_sha256`, and `audio_sha256` identical across all 8 archived 5 s and 15 s baselines from 540p T2V up to 720p 7-ref `199,512` padded tokens), delivering `-14.7 s` to `-28.5 s` warm speedup at 15 s and `-304 MiB/call` MoE scratch reduction with zero quality change.
- **Tier 3 / Different-Trajectory `draft` Preset (`--profile v1.4 --preset draft`, Paired `UniPC2-10`, `400` layers vs `526`)**:
  - **Identity gate disclosure**: `draft` is **outside** §3's `0.025` per-look small-face median drop gate on 3 of 4 tracked looks at 720p 15 s 7-ref (`Magenta -0.0456`, `Chrome -0.0462`, `Laser -0.0268`; `White +0.0524` is single-seed only; 4-look aggregate `-0.0166`). At 540p 15 s 7-ref, Chrome fell `-0.0832` with `0.649 / 0.466` eye/mouth sharpness ratios on small 55 px faces. On the 5 s Tokyo Rain test, `draft` shifted a blink by `~0.4 s`.
  - **Audio spectral disclosure**: At 720p 15 s 7-ref, raw `>= 4 kHz` power is nearly unchanged (`-0.04` to `-0.07 dB`), while raw low/mid bands are `+1.5` to `+1.8 dB` louder (`+1.534 dB` total). After `-14 LUFS` loudness matching, `>= 4 kHz` sits `-1.61` to `-1.69 dB` lower (`>= 8 kHz`: `-2.15` to `-2.22 dB`), sounding slightly warmer/darker while maintaining `0 ms` global lag and `0.927` onset F1. No automatic corrective EQ is applied.
  - **Different take from same seed**: Because `draft` integrates a different 10-step trajectory, re-rendering the same seed in `quality` can shift local motion, framing, or objects (e.g., Clockwork Forge `F125` single vs dual copper pendulum; 720p 7-ref `F118` hand pose). Output banners and receipts stamp `comparable_group` (`quality-e16` vs `draft-u10`).
  - **Equal-NFE `UniPC2-10` vs `Euler-10` boundary**: At identical 400-layer compute (`dense_steps=[0,1,9]`, `0` skips), `UniPC2-10` beats `Euler-10` on complex 540p 7-ref (`18.93` vs `18.53 dB`, PCM `0.975` vs `0.955`, F1 `0.870` vs `0.809`, preserving Look-4 framing), while 540p T2V is near-tied visually (`21.40` vs `21.37 dB`) with local `Euler-10` wins (PCM `0.987`, cooler/brighter tilt).
  - **First-frame anchor note**: `unipc.py` holds frame 0 externally via elementwise `hold()` before each forward and after each advance; any future global-norm or resume extension must add explicit internal frame-0 state masking.
- **Rejected `v1.4` Experiments (Documented As Configured, Single Run)**:
  - **Float-Bridge `In-Loop Grow K=2` (540p → 720p mid-trajectory)**: Rejected. Saved only `-3.61%` (`9.47 s`) on 720p 5 s Tokyo Rain while dropping `min MemFree` to `1.66 GiB`, flipping opening pose (`F000`), shifting turn-to-camera timing (`2.16 s → 1.12 s`), and degrading audio (`PCM cos 0.873`, onset F1 `0.767`).
  - **18% `V-aware` Entropy-Compensated Sparse Attention**: Rejected. Despite `+4.9` to `+5.7 dB` single-layer L2 SNR gain at L02, away from the anchor $L_b(q) - \widehat{L}_b(q) = D_{\mathrm{KL}}(w_b \Vert p_b(q)) \ge 0$ flattens query-dependent detail peaks (L18 `-1.20 dB`, L34 `-2.64 dB` vs `30%` Path A). On 540p 15 s T2V it saved only `3.51%` (under the `4%` gate, slower than `20%` uncompensated `4.59%`), dropped same-frame SFace to `0.7987` (gate `0.90`), compressed face contrast (`89 → 75`), softened eyes/mouth (`0.829× / 0.866×`), and dropped PCM/F1 to `0.965 / 0.815`.
  - **`02_ep_paired_overlap` & `03_flat_interior_prefetch`**: Rejected (net gain `< 5 s` / `< 2 s` under shared SM + LPDDR5X + CX7 contention at `+585 MiB` / `+431 MiB` memory overhead).
  - **`UniPC2-12` (Balanced)**: Held experimental (`--preset custom --solver unipc2 --steps 12`; unvalidated at 720p 15 s, projected saving only `~9%`, did not eliminate the `-1.45 dB` audio tilt on 5 s). **`UniPC2-16`**: Dropped.
- **New Mandatory Gate for Any Future Compensated Sparse Kernel**: Single-layer mean L2 SNR is insufficient; candidates must pass **layer-stratified (shallow/mid/deep) SNR, local contrast & eye/mouth sharpness, matched-retention ablations, and full 15 s audiovisual rollout** before promotion.

## v1.3 protected INT8 MoE & mixed BF16-conv SP-4 VAE

- **Protected INT8 MoE (`runtime/int8_moe.py`)**: Classified as a bounded interior-step approximation (Tier 2). Steps `0`, `1`, and `steps-1` remain in fused W4A16; interior steps `2..steps-2` execute row/channel INT8 `gate_up` + `K64` absmax INT8 `down` (`IMMA.16832.S8.S8.SAT`) with FP32 `SwiGLU7` clamping. On the 720p 7-ref control vs `v1.2.0`, full/face PSNR is `25.73 / 26.17 dB`, raw PCM cosine `0.99695`, onset F1 `0.99237`, fixed 4-look small-face `0.6481 → 0.6521` (`+0.0040`), with zero cut-frame drift. On the 540p 2-ref rain control, onset F1 dropped to `0.8376` due to a global peak rise (`16.62 → 20.06`) shifting the relative threshold while maintaining `0.000 ms` lag and `0.99379` PCM cosine. Sequences above `200,000` padded tokens fail fast before Step 0 (`--profile v1.2` or `--moe-precision w4a16` restores W4A16 up to `262,144` valid tokens).
- **Mixed BF16-conv / FP32-norm SP-4 VAE (`--vae-dtype bf16_conv`)**: Same-latent 189-frame 720p isolation against FP32 Wan2.2 VAE measured **`55.08 dB` raw PSNR** (`55.11 dB` after frame-0 anchor restore, worst frame `52.16 dB`, `MAE = 0.1965/255`, max channel delta `22/255`, isolated 4-look SFace delta `+0.00039`). Residual paths, temporal `feat_cache`, global attention, `RMSNorm`, and SP-4 assembly remain FP32. Pass `--vae-dtype fp32` or `--profile v1.2` for strict `<= 1 ULP` FP32 decoding.

## v1.2 reproduction

Compare raw latent tensor hashes, uncompressed RGB and PCM on the same prompts, references and seed. Also record worst-rank memory headroom, per-node thermal events and live allocation growth after each queue entry. Distinguish a cache release from a change in live tensor storage. The [integration controls](BENCHMARKS.md) used the same hardware and first frame across drivers. T2V, different frame counts and custom step curves require their own perceptual evaluation.

## v1.1 historical review

Full-speed human approval remains open. The five-second candidate passed matched tests with uncached, three-skip and four-skip controls. The 15-second integration exposed additional pose and occlusion drift. The following scores use the original reference portrait and decoded RGB frames before interpolation or encoding. Missing detections are excluded. Each shot window stays fixed in time.

| Look | Median v1.0 → v1.1 | p10 v1.0 → v1.1 | Eye ratio | Mouth ratio |
|---|---:|---:|---:|---:|
| Cobalt | .5541 → .5404 | .3123 → .2976 | 1.000 | 1.009 |
| Magenta | .6187 → .6067 | .2073 → .3094 | .979 | .997 |
| Chrome | .5518 → .5287 | .2849 → .2172 | 1.027 | .935 |
| White | .7379 → .7317 | .4396 → .4264 | .997 | .992 |
| Laser | .6818 → .6910 | .5580 → .5667 | 1.003 | .999 |

The five-second limits were 0.01 median loss and 0.02 p10 loss per look, with eye and mouth Laplacian ratios between 0.92 and 1.08. Applying the same check to the full-length film flags Cobalt and Magenta median loss, plus Chrome median and p10 loss. Inspect hair across the face during the Magenta turn at 4.40 s and the mirror occluding the Chrome profile at 6.72 s. The same 17 small Chrome faces fell from .5490 to .4948 in median similarity. Full-frame scores do not isolate occlusion from facial changes.

The original stereo PCM cosine was 0.99805. Above 4 kHz the log-mel absolute difference averaged 0.268 dB, with amplitude ratio 1.0313. Onset F1 was 0.9767, with a largest matched offset of 10 ms. Peak-motion frames at all four cuts were unchanged. The candidate retains vocal-like sounds and energy after the requested 14.5 s silence point.

SageAttention uses centred keys, a fixed orthogonal mix and a restored natural-log LSE. C1 rounds QK to INT8 and leaves the probability-value product in BF16. Both recompute audio/text queries in BF16. These operations remain approximate for video, and later layers can affect audio. The exact first-frame claim refers to the held latent and the replaced RGB frame before lossy H.264 encoding.

### Recovery and diagnostics

- Use `--profile v1.0` to restore the legacy BF16 attention, normalization path, expert batching and cache schedule. To force dense BF16 with cache off, use `--no-sparse --cache-steps`.
- Run `--dry-run` to inspect the resolved profile. A diagnostic `--probe-start 2 --limit 2 --decode-probe` executes real steps 0 and 1 first and measures steps 2 and 3. There are four model evaluations, each recorded separately. The probe does not produce a finished film.
- On the v1.0.1 tag, Stage C can raise an attribute error in the RGB first-frame branch after a successful denoising pass. For that tag the clean-clone diagnostic used `--no-replace-frame0`. The v1.1 candidate uses the correct aspect field and checks peer status before the next barrier.
- Check all rank receipts for finite latents, identical separate audio and video hashes, zero new swap-out pages and zero change between the two post-cleanup idle allocations. A numerical check alone cannot sign off the film.

## 1. Historical v1.0 4-Tier Equivalence & Error-Budget Ledger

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
- **Fix**: Pass `--loudnorm` to `unified_resident.py` or `stage_c_decode.py` (which applies calibrated linear gain on `<3 s` clips, or an ordered `-14 / -16 / -18 LUFS` ladder with 192 kHz linked `7:1` compressor + lookahead true-peak limiter targeting `<= -1.5 dBTP` readback from raw float PCM; if calibration refuses delivery, raw `latents_opt.pt`, RGB, and PCM are still preserved), and pass `--trim-tail-dup` when you want exact native frame counts without tail duplication.

### Audio / End-of-Clip Prompt Drift
- **Observation**: At 15 s 720p, MAGI-2's joint audio head can occasionally synthesize rhythmic vocal-like phrasing even when instrumental audio or late-clip silence is requested, and final frames can fade near black.
- **Mitigation**: Validate both native RGB and float PCM streams directly (`--raw` in Stage C or inspect pre-mux outputs) rather than assuming prompt-specified silence or instrumental-only behavior.

## v1.5.0 workflow & delivery checks

For new `1.5-bt709` receipts, require four agreeing rank schedules and
identities, complete final video duration, 1,024-sample AAC cadence with
the defined priming and terminal padding rules, and decoded RGB and PCM
checks. Retain the legacy verification path for `1.4.1` evidence.

A reroll preserves bytes outside the declared RGB writeback and, with
`--audio-policy keep_master`, the entire raw PCM. Lossy H.264/AAC can
change decoded values. Inspect seam MAD and ΔE against the pinned master,
then review motion and sound. A preview is for composition only. A failed
cleanup invalidates the run even after a cancellation vote.

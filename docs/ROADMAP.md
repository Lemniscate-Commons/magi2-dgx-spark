# Roadmap & Research Boundaries (`magi2-4xgb10`)

## Completed — v1.0 (Released 30 December 2026)

All v1.0 architectural milestones are implemented and verified on four GB10 nodes with zero swap-out and zero resident leak:
- [x] **540p 15 s @ 12.5 fps**: `31m 01s → 15m 07s` (`2.05×`, `92.81 GiB` peak, `28.82 GiB` min free).
- [x] **Native 720p 15 s @ 12.5 fps**: **`34m 15s`** (`199,509` tokens, `69.24 GiB/rank` resident, `99.92 GiB` peak, `21.70 GiB` min free, `0` swap, `0 B` leak).
- [x] Single-process resident Stage A (`streaming_qwen_tp4.py`) + Stage B (`flat_shards.py`, `p0_route_fused.py`, `sparse_attn_sm121.py`, `magcache.py`) + Stage C (`stage_c_sp4_decode.py`).

---

## Active — v1.1: Native 720p Attention & Lossless P0 Speedup (Target: `34m 15s → ~20–24 min`)

At native 720p (`199,509` tokens), attention accounts for **66.5%** of active step time (`104.9 s` mean, `152.8 s` on dense steps). v1.1 targets attention and remaining lossless MoE overhead **without breaking MAGI-2's learnable sinks or small-face detail**:

| Priority | Work Item | Verified Gate / Target | Status |
|---|---|---|---|
| **Stage 0 Gate** | Synthetic single-node SM121 microbenchmark of `sageattn_qk_int8_pv_fp8_cuda` (`per_warp`, `fp32+fp32`, `return_lse=True`) at full `S = 199,509` | **PASSED**: `smooth_k=False` achieved **`2.008×`** (`1.903 s/layer`, `76.12 s / 40 layers` vs `152.83 s` BF16; `cos = 0.9999935`, `SNR = 48.50 dB`, `lse max_abs = 0.02610`); `smooth_k=True` achieved **`1.999×`** (`lse max_abs = 0.01536`), `0` overflow, `0` swap | **Gate Passed** |
| **P0 (Lossless)** | Raise `block_s: 100,000 → 200,000` in `p0_route_fused.py` (stops unpacking 1,024 experts twice/layer at 720p) + fused Triton `modality_rms_norm` + single-quant stacked `[shared_gate_up; modality_gate_up]` in `p0_kernels.py` | `-1.5 to -2.0 min` across all active steps; `block_s=200k` bit-exact, fused shared+modality `cos >= 0.9999` | In progress |
| **P1 (Dense Attn)** | Integrate `SageAttention2` (`return_lse=True` + `.contiguous()` Ulysses wrapper + exact BF16 overwrite on the `2,093` audio/text rows) on dense steps | `-4.5 to -6.0 min` at 720p; 5 s paired gate (SFace drop `<= 0.01`, eye/teeth sharpness `[0.92, 1.08]`) | In progress |
| **P2 (Sparse Attn)** | Upgrade `sparse_attn_sm121.py` Triton kernel to `INT8-QK` (+ optional block-transposed `FP8 E4M3 PV`) within SM121's `<99 KiB` shared-memory budget (`num_stages=3`) while preserving exact multimodal masks and native sinks | `-2.0 to -3.1 min` at 720p; `cos >= 0.9992` vs BF16 sparse on identical mask | In progress |
| **P3 (Quality-First Policy)** | **100% mandatory protection for identity reference blocks** (`~130` blocks, ~`+0 s` cost; vs full `--protect-all-refs`), and **protect all 5 tail steps `11–15`** by replacing `[6, 8, 10, 12]` with either 3 skips `[6, 8, 10]` or early-shifted `[4, 6, 8, 10]` (defaulting to conservative 3 skips `[6, 8, 10]` if `idx=4` shows any perceptual regression) | Eliminate late-step small-face softening while staying in `~20–24 min` total | In progress |

---

## Planned — v1.2: Tail-Step Sampling Quality & Higher-Resolution Cascades

Because MAGI-2 uses `video_shift = 7.0`, the 16-step shifted-Euler schedule is heavily front-loaded: step 13 covers `11.8%` (`0.618 → 0.500`), step 14 covers `18.2%` (`0.500 → 0.318`), and **the final step 15 jumps `31.8%` (`0.318 → 0.000`) in a single first-order Euler step**, amplifying $O(h^2)$ truncation error right when eyes, lips, eyelashes, and fine fabrics crystallize.

1. **Zero-Cost 2nd-Order Tail Integrator (`+0 s`)**: Apply non-uniform Adams-Bashforth 2 / DPM-Solver++ 2M multi-step integration on tail steps `13–15` using already-computed velocity fields $(v_{i-1}, v_i)$—zero extra DiT forward passes.
2. **17-Step Tail Split (`+1.3–1.8 min` post-v1.1)**: Split the final `0.318 → 0.000` jump at `t = 0.16`, halving maximum step size and cutting local truncation error by `4×`.
3. **Shift Re-Allocation Study**: Compare `video_shift = 5.5–6.0` vs `7.0` at 720p so early near-zero-delta steps donate budget to late high-frequency detail while keeping step 15 exact BF16 dense.
4. **Temporally Consistent 540p → 720p / 1080p 4-Step Refinement**: Evaluate progressive refinement strictly behind temporal `x-t` shimmer gates and blind A/B review against native 720p.

---

## Explicit NO-GO & Freeze List (Ruled Out by Live Measurement / Source Audit)

To save contributors wasted cycles, the following paths were audited and explicitly **rejected or frozen** on 4× GB10:

| Candidate | Decision | Root Cause |
|---|---|---|
| `comfy_kitchen.sol_attn` & `ck.int8_attention` | **NO-GO** | Missing `LSE` return breaks MAGI-2's learnable sinks (`sigmoid(lse - sinks)`); no native 8:1 GQA; `tau = -4.0` is `~99.997%` dense and regresses sparse steps. |
| FlashInfer `W4A4` / `W4A8` routed MoE | **REJECTED** | Measured slower (`41.44 s` vs `36.67 s` W4A16) and severe quality loss (`23.49 dB` PSNR) on GB10's `273 GB/s` UMA. |
| Double-buffered async `FlatShards` prefetch | **FROZEN** | Synchronous CX7 gather is already only `0.998 s/step` (`0.63%`, `~12.8 s/film`); async requires a second NCCL group, `+2.34–2.84 GiB` extra scratch, and steals SMs from compute-bound attention. |
| Aggressive 2-dense-step `[0, 15]` or 6-skip cache | **REJECTED** | Breaks cross-shot composition, audio synchronization, and small-face fidelity; `15 min` native 720p is physically unrealistic without severe quality degradation. |
| 2-bit QTIP expert compression | **FROZEN** | `FlatShards` already provides `21.70 GiB` free UMA at 720p with zero accuracy loss; 2-bit codebook overhead hurts both quality and bandwidth. |
| Single-GPU `96 GB` workstation as SM121 tuning proxy | **NO-GO** | Cannot host MAGI-2's `287 GB` 4-bit DiT, and `128 MiB` L2 fits an entire 720p KV head (`102 MB`) while GB10's `24 MiB` L2 is `4×` smaller—roofline tuning must run directly on SM121. |

# Roadmap & Research Boundaries (`magi2-4xgb10`)

## Completed — v1.0 (Released 30 December 2026)

All v1.0 architectural milestones are implemented and verified on four GB10 nodes with zero swap-out and zero resident leak:
- [x] **540p 15 s @ 12.5 fps**: `31m 01s → 15m 07s` (`2.05×`, `92.81 GiB` peak, `28.82 GiB` min free).
- [x] **Native 720p 15 s @ 12.5 fps**: **`34m 15s`** (`199,509` tokens, `69.24 GiB/rank` resident, `99.92 GiB` peak, `21.70 GiB` min free, `0` swap, `0 B` leak).
- [x] Single-process resident Stage A (`streaming_qwen_tp4.py`) + Stage B (`flat_shards.py`, `p0_route_fused.py`, `sparse_attn_sm121.py`, `magcache.py`) + Stage C (`stage_c_sp4_decode.py`).

---

## v1.1.0 candidate · full-speed review pending

The five-look, 199,509-token run finished in **30m 46s**, a **10.2%** reduction from v1.0. The original 20–24 minute estimate was missed. This candidate protects the leading identity references, runs corrected SageAttention in 36 layers at steps 2 and 3, uses C1 at 30% retention and permits three cache reuses. Steps 11 through 15 execute in full. See [measurements](BENCHMARKS.md) and [known limitations](ERROR_BUDGET.md).

The five-second dense-schedule reduction regressed Cobalt p10 and the Magenta mouth metric. The full-length runs rejected all-reference protection, 24% retention and a fourth early skip. No new reference assets are part of the release profile.

## v1.2 research target · 25–27 minutes

The next iteration targets 25–27 minutes for the same native benchmark. This is a goal. Candidates for separate experiments are router fusion, alternative sparse kernels, local Chrome face protection and an isolated final-step precision test. Compare each change on matched inputs with independent audio, motion, face and memory checks before combining them. All remain outside v1.1.0.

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

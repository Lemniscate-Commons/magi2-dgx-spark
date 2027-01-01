# Roadmap & Research Boundaries (`magi2-4xgb10`)

## v1.5.0 · Released (2027-01-01)

`v1.5.0` ships bounded Stage-A conditioning reuse, reversible single-shot hard cuts,
multi-take side-by-side review, a strict 30.000 s two-clip join, Chinese prompt
preflight and public examples, optional composition previews, rank-symmetric manual
cancellation, and public four-rank receipt collection and staging checks—while keeping
the v1.4.1 numerical engine and Tier-0 kernels unchanged (verified on four GB10 nodes
with independent cross-family review and human playback sign-off).

Future v1.5.1 work may address workflow and verification defects. New sampling
or attention algorithms require separate evidence for v1.6 or later. Continuous
shot repair, speculative sparse paths and generative enlargement remain outside
the supported contract.

## v1.4.1 · Hardening & Verification Release

Scope covers distributed safety, four-rank provenance, bounded audio calibration, atomic delivery, L0–L5 receipts (including decoded-vs-source RGB fidelity), and public reproduction. Full release verification requires eight paired comparisons with archived hashes plus an anchored clip and all five independent checks; non-numerical post-audit hardening fixes on top of a sealed tree may use a documented three-anchor short reseal exception (`540p 5s quality`, `540p 5s draft`, `720p 2s I2AV`) with zero Tier-0 kernel changes and all five independent checks passing on HEAD. Future editing, caching and 2K work stay outside this scope.

### Historical releases and proposals

## Completed — v1.0 (Released 30 December 2026)

All v1.0 architectural milestones are implemented and verified on four GB10 nodes with zero swap-out and zero resident leak:
- [x] **540p 15 s @ 12.5 fps**: `31m 01s → 15m 07s` (`2.05×`, `92.81 GiB` peak, `28.82 GiB` min free).
- [x] **Native 720p 15 s @ 12.5 fps**: **`34m 15s`** (`199,509` tokens, `69.24 GiB/rank` resident, `99.92 GiB` peak, `21.70 GiB` min free, `0` swap, `0 B` leak).
- [x] Single-process resident Stage A (`streaming_qwen_tp4.py`) + Stage B (`flat_shards.py`, `p0_route_fused.py`, `sparse_attn_sm121.py`, `magcache.py`) + Stage C (`stage_c_sp4_decode.py`).

---

## v1.1.0 · reviewed

The five-look, 199,509-token run finished in **30m 46s**, a **10.2%** reduction from v1.0. The original 20–24 minute estimate was missed. This candidate protects the leading identity references, runs corrected SageAttention in 36 layers at steps 2 and 3, uses C1 at 30% retention and permits three cache reuses. Steps 11 through 15 execute in full. See [measurements](BENCHMARKS.md) and [known limitations](ERROR_BUDGET.md).

The five-second dense-schedule reduction regressed Cobalt p10 and the Magenta mouth metric. The full-length runs rejected all-reference protection, 24% retention and a fourth early skip. No new reference assets are part of the release profile.

## v1.3.0 · Sealed (26m 41s 720p / 8m 35s 540p T2V)

`v1.3.0` crosses inside the 25–27 minute native 720p 7-reference research goal at **26m 41.02s** warm (`-50.76 s` vs `v1.2.0`, `0.6521` fixed 4-look small-face score, `55.08 dB` same-latent mixed VAE) and brings 540p 15 s T2V down to **8m 34.90s** (`-6.66%`) via protected SM121 native INT8 MoE (`IMMA.16832.S8.S8.SAT` on interior steps `2..steps-2`), mixed BF16-conv / FP32-norm SP-4 VAE, 3-phase lockstep UMA hygiene, and an explicit `200,000` padded-token pre-Stage-B guard.

## v1.4.0 · shipped

Quality uses 16 Euler steps. Draft uses paired UniPC2 with 10 evaluations.
Both include BF16 Local-Q and peer-major QK packing and gating. The 720p
seven-image run took 26m 12.56s in Quality and 19m 56.90s in Draft.
Draft can change face detail and timing. The in-loop Grow K=2 experiment was
rejected. Paired stream overlap and interior weight prefetch remain excluded.

## v1.2 · warm reference measurement

The original same-input run took 27m 44s warm, above the 25–27 minute research goal. Router fusion, Path 1A and the protected 36-layer tail are now available. Keep identity, motion, PCM, onset, memory and temperature checks paired with speed. The faster text-only workload has fewer tokens and cannot stand in for this comparison.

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

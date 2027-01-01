# Changelog

## v1.5.0.dev0 (unreleased)

* Added a public four-rank launcher, binary-safe receipt collection, runtime
  inventories and validation of cross-rank schedules and final stream cadence.
* Pinned source shards and codecs, checked encoder assets, hardened split
  recovery and retained self-test failures under optimized Python.
* Added explicit reroll audio policy, preflight checks, seam MAD and CIE76,
  side-by-side review and a second independent Chinese example.
* Preserved preview aspect ratio and propagated cleanup failures. Manual
  cancellation now checks before each new encode.

* Added an opt-in, bounded Stage-A cache, pinned hard-cut rerolls, independent rollback,
  a strict 30-second two-clip join and a Chinese prompt preflight.
* Added optional composition thumbnails and a manual, rank-symmetric queue stop.
  The update also measures protected INT8 routing and the individual Path A phases.
* New media receipts explicitly convert the tagged BT.709 matrix. The read-only
  verification path for pinned 1.4.1 receipts retains its historical conversion.
* Quantization checks every expert in new packs and verifies complete layer seals
  on resume. Existing sampled audits remain historical. No weights are distributed.
* The numerical engine remains on profile v1.4. No change to the solver, routing
  arithmetic, GPU kernels or communication topology.

## v1.4.1 — 2027-01-01

Runtime policy consensus and explicit guards survive Python optimization (`-O`). Each job binds the first image and four-rank weight inventory (including `Wan2.2_VAE.pth` across ranks 0–3), records host memory, preserves raw artifacts if `--loudnorm` rejects delivery, verifies decoded video fidelity against pre-encode RGB plus exact 1024-sample AAC packet cadence (`asetpts=N`), and publishes atomically after four-rank verification. New public request files reproduce the Tokyo Rain and Rainforge inputs. The numerical schedule and Tier-0 kernels stay unchanged on profile v1.4 (full eight-pair + 2 s anchor bit-exact seal completed on `f7cfbac`; final non-numerical hardening fixes verified via a three-anchor short reseal exception). Published timings below belong to earlier revisions.

## v1.4.0 — 2026-12-31

- **Bit-exact systems upgrades (enabled by default in `--profile v1.4`)**:
  - Added async BF16 Local-Q dense attention (`runtime/local_q.py`), overlapping KV `all_gather` with gate projection and Q RMSNorm/RoPE while keeping `SageAttention` on Ulysses (`0`-bit diff vs `v1.3-rc`, safe on empty tiny-sequence Q shards and `sparse_plan=None`).
  - Added peer-major QK/gate Ulysses packing (`qk96.py`, `cx7_ring.py`, `p0_kernels.py`) eliminating large send/receive transposes (`0`-bit diff, `-620 MiB` sparse peak allocation).
  - Added `P1-05` lazy BF16 scratch allocation in `int8_moe.py` (`-304 MiB/call` on default INT8 recipe with dummy `lut` pointer safety and mixed-precision guards).
  - Updated `step_profile.py` with `kv_issue` / `kv_wait` spans folded cleanly into `comm_ms`.
- **Orthogonal presets, paired `UniPC2` `draft` tier & CLI guardrails**:
  - Added `--profile v1.4` with `--preset quality|draft|custom` (`quality` = Euler-16 default, `526` layers; `draft` = paired audio-video `UniPC2` BH2 log-SNR 10-step preview, `400` layers, `runtime/unipc.py`).
  - Replaced all scattered `v1.0–v1.3` string checks with centralized capability tuples (`V14_PROFILES`, `V13_PLUS`, `V12_PLUS`), preserving `rotation12` pre-warm before `post_load` (`0 B` growth), per-job `EP.total_steps` refresh at `denoise()` entry, Euler-only `MagCache` activation (including `--limit < --steps`), hard rejection of `unipc2 + cache_steps` or silent named-preset step overrides, and `comparable_group` receipt stamping.
- **Clean-commit 4×GB10 seal verification (`ba53376`, 5 sessions / 15 clips, `0` swap, `0 B` growth)**:
  - Verified `8/8` cryptographic `0`-bit-diff parity (`latents/video/audio`) across archived `v1.3-rc` and Wave 1–3 baselines, and `gates.py receipt PASS` on flagship 720p 15 s 7-ref Quality.
  - Measured warm times: **720p 15 s 7-ref** `26m 12.56s` Quality (`-28.46 s` vs `v1.3-rc`) / `19m 56.90s` Draft (`-23.89%`); **720p 15 s T2V** `21m 03.58s` / `16m 04.99s` (Tokyo Rain) and `21m 05.53s` / `16m 01.15s` (Clockwork Forge); **540p 15 s 7-ref** `11m 48.48s` / `9m 06.06s`; **540p 15 s T2V** `8m 20.21s` / `6m 23.90s`; plus equal-NFE `Euler-10` controls.
  - Documented rejected Wave 2–3 levers (`Grow K=2`, `18% V-aware`, `EP overlap`, `flat prefetch`, `U16`; `U12` kept experimental).

## v1.3.0 — 2026-12-31

- Promoted protected SM121 native INT8 routed MoE (`runtime/int8_moe.py`, `IMMA.16832.S8.S8.SAT` on interior steps `2..steps-2`, W4A16 on `0, 1, steps-1`, unified pre-Stage-B `200,000` padded-token cap), mixed BF16-conv / FP32-norm SP-4 Wan2.2 VAE (`stage_c_sp4_decode.py`, `55.08 dB` same-latent PSNR), and 3-phase lockstep UMA hygiene (`global_low_memfree`, independent `min_free`, optional-safe `fdatasync/fadvise`, `deps.py` single-install `record_checks`).
- Measured `v1.3-rc` warm times: 720p 15 s 7-ref `26m 41.02s` (`-50.76 s` vs `v1.2.0`), 540p 15 s T2V `8m 34.90s` (`-36.75 s`), 540p 15 s 7-ref `12m 04.23s` (`-38.52 s`), `0` swap, `0 B` resident growth.

## v1.2.0 · Local release candidate

- Added a single-load `--jobs` queue, optional first-frame input, arbitrary reference lists within upstream limits, explicit width, height and frame count, and custom step schedules. Collectives check rank agreement and idle allocations after each request.
- Made Path 1A, IEEE routing with tile 8, and a 36-layer SageAttention tail the default. Retained the v1.0 and v1.1 presets. Release unused CUDA chunks before steps 2, 4 and 15 and after decode, with a low-UMA guard at 6 GiB.
- Checked Comfy Kitchen 0.2.41 against installed files, exposed duplicate metadata, isolated per-rank compiler caches, and verified the NCCL 2.31.2 provider on CUDA 13.0.
- Measured warm generation at 9m 18s for 540p text, 22m 47s for 720p text and 27m 44s for the original 720p guided case. The updated driver reproduced its latents, raw RGB and PCM exactly. See [measurements](docs/BENCHMARKS.md).
- Verified the clean v1.2.0 code on four nodes after the cooling change. The same 720p case took 27m 32s warm (1,651.778 s) and reproduced the original latent file, 189 raw RGB frames and stereo PCM byte for byte. The following 540p text smoke used the same loaded weights. Both idle checkpoints matched the baseline allocation exactly.

## v1.1.0 — 2026-12-30

- Completed full-speed blind human A/B review (`v1.0` holds a slight edge on distant small-face consistency; full-speed perceptual difference is small) and promoted `v1.1.0` as the public release.
- Renamed GitHub repository to `Lemniscate-Commons/magi2-dgx-spark` (node-count agnostic to accommodate future 2-node and 4-node DGX Spark / GB10 configurations).
- The new default ran the 15-second native 720p integration benchmark in 1,845.60 s (30m 46s), a 10.2% wall-time reduction. Chrome and Magenta retain known visibility and identity notes.
- Bound routing to 200,000 rows with the k32wide schedule. Reuse one activation quantization for both shared and modality projections and preserve the ATen reduction order for RMS normalization.
- Add dense SageAttention interiors, exact BF16 audio/text query rows, protected C1 sparse INT8 QK, two identity reference spans and three isolated cache positions. The original BF16 profile remains available through `--profile v1.0`.
- Add real-prefix probe windows, per-component latent digests, per-layer dispatch counts and reference audits. Fix the Stage C first-frame geometry lookup and notify peers of a rank-zero postprocessing failure before the next barrier.
- Reject all-reference protection, four early cache reuses and 24% retention as release presets. The 25–27 minute target belongs to future work.


## v1.0.1 — 2026-12-30 (Independent Audit Patch Release)

Corrective patch resolving all P0/P1 blockers found during independent pre-announcement code, provenance, and documentation review:

- **Runtime fixes (`sm121_magi2_modules.py`, `unified_resident.py`, `stage.py`, `stream_load.py`, `run_unified.sh`)**:
  - Restored `SOURCE / "base"` / staged parent index resolution in `sm121_magi2_modules.build()` (fixing undefined `LAB`).
  - Installed FlashAttention adapter (`sm121_magi2_modules`) before importing `flow` or upstream `inference.*` in `unified_resident.py`.
  - Bound `net.forward = sm.p0.transformer_forward.__get__(net)` with `indirect=True` and `stream_load.advise_magi(root)` immediately after `sm.load()`.
  - Restored per-step `plan.step = cache.step = ep[i].step = idx` advancement, `book.timings(skip)`, attention call-count checks, finite velocity/latent checks, cross-rank latent SHA-256 agreement, zero-swap enforcement (`--allow-swap` opt-out), and `cache.free()`.
  - Fixed Stage C audio layout conversion via `pipe.Magi2Pipeline._decode_audio` (`[S, 2]` float PCM trimmed/padded to exact frame duration), added 25 fps tail-frame duplication (`--trim-tail-dup` opt-out), probe decode support (`--decode-probe`), and frame-0 Lanczos RGB replacement (`--replace-frame0`).
  - Staged `vae/Wan2.2_VAE.pth` on all four ranks in `quant/stage.py` (required for SP-4 strip decoding) while keeping EAR-VAE and audio stats rank-0-only.
  - Resolved `images[aspect]` in `unified_resident.py`, prevented `run_unified.sh` from silently overriding JSON config fields, validated `--run-id`, refused non-empty run directories, and made `MAGI_IO_DIRECT=0` fall back cleanly to buffered `preadv`.
- **Provenance & documentation**:
  - Rewrote adapter/rank-slice/non-fused attention helpers in `p0_kernels.py` cleanly and preserved Apache-2.0 Alibaba Wan Team / SandAI modification notices in `stage_c_sp4_decode.py`, `NOTICE`, and `THIRD_PARTY_LICENSES.md`.
  - Corrected CX7 gather throughput (`19.73 GB/s`, `78.9%` of 200 Gb/s), MoE `k32` schedule name, v1.1 synthetic SA2 gate configs (`smooth_k=False` `2.008×` vs `smooth_k=True` `1.999×`), `MagCache` reduction/extrapolation notes, and `--loudnorm` target (`TP=-1`).
  - Added checkpoint integrity & `weights_only=False` guidance for shard 41 and `ear_vae_44k.pyt`.
- **Tests & CI**:
  - Added static AST undefined-global check (`test_no_undefined_globals`), mocked CPU orchestration test (`test_unified_request_and_mocked_orchestration`), 4-rank media staging test, and git-tracked hygiene scope.

## v1.0.0 — 2026-12-30

- Initial public release of single-process resident 4-node sharded MAGI-2 inference on 4× NVIDIA GB10 (`540p 15 s` in `15m 07s`, native `720p 15 s` in `34m 15s`, `69.24 GiB/rank` resident, `0` new swap-out pages, `0 B` resident leak).

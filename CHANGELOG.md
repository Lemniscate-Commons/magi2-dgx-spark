# Changelog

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

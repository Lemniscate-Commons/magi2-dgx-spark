# MAGI-2 four-node architecture

## v1.5.0 · Public verification & production workflow on the v1.4.1 baseline

Freeze the launch policy before loading. The four workers compare the queues and the weight manifest digest. Supply a separate JSON manifest with schema 1 and a `ranks` object keyed by strings 0 through 3. Each entry maps every relative path listed by `provenance.expected_files` to its lowercase SHA-256. Pin the JSON bytes independently. The default location is `ep4_ready/weights-v1.json`. A local layer manifest alone leaves the whole-model digest unset and cannot qualify a seal.

Stage A crops from the same snapshot used for encoding. Stage C retains raw and aligned PCM with `--save-artifacts`, applies stereo compression and a latency-compensated limiter on long calibrated clips, then reads AAC back before publication. Each worker votes on recoverable writes and decoder assembly. The cold-to-idle host budget allows 5 GiB for libraries, tokenizer and arenas. Pinned allocations cannot grow. A rank must itself have low free memory and reusable slack to request a collective trim.

## Public receipts

The unified runtime requires **119 files on rank zero and 117 on each
other rank**. Stage the model before hashing. A previous 120/118/118/118
inventory is accepted only with the one additional
`dense_0_1_38_39_mxfp8.safetensors` per rank and its verified digest.
Each staged tree needs Wan. EAR and audio statistics are rank-zero assets.
Per-layer audits and the optional preview decoder stay outside the runtime
inventory. The separate source manifest pins 69 files including all 41 DiT
shards, the base index and config, codecs and raw encoder inputs.

Run the first command locally on each rank with its own `MAGI2_RANK`.
Bring the four parts to a trusted machine and run the second command there.
Check the inventory against trusted staging evidence. Distribute the identical
file and its independently retained SHA-256 to all ranks.

```sh
magi2-collect inventory --root "$MAGI2_MODEL_DIR" --rank "$MAGI2_RANK" --out "part$MAGI2_RANK.json"
magi2-collect merge-inventory --parts part0.json part1.json part2.json part3.json --out weights.json
```

Use a clean checkout or a `git archive` export of a commit. Each node needs
a fresh rank-local output path. Launch on all four nodes with the same
`--run-id`, `--weight-manifest`, `--weight-sha256`, `--save-artifacts` and
`--loudnorm`. The launcher records its own rank, source commit, manifest
pin, child exit status and result and step digests in `launch-rankN.json`.
`config_sha256` retains the schedule fingerprint. Generation, execution and
delivery digests are separate. Media identity uses ordered roles and content,
so absolute paths can differ across ranks.

Keep rank zero's full session as `R0`. Bring each other session's
`launch-rankN.json`, `result-rankN.json` and `steps-rankN.json` to a separate
directory `R1`, `R2` or `R3`. Preserve bytes, subdirectories and filenames.
For `--jobs` the launch records are at the session root and the result and
step files are in the job subdirectory. Add `--job "$JOB"` to collect each
completed job. Omit that flag for `--config`.

```sh
magi2-collect collect --ranks "$R0" "$R1" "$R2" "$R3" \
  --commit "$COMMIT" --weight-sha256 "$WEIGHT_PIN" --issue
```

Collection checks all four records and publishes `launch.json` in the rank-zero
job directory. The core collector uses only the Python standard library.
`--issue` requires runtime and test extras including PyAV. It issues a write-once
receipt and rechecks L0–L5. To split those operations, omit `--issue` and run
`magi2-issue "$JOB_DIR" --commit "$COMMIT" --weight-sha256 "$WEIGHT_PIN"` once.
Store the printed receipt hash separately and verify on the issuing media stack.

```sh
python -B -m magi2_gb10.runtime.receipt "$JOB_DIR" --commit "$COMMIT" \
  --weight-sha256 "$WEIGHT_PIN" --receipt-sha256 "$RECEIPT_PIN"
```

Keep original files in binary form. Adding a final newline changes a digest.
An operator must still trust the source tree, the launcher and the inventory
at collection time. The hashes detect later changes.

### Historical implementations

## v1.3 protected INT8 MoE, mixed BF16-conv SP-4 VAE & lockstep UMA hygiene

`v1.3` keeps the `v1.2` single-process resident model (`69.24 GiB/rank`), `FlatShards` dense weight sharding, and attention schedule unchanged, while adding three production runtime modules without monkey-patching:

- **Protected SM121 INT8 MoE (`runtime/int8_moe.py`)**: Dispatched inside `EP.forward` when `moe_precision == "int8"` on interior steps `2 <= step <= total_steps - 2` (requires IEEE tile-8 indirect routing). Boundary steps `0`, `1`, and `total_steps - 1` execute fused W4A16 (`p0_route_fused.py`). `gate_up` quantizes activations per-row and weights per-channel to INT8 with FP32 scales and FP32 `SwiGLU7` clamping; `down` uses `K64` absmax INT8, lowering both GEMMs to native SM121 `IMMA.16832.S8.S8.SAT`. Before Step 0, `unified_resident.py` checks rank consensus on `seq.total` and enforces `MAX_INT8_MOE_TOKENS = 200,000` (`validate_int8_moe_tokens`); pass `--profile v1.2` or `--moe-precision w4a16` for longer sequences.
- **Mixed BF16-conv / FP32-norm SP-4 `Wan2.2_VAE` (`runtime/stage_c_sp4_decode.py`)**: When `vae_dtype == "bf16_conv"` (`mixed=True`), forward hooks cast `Conv2d`/`Conv3d` inputs and weights to BF16 and upcast convolution outputs back to FP32, while verifying `RMSNorm` inputs and weights remain FP32 (`residual` paths, temporal `feat_cache`, global attention, and SP-4 strip assembly stay FP32). Per-latent finiteness flags are accumulated on device and reduced once after the decode loop (`host_finite_syncs = 1`).
- **3-phase lockstep UMA hygiene & telemetry (`unified_resident.py`, `job_spec.py`, `telemetry.py`)**: Synchronizes allocator trims after Stage A, Stage B, and Stage C (`post_stage_a`, `post_stage_b`, `post_stage_c`), checks cluster-wide `min(MemFree)` and `max(reserved - allocated)` on every step (`lockstep_cleanup_reason`: triggers `global_low_memfree` when `min MemFree < 8 GiB` and `max slack > 2 GiB`), tracks `min_free` independently of `MemAvailable` in `Trace.observe`, and flushes only written rank-0 artifacts via `fdatasync` + `POSIX_FADV_DONTNEED`.

## v1.2 resident queue

A single four-rank process group and one sharded DiT serve the ordered queue. Rank zero handles private media. All workers validate the same request structure, sampling policy and prompts before loading the weights. Per-request objects leave scope before checking the model storage addresses and allocated CUDA bytes against the post-load checkpoint. Reserved CUDA memory and Linux MemAvailable are reported independently.

For text-only generation the first temporal block is noisy, the solver updates it, and decode leaves the first RGB frame alone. For an image anchor the latent and RGB checks apply. Each request builds a fresh sequence and mask. Path 1A uses centered keys, a cached rotation, INT8 QK, BF16 PV and an exact dense audio/text path. The default router uses IEEE arithmetic with a tile of 8. Final-step SageAttention applies only to layers 2 through 37.

In the 16-step preset the allocator releases unused blocks before steps 2, 4 and 15 and after Stage C. A guard below 6 GiB of available system RAM may add a release. The transition log includes timing and allocator bytes before and after each release. No persistent compiler cache is cleared.

## v1.1 policy in the unified runner

One NCCL group executes all stages. Dense shards still use synchronous flat gathers. `--profile v1.0` selects the historical route and normalization code. The v1.1 path sets `k32wide`, a maximum routing slice of 200,000 rows and paired MXFP8 projections. The 199,512 padded rows fit one expert pass.

`mask_layout.py` constructs little-endian protection bits on the CPU. `SparsePlan` expands those same bits on the accelerator. For video queries, the union of the first two portrait spans is mandatory. Later references own at least 12 distinct blocks each when available. The selector then reserves up to 32 additional unprotected reference blocks. Shared edge blocks count once toward quotas and still protect both references for self-attention. The benchmark needs at most 526 of its 935 selected blocks. Requests without reference images use the ordinary local and first-frame rules.

SageAttention runs on dense interior layers only. On sparse steps the C1 kernel centres each 64-key block separately, restoring each block's mean term before softmax. A conservative exponent bound controls dispatch to online softmax. The kernel always replaces audio/text query rows with a BF16 dense computation. The 16-step run permits isolated residual reuse at 6, 8 and 10. See [the error budget](ERROR_BUDGET.md).

## Historical v1.0 implementation


## 1. Hardware Constraints & Why Single-Process Resident Execution Matters

Each NVIDIA DGX Spark (GB10, Blackwell SM 12.1, `aarch64`) exposes a single unified memory pool (**121.63 GiB** reported by Linux `MemTotal`, **273 GB/s** LPDDR5X bandwidth). CUDA allocations, pinned buffers, NCCL rings, and the Linux page cache all draw from that same pool—memory free on another node cannot cover a local allocation spike.

The original v0 launcher isolated Stage A, Stage B, and Stage C across three separate processes (`scripts/run_benchmark_540p.sh`, retained as a reference control). That avoided peak overlap at 540p 2–5 s, but left `85.34 GiB/rank` of DiT weights on every node—too tight for 15-second native 720p (`199,509` tokens) without triggering Linux swap-out (`pswpout > 0`).

**v1.0 (`unified_resident.py` / `scripts/run_unified.sh`)** runs the entire Stage A → Stage B → Stage C pipeline inside **one persistent four-rank NCCL world** while holding only **69.24 GiB/rank** of resident DiT state, leaving **21.70 GiB** minimum available UMA even at the peak of native 720p 15-second generation—with **zero swap-out pages and zero bytes leaked** between stages.

```mermaid
flowchart LR
    L["Load Once (17.8 s)<br/>O_DIRECT 69.24 GiB/rank<br/>EP-4 NVFP4 + 1/4 Sharded Dense"]
    A["Stage A (30.9 s)<br/>2-Layer Streaming BF16 Qwen TP-4<br/>+ Rank-0 Encoder-Only Wan2.2 VAE"]
    B["Stage B (13.4m 540p / 32.0m 720p)<br/>FlatShards + Fused W4A16 MoE<br/>+ Sparse SM121 Attn + MagCache"]
    C["Stage C (39.3 s 540p / 67.7 s 720p)<br/>SP-4 Wan2.2 VAE FP32 Strips<br/>+ Rank-0 EAR-VAE + FFmpeg Mux"]
    I["Hot-Idle (69.27 GiB/rank)<br/>0 B Leak · 0 Swap"]
    L --> A --> B --> C --> I
```

## 2. MAGI-2 Model Geometry & Weight Partitioning

SandAI's MAGI-2 is a **482B** total / **~27B** active joint video-audio DiT:
- **40 transformer blocks**: 4 dense BF16 boundary layers (`0, 1, 38, 39`) + 36 MoE layers (`2..37`).
- **Attention**: `64` query heads / `8` KV heads (8:1 GQA), head dimension `128`, 96-dim FourierRoPE, plus **learnable per-head virtual attention sinks** (`out * sigmoid(lse - sinks[h])`) which strictly require an exact log-sum-exp (`LSE`) return from any attention kernel.
- **MoE (`layers 2..37`)**: `16` MoE heads × `256` experts/head (`top-8` routing). Under EP-4, each rank exclusively owns `4` MoE heads = **`1,024` local NVFP4 experts per layer** (`60.750 GiB/rank`, unchanged across ranks).
- **Codecs**: `Wan2.2_VAE` (48 latent channels, temporal/spatial stride `[4, 16, 16]`, video `shift = 7.0`) and `EAR-VAE` (44.1 kHz stereo audio, audio `shift = 3.0`).

### 4-Node Bit-Exact Dense Weight Sharding (`FlatShards`, `runtime/flat_shards.py`)

Previously, every rank kept an identical copy of the `964` non-expert dense tensors (`pre_adapter`, layers `0..39` attention/MLP/split/merge/shared/modality/mHC/norms, and `post_adapter`) totaling **`26,099,877,376` bytes (`24.307 GiB`)**.

`FlatShards` (`--shard-dense`, enabled by default in v1.0) partitions all `964` tensors across `42` execution groups (`pre`, `0..39`, `post`):
1. Every group packs its tensors at 16-byte alignment (`unit = align(group_bytes, 64) // 4`; actual padding across all 42 groups = `0` bytes).
2. During `O_DIRECT` streaming (`runtime/stream_load.py`), each rank intersects every safetensors payload with `[rank * unit, (rank + 1) * unit)` *before* issuing disk I/O—non-owned bytes are never materialized on the host or GPU.
3. Each rank owns `6,524,969,344` bytes (`6.077 GiB`) of dense shards plus one reusable `2,510,441,920`-byte (`2.338 GiB`) scratch buffer sized to the largest boundary layer (`layers 0, 1, 38, 39`). All parameter views alias offsets inside this single scratch buffer.
4. Before entering group `g`, `FlatShards.enter(g)` issues a synchronous `dist.all_gather_into_tensor` over the 200 GbE CX7 ring (`998 ms` per 42-group full step = **`0.63%`** of a 720p step; `179–232 ms` per 4-group skipped step).
5. **Crucial accuracy win**: because dense weights shrink by **`-16.104 GiB/rank`** (`85.339 → 69.236 GiB`), all 4 boundary layers (`0, 1, 38, 39`) and all 36 `split_linear` projections stay in **original lossless BF16** rather than sacrificing accuracy to MXFP8 boundary quantization.

| Component | Quantization / Format | Replicated (GiB/rank) | Sharded v1.0 (GiB/rank) | Saved (GiB/rank) |
|---|---|---:|---:|---:|
| Local NVFP4 experts (EP-4, 4 heads) | NVFP4 E2M1 + FP8 block-16 + FP32 global | 60.750 | 60.750 | 0.000 |
| Boundary layers `0, 1, 38, 39` (Attn + MLP) | **Original BF16** | 9.299 | 2.325 | 6.975 |
| `36 × split_linear` | **Original BF16** | 3.375 | 0.844 | 2.531 |
| `36 ×` Attn + Modality + Merge + Shared | MXFP8 E4M3 (swizzled `128×4` E8M0) | 10.930 | 2.733 | 8.198 |
| Adapters, mHC, local FP32 router, norms | Source BF16 / FP32 | 0.985 | 0.246 | 0.739 |
| **Owned weights subtotal** | — | **85.339** | **66.898** | **18.442** |
| Reusable gather scratch buffer | `uint8` (`max` boundary layer) | 0.000 | +2.338 | -2.338 |
| **Total resident DiT footprint** | — | **85.339** | **69.236** | **16.104** |

## 3. Stage A · Same-Process 2-Layer Streaming BF16 Qwen3.5-27B TP-4 (`runtime/streaming_qwen_tp4.py`)

Keeping the `69.24 GiB` DiT resident leaves ~`52 GiB` of UMA headroom before Stage B activations. Rather than loading all `64` layers of Qwen3.5-27B simultaneously (`~13.05 GiB/rank` + KV/hidden spikes), Stage A executes inside the resident process:
- Builds Qwen3.5-27B TP-4 layer shells on `meta` and streams **only 2 BF16 transformer layers at a time** from local safetensors via zero-`mmap` `preadv` + `POSIX_FADV_DONTNEED`, freeing each layer pair immediately after forward execution.
- Runs the visual tower identically across TP-4 and releases all Qwen buffers before media encoding.
- On rank 0, loads **encoder-only `Wan2.2_VAE`** (`encoder.*` + `conv1.*` = `~0.41 GiB` FP32, skipping the `2.22 GiB` decoder) to encode the first frame and reference images, plus `EAR-VAE` for any audio references, then broadcasts the condition bundle over NCCL.
- Result: Stage A drops from `121.34 s` (process startup + cold load + exit) to **`30.26–30.95 s` (`4.0×`)** with **`max_abs = 0.0`** bit-exact equivalence to standalone TP-4 encoding and only `72.27 GiB` CUDA allocation peak (`88.60 GiB` system peak).

## 4. Stage B · Compute Kernels, Sparse Attention & `MagCache`

### Fused Triton W4A16 MoE (`runtime/p0_route_fused.py`)
The v0 MoE path unpacked NVFP4 expert weights into temporary buffers, ran separate `gate_up` projections into large intermediate tensors, applied `SwiGLU7`, then ran `down` and scattered outputs.
- **v1.0 fused path**:
  1. Computes exact FP32 routing (`bmm` + sigmoid + bias + top-8 + renormalization; identical indices and probabilities to the reference `einsum`).
  2. Groups routed tokens per expert inside sequence blocks (`block_s = 100,000` in v1.0; `1` block at 540p `112,728`, `2` blocks at 720p `199,512`), unpacking each 8-expert tile **once** into a bounded workspace.
  3. Launches a fused Triton `gate_up + SwiGLU7` kernel (`BLOCK_K = 32`, `num_stages = 3`, `schedule="k32"`, `indirect=True`) with zero intermediate `gate/up` allocation, followed by a direct-write `down` GEMM and conflict-free gather (`min_cos = 0.999999998` vs unfused W4A16; `2.023×` single-layer routed speedup at `199,512` tokens).

### Fused SM121 Pre/Post/mHC Kernels (`runtime/p0_kernels.py`)
Triton kernels fuse 4-stream manifold-constrained hyper-connection (`mHC`) mixing with 20 Sinkhorn-Knopp iterations, RMSNorm + QK-Norm + 96-dim FourierRoPE, SwiGLU7, and in-place residual updates. Outer dense MLPs (`layers 0, 1, 38, 39`) chunk rows to cap peak activation memory.

### Multimodal-Protected Branchless SM121 Block-Sparse Attention (`runtime/sparse_attn_sm121.py`)
At `199,509` tokens (720p 15 s), full FlashAttention accounts for `152.8 s/step` (`>70%` of a dense step).
- **Schedule**: Dense full attention on steps `[0, 1, 2, 3, 15]` (protects early global layout and final high-frequency refinement); `30%` block-sparse (`64`-token blocks, selecting `935 / 3,118` KV blocks per query block at 720p) on middle steps `[4..14]`.
- **Mandatory Hard Protections**:
  1. **Audio & Text queries (`100%` dense BF16)**: Every audio and text row computes exact full-sequence FlashAttention with zero approximation (verified bit-identical across all 16 Ulysses heads).
  2. **First-frame I2V anchor**: Always retained in every video query's KV mask.
  3. **Local temporal window `[t-1, t+1]`**: Preserves continuous motion and transitions.
  4. **Reference image spans**: Protected quota (with optional `--protect-all-refs` flag for 100% reference retention).
  5. **Native virtual attention sinks**: The branchless Triton sparse kernel computes exact online softmax `LSE` and applies MAGI-2's `sigmoid(lse - sinks[h])` scaling natively.

### FP8 Log-SNR Secant `MagCache` (`runtime/magcache.py`, `runtime/snapshot.py`, `runtime/flow.py`)
Independent Apache-2.0 implementation of residual step caching with multimodal safety firewalls:
- **Layer-0 probe gating**: On candidate skip steps (v1.0 default `[6, 8, 10, 12]`), all 4 ranks evaluate `pre_adapter + Layer 0`, accumulate per-modality squared norms globally via `dist.all_reduce(stats)`, compute `budget = max(rel, video_err, audio_err)` locally, verify unanimous rank agreement via a second `dist.all_reduce(flag)`, and skip layers `1..38` only when below `thresh` (`0.11`). Skipped steps still execute Layer 39 + `post_adapter` (`6.35 s` vs `117.39 s` at 720p).
- **Hard firewalls**: Early/late steps `[0, 1, 2, 3, 14, 15]` are never skipped; `max_consec = 1` forbids consecutive skips.
- **FP8 block-scaled residual snapshots (`snapshot.py`)**: Video velocity residuals are stored in FP8 E4M3 with 128-element FP32 block scales while audio/text tails stay in BF16—saving **`3.32 GiB/rank`** at 720p vs three full BF16 snapshots.
- **Log-SNR secant extrapolation**: Extrapolates skipped **generated video rows** along `log((1 - t) / t)` (`alpha = 0.80`, ratio cap `2.0`), while held first-frame anchor, reference, audio, and text rows use scalar scaling without secant extrapolation, paired with a `0.70` video-only secant correction on the first active step after a skip.

## 5. Stage C · 4-Node SP-4 `Wan2.2_VAE FP32` Strip Decoder (`runtime/stage_c_sp4_decode.py`)

Decoding `189` native 720p frames in FP32 on a single rank takes `>150 s` and risks a multi-GiB `torch.cat` spike while DiT weights remain resident.
- **Exact Receptive-Field Partitioning**:
  1. All 4 ranks load decoder-only `Wan2.2_VAE` (`conv2` + `decoder`, `2.22 GiB` FP32) and replicate `conv1 → middle (global AttentionBlock) → upsamples[0]` at the coarse `2×` spatial grid `(H1, W1) = (2*H_lat, 2*W_lat)` (`80×45` → `160×90` at 720p).
  2. The longer spatial axis (`H1` for 9:16 portrait, `W1` for 16:9 landscape) splits into 4 load-balanced core strips (`[46, 34, 34, 46]` rows at 720p; `[34, 22, 22, 34]` at 540p) so edge ranks (1 halo) carry wider cores than interior ranks (2 halos).
  3. Each strip includes an exact **`HALO_H1 = 12`** receptive-field margin derived analytically from `head (1)` + `upsamples[3] (6)` + `upsamples[2] (4+6)` + `upsamples[1] (6+6)`. Zero inter-rank communication is needed inside the decoder layers, and temporal `feat_cache` stays strictly rank-local.
  4. Each latent frame (`1` RGB frame for `t=0`, `4` RGB frames thereafter) is immediately trimmed, checked for finiteness across ranks, converted to `uint8`, and gathered via ring `dist.all_gather` to rank 0 directly into a preallocated NumPy frame array.
- **Result**: `67.70 s` at 720p (`39.27 s` at 540p), **`PSNR = 72.68 dB`** vs single-node FP32 (`99.58–99.65%` exact channels, `100% <= 1/255`, max seam error `1` gray level), and `0 B` resident growth after cleanup.

## 6. Switchless 200 GbE ConnectX-7 Ring (`runtime/cx7_ring.py`)

- **Control plane**: 10 GbE Ethernet (`enP7s7`) carries PyTorch rendezvous and Gloo metadata.
- **Data plane**: Dual-port ConnectX-7 adapters connect ranks `(0—1—2—3—0)` in a physical switchless ring (`~24 GB/s` per link). Because diagonal pairs `(0, 2)` and `(1, 3)` have no direct link:
  - Sequence/head Ulysses `all_to_all` executes in two ring hops (neighbors + half-diagonal payload forwarded on hop 2).
  - `FlatShards` weight gathers and SP-4 `uint8` strip gathers strictly use NCCL ring `all_gather`, avoiding diagonal P2P stalls.

## 7. Failure Boundaries & Safety Contracts

- **Zero-swap contract**: `runtime/telemetry.py` samples `/proc/meminfo` and `/proc/vmstat` every `50 ms`; `unified_resident.py` enforces `delta pswpout == 0` across all four ranks after every phase (override only with `--allow-swap`).
- **Pointer-stability contract**: `unified_resident.py` hashes owned tensor `(data_ptr, nbytes)` fingerprints after load, Stage A, Stage B, and Stage C; any unexpected reallocation fails fast.
- **Clean staging**: `scripts/stage_ep4_cluster.py` stages `vae/Wan2.2_VAE.pth` onto all four ranks (required for SP-4 decoding) while keeping EAR-VAE and audio stats rank-0-only, refuses conflicting existing targets, validates prefix SHA-256 before resuming `.part` files, and requires separate user verification of shard 41 and `ear_vae_44k.pyt`.
- **Direct I/O fallback**: On filesystems without `O_DIRECT` support, set `MAGI_IO_DIRECT=0` before launch (`cluster.example.env` preserves caller exports and `stream_load.py` logs a warning while falling back to buffered `preadv`).
- **Legacy 3-process reference**: `scripts/run_benchmark_540p.sh --run-id <id>` (`stage_a_encode_tp4.py` → `stage_b_dit_ep4.py` → `stage_c_decode.py`) remains intact as a process-isolated reference control.

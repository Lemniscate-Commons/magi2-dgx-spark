# Architecture

## Why three processes

Each GB10 has a single unified memory pool. Linux reported 121.63 GiB per node. CUDA tensors, pinned pages, communication buffers and the filesystem cache compete for those pages. The four nodes partition work explicitly. Free memory on a peer cannot absorb an allocation on the local GPU.

| Phase | Placement | Lifetime and handoff |
|---|---|---|
| A · condition | Qwen3.5-27B TP4, visual tower on all ranks | Rank 0 prepares processor inputs. After the text model is released it encodes media and atomically publishes `cond.pt`. |
| B · denoise | One local GPU per node, SP4 and EP4 | Rank 0 broadcasts conditions. Each rank loads its own expert weights and the replicated projections. Rank 0 saves finite latents after 16 steps. |
| C · decode | Rank 0 | Decode video, release the VAE, decode stereo audio, trim or pad to frame duration and mux with FFmpeg. |

The launcher synchronizes all four parents with a short-lived Gloo child after each distributed world exits. Ports MASTER_PORT+1 and +2 are reserved for these barriers. Per-rank outputs live on local storage. Only rank 0 needs the first frame. The launcher uses absolute paths and rejects reuse of a run directory.

### A · Encode and exit

The packer builds Qwen on the meta device and partitions fused projections inside each Q/K/V field. Vocabulary partitions mask out-of-range tokens before an all-reduce. Row-parallel projections add a replicated bias once after reduction. The visual tower also splits attention heads. The 27B source stores selected linear-attention parameters in FP32. Runtime casting follows the BF16 reference. Net encoder weights are 13,050,605,624 bytes per rank. The packer checks parameter names, shapes, source dtypes and file size.

The upstream processor defines visual placeholders and the prompt suffix. Stage A disables prompt enhancement and loads only local assets. Wan2.2 VAE FP32 encodes the first frame and visual references. Audio references use EAR-VAE. Stage B checks geometry against the saved request, uses separate video and audio noise streams and verifies that the first latent frame is unchanged.

### B · Mixed precision and rank layout

The 41-shard DiT index contains 856 source keys. Layers 2 through 37 contain 16 MoE heads with 256 experts each. Each rank stores four heads, or 1,024 experts per layer. Shards 1, 2, 3, 40 and 41 remain in their original precision. The CPU packer writes a shared file and four rank files per MoE layer. Extraction saves a separate BF16 copy of the 8,192 × 6,144 split projection. Only the local expert file enters each rank directory.

| Component | Representation | Reason |
|---|---|---|
| Expert gate/up and down | NVFP4 E2M1, 16-value blocks | One FP32 global scale per expert, FP8 E4M3 block scales. Compare divisors 4 and 6 by squared error and keep 6 on ties. |
| Selected attention, merge, shared and modality projections | MXFP8 E4M3 with block-32 E8M0 scales | Swizzled 128 × 4 scale layout for hardware GEMM |
| split_linear | BF16 default, optional MXFP8 | Preserve the projection feeding expert selection |
| Router, sinks, gate, mHC, norms and outer layers | Source precision | Preserve sensitive operations and avoid changing the boundary layers |

The BF16 split configuration holds 91,632,567,808 bytes (85.34 GiB) per rank. MXFP8 split holds 89,877,251,584 bytes (83.71 GiB). These counts exclude activations, allocator reserves and host overhead. Native packing stores the even element in the high nibble. FlashInfer uses an asymmetric probe to detect its required order, swaps once at load when necessary and compensates in hybrid A16 lookup.

### Loading and execution

The loader constructs the model on meta, validates contiguous safetensors offsets, shapes, byte counts, dtypes and key coverage, then streams directly into the final tensors. Two aligned 64 MiB pinned buffers alternate behind CUDA events. A background reader uses parallel preadv operations. Large interior reads use O_DIRECT. Small tails and boundary reads use a buffered descriptor. File-specific DONTNEED hints reduce page-cache pressure. For filesystems without direct I/O set `MAGI_IO_DIRECT=0` before launching and record the change.

The four outer dense MLPs process 2,048-row chunks. Triton kernels fuse SwiGLU, four-stream mHC mixing, 20 Sinkhorn iterations and in-place residual writeback across several launches. Fused QK normalization and the first 96 rotary dimensions feed a single QKV exchange. Native GQA uses 64 query heads and eight KV heads with head dimension 128. Log-sum-exp enables the attention sink scaling. The optional KV gather remains an experimental control.

The default MoE path groups routes by expert on the GPU, transfers 64 boundary values per block of up to 65,536 tokens and processes at most 32,768 routes per batch. A 16-expert workspace bounds unpacking. PyTorch grouped BF16 GEMM follows Triton unpacking. A gather kernel combines the top eight routes without atomic accumulation. The Triton grouped alternative is retained in the parity test. W4A4 uses FlashInfer grouped GEMM and additional activation packing.

### Switchless network

The 10 GbE interface carries rendezvous and Gloo traffic. The data plane uses dual-port ConnectX-7 adapters in physical cycle order. Configure the actual RDMA device names on each host. Host NIC names and RDMA HCA names can differ.

For a rank r the adjacent peers are (r+1) and (r+3) modulo four. Rank (r+2) has no direct link. The first exchange delivers both neighbor slices plus half a diagonal payload to each neighbor. The second exchange forwards both halves. The receiver restores row order before converting sequence shards to head shards. The inverse operation uses the same communication primitive. Verify both directions using the communication benchmark before interpreting a timing result.

### C · Output semantics

Wan2.2 VAE in FP32 is the default. TurboVAED supports BF16 and FP32 comparisons. Frames are rounded to uint8 in chunks and encoded as BT.709 H.264, CRF 14, with 44.1 kHz stereo AAC. At 25 fps the upstream tail rule adds a duplicate frame. Pass `--trim-tail-dup` to Stage C when the native duration is already correct, as in the five-second measurement. Use `--raw` for local RGB and PCM comparisons. Never commit generated files or inputs.

## Failure boundaries

- An incomplete or incompatible source index fails before loading the DiT. Validate the missing external digest for shard 41 against a trusted distribution separately.
- Stage once per rank with one writer per destination. A completed conflicting file is refused. Interrupted copies resume only after the prefix matches.
- A missing rank, bad interface or incompatible NCCL installation may leave peers waiting until timeout. Keep all phase logs and restart with a fresh run ID after diagnosis.
- For batch work, pass `--cond-list` to Stage B with distinct tags and compatible weight layouts. A probe stops after two steps and produces no completed video. Memory counters in a multi-job process must be differenced at job boundaries.

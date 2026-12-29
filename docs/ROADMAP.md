# Experiments and acceptance criteria

The current baseline is W4A16 with a BF16 split, direct reads and Wan FP32 decode. Figures below are design targets or estimates. See [measurements](BENCHMARKS.md) for completed runs.

## 1. Establish the 540p baseline

Run the supplied I2AV configuration at 25 fps. Preserve seed, reference policy and duration, then compare a matched 720p run. Capture end-to-end wall time, each phase, valid tokens, worst-node memory, swap deltas, native frames and audio length. The 540p preset produces 512 × 896 or 896 × 512. Record actual dimensions.

Test a LightX2V-inspired progressive 540p → 720p schedule and a separate RIFE interpolation pass. **2.27×** is a target for the complete pipeline. Include refinement, interpolation, decoding and mux costs. Compare motion boundaries, temporal artifacts, audio alignment and fine detail against native 720p. Identify interpolated frames explicitly.

## 2. Batch and cross-job residency

Stage B can already consume a condition list under one load. Measure cold and warm runs separately before adding longer-lived processes.

- Stream two BF16 Qwen3.5 layers at a time in the same process, targeting about **3.23 GiB** of working storage. Compare hidden states and visual features with TP4 encode-and-exit. Include staging buffers in peak measurements.
- Partition Wan2.2 VAE into exact strips over four ranks. Determine the required spatial halo and temporal context, verify edge pixels and seams, then stream uint8 output into the encoder.
- Chunk PreAdapter and PostAdapter operations without changing modality order, rotary coordinates, padding or scatter destinations.
- Evaluate modality-aware weight placement and local router slices. The **4.65–9.54 GiB per-rank reduction** is a planning estimate. Test mixed-modality ranks and the worst imbalance, including migration and synchronization costs.

Require bounded memory across consecutive jobs, cancellation recovery, deterministic isolation of seeds and conditions, and no new swap-out. Retain process separation as the reference.

## 3. Blackwell kernel research

1. Evaluate SM120 and SM121 NVFP4 attention with explicit checks for GQA, 96-dimensional RoPE, FP32 sinks and LSE accuracy. Record actual instruction and kernel selection on each architecture.
2. Compare row-major NVFP4 MoE with the current swizzled storage and W4A16. Time quantization, padding, rearrangement, GEMM and reduction independently. Confirm nibble order with asymmetric values.
3. Evaluate LightX2V-style multimodal sparse Sage2 with dense conditioning and protected audio/text paths. Check cross-modal alignment and quality at each sparsity level.
4. Prototype a single-pass four-stream mHC CUDA kernel. Compare output against the 20-iteration reference across uneven sequence lengths and measure register pressure and occupancy.

Promote a backend only after layer replay, a controlled end-to-end comparison and human review. Higher nominal arithmetic throughput alone cannot establish a win.

## 4. Longer sequences and native 1080p

Test evenly interleaved O_DIRECT NVMe hybrid streaming with explicit prefetch deadlines and a bounded staging area. Track read amplification, cold and warm throughput, stalls, CUDA free memory and swap. Begin with two-step capacity probes before a complete sequence.

Study native 1080p FourierRope coordinate handling and a four-step refinement pass. Validate positional scaling, frame geometry, first-frame preservation and audio length. Compare with native 720p and a simple upscale. No native 1080p result or full 348k-token run has been established.

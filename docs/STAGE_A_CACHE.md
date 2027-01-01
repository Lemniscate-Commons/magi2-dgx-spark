# Optional Stage-A conditioning cache

Pass the same `--cond-cache-dir /private/local/cache` on all four ranks. Only rank zero
uses that path. A fresh installation keeps caching off. The opt-in feature requires
a verified full weight inventory and the matching `--weight-sha256`. Without it,
or with video or audio groups, Stage A runs normally and records a bypass.

Use an empty directory on local storage, readable only by its owner. Cached tensors
contain sensitive conditioning. The format checks corruption, not authenticity.
Reads verify the content envelope before a CPU-only weights-only load. An invalid
entry fails the entire distributed job before TP encoding. Quarantine a damaged
cache directory and use a new one. Do not share it across trust boundaries.

The key covers the exact UTF-8 prompt, ordered image contents and roles, the
first frame, resolved dimensions and frame count, fps, duration, encoder depth,
weight inventory, processor assets and all four encoder environments. It binds
both the TP encoding code and the upstream Wan VAE implementation. Quality and
Draft intentionally share entries when those inputs match. Each job supplies
its current request and seed. Cache data excludes sampling state and output paths.

For supported image and text requests, `stage_a.json` also records
`reroll_request_sha256` even with caching off. This separate fingerprint
lets a reroll verify the request that generated a take.

Writers use an OS lock and atomic publication. The limits `--cond-cache-entries 4`
and `--cond-cache-mib 256` apply to completed entries at insertion. Oversized
entries are skipped. Allow space for one temporary entry. FIFO eviction keeps hits
read-only. Inspect `stage_a.json` for `conditioning_cache`, `cache_key` and
`cache_write`. Verify a cold A, a one-pixel B miss and a hot A before relying on
throughput measurements.

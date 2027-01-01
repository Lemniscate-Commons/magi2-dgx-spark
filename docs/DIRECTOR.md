# Manual controls and recovery

All options are off by default. The active numerical profile remains v1.4.

## Reduced previews

Stage the licensed Turbo VAE separately. Pass `--preview-vae PATH --preview-steps 1 2`
to the unified runner. Step indices start at zero. With `--jobs`, optionally limit
observation to named jobs with `--preview-jobs first second`. Use the same flags
on every rank. Rank zero reads the decoder only after all four ranks report at
least 12 GiB free and 26 GiB available. Otherwise the observation is skipped.

The observer receives detached copies. It estimates the clean image from video
velocity, shrinks the latent plane and decodes up to ten composition thumbnails
under `previews/step-NN/`. Standard portrait inputs yield 288 × 512 thumbnails.
Other aspect ratios scale proportionally with nearest-cell rounding,
up to 32 latent cells on the long edge and 24 on the short edge. A 48 × 48
latent produces a 24 × 24 latent thumbnail. Full-size previews are disabled
during residency. After an attempted decode, including a caught failure,
rank zero advises page eviction for the preview weights. All ranks release
temporary allocations and trim the CUDA cache before the next step. Scores or face
recognition never decide whether to stop. Check the per-rank UMA trace for
low-headroom skips, and `previews.json` for attempted observations. Thumbnail
decode time is included in Stage B. Make quality decisions from the final render.

## Manual cancellation

Pass `--cancel-file PATH` on all ranks. Creating a regular file at the configured
path on any rank requests a stop at the next collective checkpoint. Directories,
symlinks and unreadable marker metadata are invalid. The first vote for each
job happens before Stage A. A marker present then leaves no `stage_a.json`
for that job. Subsequent votes happen at step boundaries. A marker created
during Stage C takes effect before the next job. Stage C finishes normally. The file is owned by the operator and never removed
by the engine. Use a new path for a fresh run.

When the workers agree to cancel, the current job and all later jobs stop.
Already published jobs remain intact. A successful stop returns normally with
four `cancelled-rankN.json` records and no completed-job receipt for that shot.
Use those records and the residency checkpoints to distinguish cancellation
from completed generation. If cleanup, telemetry finalization or flushing fails on any rank, the run fails.

## Packing

New quantizations inspect the cosine floor of every routed expert against the
input BF16 slice. Legacy manifests without `experts_checked_per_projection`
record only historical sampled coverage. A deep seal rehashes the pinned source
and all five packed files. It cannot retroactively turn sampled coverage into
full coverage. The staging dry run remains a size and header check.

Use local storage supporting same-filesystem hard links for durable, exclusive
publication of completed files. Conflicting previous output stops the packer.
Quarantine inconsistent partial files before retrying. Never overwrite a raw
source shard.

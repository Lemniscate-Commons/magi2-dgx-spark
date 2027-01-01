# Reversible hard-cut rerolls

This tool replaces one declared hard-cut shot. It cannot infer seamless cuts,
guarantee motion continuity, or re-record music in sync. Keep the pinned original
and all candidate run receipts. Verification needs the media dependencies in the
runtime and test extras. Commands below use the module from a source checkout.

1. Pin a **completed** native 12.5 fps master using the existing L0–L5 issuer.
   Store its reported SHA-256 separately. Identify consecutive cut boundaries at
   playback speed. Write a prompt scoped to the new shot. Add each desired image
   using `--ref-image PATH`. There are no audio or video reference slots.
2. Plan on rank zero. All ranges use zero-based frames with an exclusive end.
   This example writes 37 frames and generates 41. The four surplus frames are
   discarded. With `--snap 1` both boundaries must still have a unique match.
   Add `--no-frame0-anchor` to omit the first frame. With the default
   `keep_master`, raw PCM remains byte-identical. To replace only the local
   sound, select `--audio-policy crossfade_window --fade-ms 20` (10–40 ms).
3. Copy the plan and jobs JSON to identical paths on all ranks. Run the batch
   command on every node from the checkout with the usual cluster environment.
   It opts into a bounded rank-zero cache. The generated paths refer to the
   original files on rank zero. Pin the resulting complete source receipts,
   one per child, after collecting rank and launcher evidence.
4. Inspect each take and splice into a new sibling directory. Keep the issued
   edit and rollback pins independently. Verify before publishing. Rollback
   copies the four deliverable files of the pinned original into another new
   directory. It never deletes the rejected edit or writes into the source.

```sh
edit() { python -B -m magi2_gb10.runtime.midclip_reroll "$@"; }
edit plan --master "$MASTER" --master-pin "$MASTER_PIN" --prompt shot.txt \
  --start 111 --end 148 --cuts 0,37,73,111,148,189 --resolution 540p \
  --seeds 121,2027,3031 --out plan
edit batch --plan plan --plan-pin "$PLAN_PIN" --run-id take1 \
  --weight-manifest "$MANIFEST" --weight-sha256 "$WEIGHT_PIN" --preset draft
edit splice --plan plan --plan-pin "$PLAN_PIN" --child "$CHILD" \
  --child-pin "$CHILD_PIN" --out option1
edit verify --root option1 --receipt-pin "$EDIT_PIN"
edit rollback --manifest option1/rollback.json --rollback-pin "$ROLLBACK_PIN" --out restored
```

The edit receipt links to both upstream sources and the plan (L0), their rank
evidence and bound seed (L1), exact RGB slice (L2), raw PCM policy (L3),
sample-aligned PCM (L4) and measured H.264/AAC readback (L5). The delivered MP4
is re-encoded. Exterior identity refers to lossless RGB and the PCM array.

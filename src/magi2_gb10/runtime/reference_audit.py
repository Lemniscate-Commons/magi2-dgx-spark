# SPDX-License-Identifier: Apache-2.0
"""Independent interval and actual head-wise selector checks for benchmark clips."""

import hashlib
import torch


def digest(x):
    return hashlib.sha256(memoryview(x.detach().contiguous().cpu().numpy())).hexdigest()


def verify(plan, idx):
    n = plan.video_m
    if not n or idx.shape != (16, plan.nbM, plan.k_sel):
        raise ValueError("Unexpected selector shape")
    intervals = plan.ref_spans
    device = idx.device
    x = torch.arange(plan.nbN, device=device) * 64
    quota = []
    for lo, hi in intervals:
        intersects = (x + 64 > lo) & (x < hi)
        # Count only uniquely owned blocks for a floor. A shared edge belongs to
        # the preceding reference, and a text boundary counts as text first.
        own = (x >= lo) & (x < hi)
        quota.append((intersects, own))
    floors = []
    for head_index, head in enumerate(idx):
        bits = torch.zeros_like(plan.mandatory_mask)
        bits.scatter_(1, head.long(), True)
        if not torch.all(bits.sum(1) == plan.k_sel):
            raise RuntimeError(f"Duplicate KV block in head {head_index}")
        if (plan.mandatory_mask & ~bits).any():
            raise RuntimeError(f"Missing mandatory KV block in head {head_index}")
        if not torch.all(bits[:, plan.ref_col_indices].sum(1) >= plan.ref_floor):
            raise RuntimeError(f"Reference coverage fell below the floor in head {head_index}")
        minimums = []
        for group, (region, own) in enumerate(quota):
            count = bits[:n, region].sum(1)
            unique = bits[:n, own].sum(1)
            if plan.cfg.protect_all_refs or (plan.cfg.protect_id_refs and group < 2):
                if not torch.all(count == region.sum()):
                    raise RuntimeError("Missing protected reference block")
            elif plan.cfg.protect_id_refs:
                if not torch.all(unique >= min(12, int(own.sum()))):
                    raise RuntimeError("Missing look-specific reference block")
            minimums.append([int(count.min()), int(unique.min())])
        if plan.video_dynamic:
            fixed = plan.mandatory_mask[:n, plan.ref_col_indices].sum(1)
            for group, (_, own) in enumerate(quota):
                if plan.cfg.protect_id_refs and group < 2:
                    continue
                fixed += (min(12, int(own.sum())) - plan.mandatory_mask[:n, own].sum(1)).clamp_min(0)
            add = torch.minimum(torch.full_like(fixed, 32), plan.ref_col_indices.numel() - fixed)
            if not torch.all(bits[:n, plan.ref_col_indices].sum(1) >= fixed + add):
                raise RuntimeError("Dynamic reference budget was not used")
        floors.append(minimums)
    return dict(
        verified_heads=len(floors),
        video_query_blocks=n,
        ref_blocks_total_unique=[[int(a.sum()), int(b.sum())] for a, b in quota],
        protected_video_memberships=idx.shape[0] * n * plan.k_sel,
        minima_total_unique=floors,
        idx_sha256=digest(idx),
        unchanged_protection=True,
    )

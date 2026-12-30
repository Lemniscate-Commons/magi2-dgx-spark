# SPDX-License-Identifier: Apache-2.0
"""SM121 dense attention with natural-log sinks and protected query rows."""


def dense_sage(q, k, v, sinks, plan, scale):
    from magi2_gb10.runtime.conditioning_qk import corrected

    if q.shape[1:] != (16, 128) or k.shape[1:] != (2, 128) or scale != 128**-0.5:
        raise ValueError("Only validated MAGI GQA geometry is supported")
    if any(tensor.stride(1) != 128 or tensor.stride(2) != 1 for tensor in (q, k, v)):
        raise ValueError("Invalid Ulysses strides")
    # The per-warp API consumes reordered FP16 tensors. Use one explicit,
    # full-precision centring correction, avoiding a duplicated correction.
    for tensor in (q, k, v):
        if (
            tensor.storage_offset() + sum((n - 1) * st for n, st in zip(tensor.shape, tensor.stride())) + 1
        ) * tensor.element_size() > 2**31:
            raise OverflowError("Unsafe attention input")
    return corrected(q, k, v, sinks, plan.at_start, plan.at_end)

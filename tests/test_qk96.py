"""Check QKV peer layout, empty modalities, gate ordering, BF16 agreement and latency."""

from types import SimpleNamespace
import torch
from magi2_gb10.runtime.sm121_magi2_modules import mag
from magi2_gb10.runtime import qk96


@torch.no_grad()
def main():
    torch.manual_seed(121)
    dev = "cuda"
    for mod, sz in [(1, [12837, 0, 0]), (3, [0, 321, 105]), (3, [8192, 41, 225])]:
        n = sum(sz)
        ctx = mag.ForwardContext(
            torch.repeat_interleave(torch.arange(3), torch.tensor(sz))[torch.randperm(n)].to(dev),
            n,
        )

        def norm():
            m = mag.RMSNorm(128, mod, out_dtype=torch.float32).to(dev)
            m.weight.normal_()
            return m

        att = SimpleNamespace(q_norm=norm(), k_norm=norm())
        raw = torch.randn(n, 10240, device=dev, dtype=torch.bfloat16)
        angle = torch.randn(n, 48, device=dev)
        rope = torch.cat([angle.sin(), angle.cos()], 1)

        def reference():
            q, k, v = raw.view(n, 80, 128).split([64, 8, 8], 1)
            q = mag.apply_rope(att.q_norm(q, sz)[ctx.inv_perm], rope)
            k = mag.apply_rope(att.k_norm(k, sz)[ctx.inv_perm], rope)
            v = v[ctx.inv_perm]
            return torch.cat([z.reshape(n, 4, -1, 128) for z in (q, k, v)], 2)

        def fast():
            return qk96.pack(att, raw, ctx, rope)

        y = reference()
        f = fast()
        match = (f == y).float().mean().item()
        print("QK", sz, "match", match, "max_abs", (y - f).abs().max().item())
        if not (match > 0.9999 and torch.equal(y[:, :, 18:], f[:, :, 18:])):
            raise AssertionError('test_qk96: match > 0.9999 and torch.equal(y[:, :, 18:], f[:, :, 18:])')
        x = raw[:, :8192].contiguous().view(n, 64, 128)
        g = torch.randn(n, 64, device=dev).sigmoid()
        if not (torch.equal(qk96.gate(x, g, ctx), (x[ctx.perm].float() * g[:, :, None]).bfloat16())):
            raise AssertionError('test_qk96: torch.equal(qk96.gate(x, g, ctx), (x[ctx.perm].float() * g[:, :, None]).bfloat16())')
        for fn in (reference, fast):
            a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            a.record()
            for _ in range(5):
                fn()
            b.record()
            b.synchronize()
            print(fn.__name__, a.elapsed_time(b) / 5)
    print("PASS")


if __name__ == "__main__":
    main()

import torch, time
from magi2_gb10.paths import MODEL
from safetensors import safe_open
from magi2_gb10.runtime import sm121_magi2_modules as sm
from magi2_gb10.runtime.unpack_sm121 import unpack


def main():
    p = next((MODEL / "ep4_ready").glob("rank*/quant_46/layer_02/rank*_moe_nvfp4.safetensors"))
    with safe_open(p, framework="pt") as f:
        for name in ("W_gate_up", "W_down"):
            q, s, g = [
                f.get_tensor(next(k for k in f.keys() if k.endswith(name + ".nvfp4_" + suffix)))[:32].cuda()
                for suffix in ("weight", "scales", "global_scale")
            ]

            def fast():
                return unpack(q, s, g, sm.byte_table(q.device))

            ref = sm.unpack_batch(q, s, g)
            val = fast()
            if not (torch.equal(ref.view(torch.int16), val.view(torch.int16))):
                raise AssertionError('test_unpack_gpu: torch.equal(ref.view(torch.int16), val.view(torch.int16))')
            for fn in (lambda: sm.unpack_batch(q, s, g), fast):
                torch.cuda.synchronize()
                t = time.perf_counter()
                for i in range(5):
                    fn()
                torch.cuda.synchronize()
                print(name, ref.shape, "bit exact", fn.__name__, (time.perf_counter() - t) * 200, "ms")


if __name__ == "__main__":
    main()

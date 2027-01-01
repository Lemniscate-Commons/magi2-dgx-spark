"""Read only JSON, tokenizer and safetensors headers. Compare live packed and master schemas."""

from magi2_gb10.runtime import sm121_magi2_modules as sm
import torch
from inference.model.text_encoder import JointTextEncoder
from magi2_gb10.quant.stage import ROOT, header, schema as source_schema
from magi2_gb10.runtime.qwen_pack import spec
from magi2_gb10.runtime.stage_a_encode_tp4 import AutoProcessor, Qwen3_5Model, source_dtype


def schema(m):
    dt = {torch.float32: "F32", torch.bfloat16: "BF16", torch.uint8: "U8", torch.float8_e4m3fn: "F8_E4M3"}
    return {k: [dt[x.dtype], list(x.shape)] for k, x in m.state_dict().items()}


def compare(a, b):
    if a != b:
        bad = [(k, a.get(k), b.get(k)) for k in set(a) | set(b) if a.get(k) != b.get(k)]
        raise ValueError((len(bad), bad[:8]))


def main():
    with torch.device("meta"):
        raw = sm.mag.Magi2Transformer(sm.load_config(str(sm.CONFIG)).arch_config)
    packed = schema(sm.build(0, "mxfp8"))
    master = {}
    disk = {}
    for rank in range(4):
        a, b = source_schema(rank)
        master.update(a)
        disk.update(b)
    compare(schema(raw), master)
    compare(packed, disk)
    print("DiT masters", len(master), "packed", len(disk), "all 4 expert ranks matched", flush=True)
    cfg, idx, h, pre, n = spec()
    enc = ROOT / "text_encoder"
    actual = {}
    for file in sorted(set(idx.values())):
        f, _ = header(enc / file)
        if not (set(f) == {k for k, v in idx.items() if v == file}):
            raise AssertionError('test_live_headers: set(f) == {k for k, v in idx.items() if v == file}')
        actual.update({k[6:]: [v["dtype"], v["shape"]] for k, v in f.items() if k.startswith("model.")})
    with torch.device("meta"):
        expected = schema(Qwen3_5Model(cfg).bfloat16())
        for k, v in expected.items():
            if source_dtype(k) == torch.float32:
                v[0] = "F32"
        compare(expected, actual)
    print("Qwen", len(idx), "model.*", len(actual), "BF16/F32 matched", n + len(pre), flush=True)
    obj = JointTextEncoder.__new__(JointTextEncoder)
    obj.processor = AutoProcessor.from_pretrained(enc, local_files_only=True)
    x, start = obj._inputs("Snow falls over a pine forest.", [])
    print("official prompt", x["input_ids"].shape, "start", start, "suffix", x["input_ids"].size(1) - start)
    import json

    from inference.model.ear_vae import EAR_VAE
    from inference.model.turbo_vaed import TurboVAED

    with torch.device("meta"):
        turbo = TurboVAED.from_config(json.loads((ROOT / "turbo_vae/config.json").read_text()))
        ear = EAR_VAE()
    turbo_h, _ = header(ROOT / "turbo_vae/model.safetensors")
    compare(
        {k: list(t.shape) for k, t in turbo.state_dict().items()}, {k: v["shape"] for k, v in turbo_h.items()}
    )
    ear_h = torch.load(
        ROOT / "ear_vae/pretrained_weight/ear_vae_44k.pyt", weights_only=True, map_location="meta", mmap=True
    )
    compare(
        {k: list(t.shape) for k, t in ear.state_dict().items()}, {k: list(t.shape) for k, t in ear_h.items()}
    )
    stats, _ = header(ROOT / "base/audio_latent_stats.safetensors")
    if not (all(stats[k]["shape"] == [64] for k in ("mean", "std"))):
        raise AssertionError('test_live_headers: all(stats[k]["shape"] == [64] for k in ("mean", "std"))')
    print("Stage C meta shapes TurboVAED", len(turbo_h), "EAR", len(ear_h), "audio stats OK")
    if not (not torch.cuda.is_initialized()):
        raise AssertionError('test_live_headers: not torch.cuda.is_initialized()')


if __name__ == "__main__":
    main()

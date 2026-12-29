"""Fixed, deterministic safetensors layout. Stream one source tensor at a time."""

import json
import os
import struct

from magi2_gb10.runtime.stage_a_encode_tp4 import (
    Qwen3_5Config,
    build,
    partition,
    safe_open,
    source_dtype,
    torch,
)

from magi2_gb10.paths import SOURCE

E = SOURCE / "text_encoder"


def spec():
    cfg = Qwen3_5Config.from_dict(json.loads((E / "config.json").read_text()))
    m = build(cfg, 0)
    index = json.loads((E / "model.safetensors.index.json").read_text())["weight_map"]
    expected = {k[6:] for k in index if k.startswith("model.")}
    if set(m.state_dict()) != expected:
        raise ValueError(set(m.state_dict()) ^ expected)
    h = {}
    offset = 0
    for k, t in m.state_dict().items():
        fp32 = source_dtype(k) == torch.float32
        size = t.nbytes * (2 if fp32 else 1)
        h[k] = {
            "dtype": "F32" if fp32 else "BF16",
            "shape": list(t.shape),
            "data_offsets": [offset, offset + size],
        }
        offset += size
    header = json.dumps(h, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 8)
    return cfg, index, h, struct.pack("<Q", len(header)) + header, offset


def pack(src, out, rank):
    cfg, index, h, header, total = spec()
    if json.loads((src / "config.json").read_text()) != json.loads((E / "config.json").read_text()):
        raise ValueError("Qwen config changed")
    if json.loads((src / "model.safetensors.index.json").read_text())["weight_map"] != index:
        raise ValueError("Qwen index changed")
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "model.safetensors.part"
    with tmp.open("wb") as w:
        w.write(header)
        for file in sorted(set(index.values())):
            if not file or "/" in file or "\\" in file or not file.endswith(".safetensors"):
                raise ValueError(file)
            with safe_open(src / file, framework="pt", device="cpu") as f:
                if set(f.keys()) != {k for k, v in index.items() if v == file}:
                    raise ValueError(file)
                for name in f.keys():
                    if not name.startswith("model."):
                        continue
                    k = name[6:]
                    info = h.pop(k)
                    t = partition(k, f.get_tensor(name), cfg, rank).contiguous()
                    if t.dtype != source_dtype(k) or list(t.shape) != info["shape"]:
                        raise ValueError(k)
                    w.seek(len(header) + info["data_offsets"][0])
                    w.write(memoryview(t.view(torch.uint8).numpy()))
                    del t
        w.flush()
        os.fsync(w.fileno())
    if h or tmp.stat().st_size != len(header) + total:
        raise ValueError("incomplete output")
    with safe_open(tmp, framework="pt") as f:
        if len(f.keys()) != sum(k.startswith("model.") for k in index):
            raise ValueError("missing tensors")
    os.replace(tmp, out / "model.safetensors")


if __name__ == "__main__":
    cfg, index, h, header, n = spec()
    print(json.dumps(dict(tensors=len(h), weight_bytes=n, file_bytes=n + len(header))))

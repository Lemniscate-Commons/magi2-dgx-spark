"""Offline Qwen3.5 TP4. Use the original 5.17 HF modules with local heads and sums."""

import argparse
import os
from magi2_gb10.paths import MODEL
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors import safe_open
from torch import nn
from transformers import AutoProcessor, Qwen3_5Config, Qwen3_5Model, __version__

ROOT = MODEL


def partition(name, x, cfg, rank):
    """Works on real and meta tensors. Packed QKV must be split *inside* each field."""
    c = cfg.text_config
    if name.endswith((".in_proj_qkv.weight", ".conv1d.weight")):
        k = c.linear_num_key_heads * c.linear_key_head_dim
        v = c.linear_num_value_heads * c.linear_value_head_dim
        return torch.cat([a.chunk(4)[rank] for a in x.split([k, k, v])])
    if ".attn.qkv." in name:
        return torch.cat([a.chunk(4)[rank] for a in x.chunk(3)])
    if name.endswith(
        (
            ".o_proj.weight",
            ".out_proj.weight",
            ".down_proj.weight",
            ".attn.proj.weight",
            ".linear_fc2.weight",
        )
    ):
        return x.chunk(4, 1)[rank]
    if name.endswith(
        (
            ".q_proj.weight",
            ".k_proj.weight",
            ".v_proj.weight",
            ".in_proj_z.weight",
            ".in_proj_a.weight",
            ".in_proj_b.weight",
            ".A_log",
            ".dt_bias",
            ".gate_proj.weight",
            ".up_proj.weight",
            ".embed_tokens.weight",
            ".linear_fc1.weight",
            ".linear_fc1.bias",
        )
    ):
        return x.chunk(4)[rank]
    return x


def summed(mod, args, out):
    if mod.bias is not None:
        # Bias is replicated. Add it only once, after summing the local projections.
        out = nn.functional.linear(args[0], mod.weight)
    dist.all_reduce(out)
    return out if mod.bias is None else out + mod.bias


class Vocab(nn.Embedding):
    def forward(self, ids):
        n = self.weight.size(0)
        local = ids - n * self.tp_rank
        y = nn.functional.embedding(local.clamp(0, n - 1), self.weight)
        y.masked_fill_(((local < 0) | (local >= n)).unsqueeze(-1), 0)
        dist.all_reduce(y)
        return y


def parallelize(model, rank):
    c = model.config.text_config
    if any(
        i % 4
        for i in (
            c.num_attention_heads,
            c.num_key_value_heads,
            c.intermediate_size,
            c.linear_num_key_heads,
            c.linear_num_value_heads,
            c.vocab_size,
            model.config.vision_config.num_heads,
            model.config.vision_config.intermediate_size,
        )
    ):
        raise ValueError("TP4 requires whole heads, channels and vocabulary partitions")
    for name, p in list(model.named_parameters()):
        parent, attr = name.rsplit(".", 1)
        m = model.get_submodule(parent)
        t = partition(name, p.detach(), model.config, rank)
        setattr(m, attr, nn.Parameter(t.contiguous(), requires_grad=False))
        if attr == "weight" and isinstance(m, nn.Linear):
            m.out_features, m.in_features = t.shape
            if t.shape[1] != p.shape[1]:
                m.register_forward_hook(summed)
    emb = model.language_model.embed_tokens
    emb.__class__ = Vocab
    emb.tp_rank = rank
    emb.num_embeddings = emb.weight.shape[0]
    for l in model.language_model.layers:
        if hasattr(l, "linear_attn"):
            a = l.linear_attn
            for k in ("num_k_heads", "num_v_heads", "key_dim", "value_dim", "conv_dim"):
                setattr(a, k, getattr(a, k) // 4)
            a.conv1d.groups = a.conv1d.in_channels = a.conv1d.out_channels = a.conv_dim
    for b in model.visual.blocks:
        b.attn.num_heads //= 4
    return model.eval()


def build(cfg, rank, device="meta"):
    if __version__ != "5.17.0":
        raise RuntimeError("use transformers==5.17.0")
    cfg._attn_implementation = "sdpa"
    with torch.device("meta"):
        m = Qwen3_5Model(cfg).bfloat16()
        m = parallelize(m, rank)
    for parent, attr in [
        (m.visual, "rotary_pos_emb"),
        (m.language_model, "rotary_emb"),
    ]:
        old = getattr(parent, attr)
        setattr(parent, attr, type(old)(old.config).to(device))
    return m


def source_dtype(name):
    # The live 27B files keep both tensors in FP32, unlike most of the text stack.
    return (
        torch.float32 if name.endswith((".linear_attn.A_log", ".linear_attn.norm.weight")) else torch.bfloat16
    )


def load(root, rank, device):
    cfg = Qwen3_5Config.from_pretrained(root, local_files_only=True)
    m = build(cfg, rank, device)
    pending = dict(m.named_parameters())
    with safe_open(root / "model.safetensors", framework="pt", device="cpu") as f:
        for key in f.keys():
            p = pending.pop(key)
            t = f.get_tensor(key)
            if t.shape != p.shape or t.dtype != source_dtype(key):
                raise ValueError(key)
            path, attr = key.rsplit(".", 1)
            setattr(
                m.get_submodule(path),
                attr,
                nn.Parameter(t.to(device=device, dtype=p.dtype), requires_grad=False),
            )
    del t
    with open(root / "model.safetensors", "rb") as fd:
        os.posix_fadvise(fd.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    if pending or any(b.is_meta for b in m.buffers()):
        raise ValueError(list(pending))
    return m


def encode_media(pipe, request, text, device):
    from dataclasses import asdict
    from types import SimpleNamespace

    # Reuse the exact upstream preprocessing, VAE and audio track handling.
    runner = pipe.Magi2Pipeline.__new__(pipe.Magi2Pipeline)
    runner.device = device
    runner.text_encoder = SimpleNamespace(encode=lambda prompt, groups: text)
    images, videos, audios, _ = pipe.split_groups(request.reference_groups)
    if request.image or images or videos:
        runner.vae = pipe.get_vae2_2(str(ROOT / "vae/Wan2.2_VAE.pth"), device, torch.float32)
    if audios:
        runner.audio_vae = pipe.AudioVAE(
            ROOT / "ear_vae", ROOT / "base/audio_latent_stats.safetensors", device
        )
    cond = runner._encode_conditions(request, *pipe.SIZES[request.resolution][request.aspect_ratio])
    cond["request"] = asdict(request)
    for k in ("first_frame", "text", "ref_images", "ref_videos", "ref_audios"):
        values = cond[k] if isinstance(cond[k], list) else [cond[k]]
        for t in values:
            if t is not None:
                if not torch.isfinite(t).all():
                    raise ValueError(k)
                print(k, list(t.shape), t.dtype, flush=True)
    return cond


@torch.no_grad()
def main():
    import gc
    from magi2_gb10.runtime.attention_backend import install

    install()
    from inference.pipeline import pipeline as pipe

    args = argparse.ArgumentParser()
    args.add_argument("--prompt", required=True)
    args.add_argument("--output", default="cond.pt")
    args.add_argument("--image")
    args.add_argument("--reference-groups", default="[]")
    args.add_argument("--resolution", choices=pipe.SIZES, default="540p")
    args.add_argument("--aspect-ratio", choices=pipe.ASPECT_RATIOS, default="16:9")
    args.add_argument("--seconds", type=float, default=2.0)
    args.add_argument("--fps", type=float, choices=pipe.FRAME_RATES, default=12.5)
    args.add_argument("--seed", type=int, default=42)
    a = args.parse_args()
    if int(os.environ["WORLD_SIZE"]) != 4:
        raise RuntimeError("need TP4")
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    dist.init_process_group("nccl", device_id=device)
    try:
        rank = dist.get_rank()
        path = ROOT / f"ep4_ready/rank{rank}/text_encoder_tp4"
        enc = pipe.JointTextEncoder.__new__(pipe.JointTextEncoder)
        enc.device, enc.offload = device, False
        batch = None
        if not rank:
            value = a.reference_groups.strip()
            if value and not value.startswith("["):
                value = Path(value).read_text(encoding="utf-8-sig")
            groups = pipe.parse_groups(value)
            request = pipe.Request(
                prompt=a.prompt,
                image=a.image,
                reference_groups=groups,
                seconds=a.seconds,
                resolution=a.resolution,
                aspect_ratio=a.aspect_ratio,
                fps=a.fps,
                seed=a.seed,
                enhance_prompt=False,
            )
            enc.processor = AutoProcessor.from_pretrained(path, local_files_only=True)
            inputs, start = enc._inputs(a.prompt, groups)
            batch = (dict(inputs), start)
        # Only rank zero needs access to input media. All ranks run the vision tower.
        batch = pipe.parallel.broadcast_object(batch)
        enc._inputs = lambda *_, value=batch: value
        enc.model = load(path, rank, device)
        print("vision blocks", len(enc.model.visual.blocks), flush=True)
        text = enc.encode(a.prompt, [])
        del enc, batch
        gc.collect()
        torch.cuda.empty_cache()
        dist.barrier()
    finally:
        dist.destroy_process_group()
    if not rank:
        cond = encode_media(pipe, request, text, device)
        torch.save(cond, a.output + ".part")
        os.replace(a.output + ".part", a.output)
    print("peak allocated", torch.cuda.max_memory_allocated(), flush=True)


if __name__ == "__main__":
    main()

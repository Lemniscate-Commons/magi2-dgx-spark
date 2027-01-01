"""Real HF forward vs 4 CPU ranks on loopback (no NCCL)."""

import json
import tempfile
from pathlib import Path
from unittest.mock import patch

from magi2_gb10.runtime import qwen_pack
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from safetensors.torch import save_file
from magi2_gb10.runtime.stage_a_encode_tp4 import (
    Qwen3_5Config,
    Qwen3_5Model,
    load,
    parallelize,
    source_dtype,
)
from transformers import Qwen3_5TextConfig, Qwen3_5VisionConfig


def worker(rank, path):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method="file://" + path, world_size=4, rank=rank)
    try:
        torch.manual_seed(219)
        cfg = Qwen3_5Config(
            text_config=Qwen3_5TextConfig(
                hidden_size=64,
                head_dim=16,
                num_hidden_layers=4,
                num_attention_heads=8,
                num_key_value_heads=4,
                linear_num_key_heads=4,
                linear_num_value_heads=12,
                linear_key_head_dim=8,
                linear_value_head_dim=8,
                intermediate_size=128,
                vocab_size=128,
                layer_types=["linear_attention"] * 3 + ["full_attention"],
                rope_parameters=dict(
                    rope_type="default",
                    rope_theta=10000.0,
                    partial_rotary_factor=1.0,
                    mrope_section=[3, 3, 2],
                ),
            ).to_dict(),
            vision_config=Qwen3_5VisionConfig(
                depth=1,
                hidden_size=32,
                num_heads=4,
                intermediate_size=64,
                out_hidden_size=64,
                num_position_embeddings=16,
                patch_size=2,
                spatial_merge_size=2,
                temporal_patch_size=2,
            ).to_dict(),
        )
        cfg._attn_implementation = "sdpa"
        m = Qwen3_5Model(cfg).eval()
        ids = torch.arange(17).mul(23).remainder(128)[None]
        pix = torch.randn(16, 24)
        grid = torch.tensor([[1, 4, 4]])

        def forward():
            result = m.language_model(
                input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False, output_hidden_states=True
            )
            return [*result.hidden_states, m.visual(pix, grid_thw=grid).pooler_output]

        with torch.no_grad():
            ref = forward()
            with tempfile.TemporaryDirectory() as folder:
                src = Path(folder)
                dest = src / "output"
                cfg.save_pretrained(src)
                state = {"model." + k: t.to(source_dtype(k)) for k, t in m.state_dict().items()}
                save_file(state, src / "tiny.safetensors")
                data = json.dumps({"metadata": {}, "weight_map": {k: "tiny.safetensors" for k in state}})
                (src / "model.safetensors.index.json").write_text(data)
                with patch.object(qwen_pack, "E", src):
                    qwen_pack.pack(src, dest, rank)
                cfg.save_pretrained(dest)
                loaded = load(dest, rank, "cpu")
                if rank == 0:
                    official = Qwen3_5Model.from_pretrained(
                        src, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
                    )
                    print(
                        "HF A_log and gated norm dtype",
                        official.language_model.layers[0].linear_attn.A_log.dtype,
                        official.language_model.layers[0].linear_attn.norm.weight.dtype,
                    )
            parallelize(m, rank)
            for k, t in m.state_dict().items():
                torch.testing.assert_close(loaded.state_dict()[k], t.bfloat16(), rtol=0, atol=0)
            from inference.model import text_encoder

            enc = text_encoder.JointTextEncoder.__new__(text_encoder.JointTextEncoder)
            enc.model = loaded
            enc.device = torch.device("cpu")
            enc.offload = False
            synthetic = {
                "input_ids": ids,
                "attention_mask": torch.ones_like(ids),
                "mm_token_type_ids": torch.zeros_like(ids),
            }
            with (
                patch.object(enc, "_inputs", return_value=(synthetic, 4)),
                patch.object(text_encoder, "FEATURE_LAYER", 1),
            ):
                result = enc.encode("test", [])
                if not (result.shape == (13, 64) and result.dtype == torch.bfloat16):
                    raise AssertionError('test_tp: result.shape == (13, 64) and result.dtype == torch.bfloat16')
                if rank == 0:
                    enc.model = official
                    single = enc.encode("test", [])
                    print("BF16 suffix TP vs HF max abs", float((single - result).abs().max()))
                    if not (torch.nn.functional.cosine_similarity(
                            single.float().flatten(), result.float().flatten(), 0
                        )
                        > 0.999):
                        raise AssertionError('test_tp: torch.nn.functional.cosine_similarity( single.float().flatten(), result.float().flatten(), 0 ) > 0.999')
            got = forward()
            errors = []
            for a, b in zip(ref, got):
                torch.testing.assert_close(a, b, atol=1e-5, rtol=0)
                errors.append(float((a - b).abs().max()))
            if not rank:
                print("Gloo TP4 fp32 max abs by hidden state + visual:", errors)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        mp.start_processes(worker, args=(d + "/store",), nprocs=4, start_method="fork")

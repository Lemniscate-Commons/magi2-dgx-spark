"""Optional CPU-only quantization checks with Torch and safetensors installed."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from magi2_gb10.quant import packing


class Coverage(unittest.TestCase):
    def test_expert_off_the_sample_grid(self):
        torch.manual_seed(121)
        src = torch.randn(5, 256, 128).bfloat16()
        codes, scales, global_scale = packing.quantize_nvfp4_46_batch(src)
        values = packing.expert_cosines(src, codes, scales, global_scale)
        self.assertEqual(len(values), 5)
        for i, v in enumerate(values.tolist()):
            row = packing.dequantize_nvfp4_46_one(codes[i], scales[i], global_scale[i])
            self.assertAlmostEqual(v, packing.cosine_sim(src[i], row), places=10)
        self.assertGreater(packing.expert_floor(values), .985)
        codes[3].bitwise_xor_(0x88)
        altered = packing.expert_cosines(src, codes, scales, global_scale)
        self.assertLess(float(altered[3]), -.985)
        with self.assertRaises(ValueError):
            packing.expert_floor(altered)
        values[1] = float("nan")
        with self.assertRaises(ValueError):
            packing.expert_floor(values)

    def test_self_test_detects_corrupt_swizzle(self):
        with patch.object(packing, "swizzle_128x4", side_effect=lambda x: torch.zeros_like(x)):
            with self.assertRaisesRegex(ValueError, "swizzle"):
                packing.self_test()

    def test_unsealed_resume_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "quant_46" / "layer_02"
            out.mkdir(parents=True)
            (out / "manifest.json").write_text("{}")
            path = root / "base" / "model-00004-of-00041.safetensors"
            with patch("magi2_gb10.quant.stage.seal", side_effect=ValueError("altered")) as check:
                with self.assertRaisesRegex(ValueError, "altered"):
                    packing.quantize_moe_shard(path, out.parent)
                self.assertTrue(check.call_args.kwargs["deep"])


if __name__ == "__main__":
    unittest.main()

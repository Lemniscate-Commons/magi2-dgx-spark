import importlib.metadata as m
import json
import shutil
import sys

d = {p.metadata["Name"].lower().replace("_", "-"): p.version for p in m.distributions() if p.metadata["Name"]}
print(
    json.dumps(
        {
            p: d.get(p)
            for p in "torch torchvision transformers safetensors flashinfer-python flash-attn sageattention comfy-kitchen torchaudio soundfile av einops diffusers accelerate sentencepiece tiktoken flash-linear-attention fla-core causal-conv1d imageio-ffmpeg imageio tokenizers huggingface-hub pillow numpy triton".split()
        }
        | dict(ffmpeg=shutil.which("ffmpeg"), python=sys.version.split()[0])
    )
)

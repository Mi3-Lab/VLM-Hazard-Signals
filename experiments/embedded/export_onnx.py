"""Exports an image encoder and its trained detector: python -m experiments.embedded.export_onnx <encoder>"""
import json
import sys

import numpy as np
import torch

from experiments.common import cached_json, features
from hazard_signals import OUTPUTS, mlp
from hazard_signals.data import table
from hazard_signals.encoders import CONFIG, _open_clip
from hazard_signals.metrics import best_f1_threshold
from hazard_signals.prompts import text_matrix

SIZE = {"clip-b16-openai": 224, "mobileclip2-s2": 256, "siglip2-base": 224, "siglip2-giant-opt": 384}


class SplitAttention(torch.nn.Module):
    """MobileCLIP2 attention with the packed query-key-value layer written as three layers with the same weights."""

    def __init__(self, m):
        super().__init__()
        self.heads, self.dim, self.scale, self.proj = m.num_heads, m.head_dim, m.scale, m.proj
        n, bias = m.qkv.in_features, m.qkv.bias is not None
        self.qkv = torch.nn.ModuleList(torch.nn.Linear(n, n, bias=bias) for _ in range(3))
        for i, layer in enumerate(self.qkv):
            layer.weight.data = m.qkv.weight.data[i * n:(i + 1) * n].clone()
            if bias:
                layer.bias.data = m.qkv.bias.data[i * n:(i + 1) * n].clone()

    def forward(self, x, *_, **__):
        b, c, h, w = x.shape
        x = x.flatten(2).transpose(1, 2)
        q, k, v = (layer(x).reshape(b, h * w, self.heads, self.dim).transpose(1, 2) for layer in self.qkv)
        x = torch.softmax(q * self.scale @ k.transpose(-2, -1), -1) @ v
        return self.proj(x.transpose(1, 2).reshape(b, h * w, c)).transpose(1, 2).reshape(b, c, h, w)


def split_attention(model):
    from timm.models.fastvit import Attention
    for module in list(model.modules()):
        for name, child in list(module.named_children()):
            if isinstance(child, Attention):
                setattr(module, name, SplitAttention(child))


class Encoder(torch.nn.Module):
    def __init__(self, name):
        super().__init__()
        c = CONFIG[name]
        if "open_clip" in c:
            self.vision = _open_clip(c)[0].cpu().visual
        else:
            from transformers import AutoModel
            self.vision = AutoModel.from_pretrained(c["repo"], revision=c["revision"], dtype=torch.float32).vision_model
        self.eval()

    def forward(self, x):
        y = self.vision(x)
        y = y if torch.is_tensor(y) else y.pooler_output
        return y / y.norm(dim=-1, keepdim=True)


def detector(encoder):
    """Hazard-prompt MLP of seed 0, with its threshold and smoothing constant."""
    y = table("train").target["action"]
    s = cached_json(f"settings/frame_{encoder}_hazard", None)
    score, net, scaler = mlp.fit(features(encoder, "hazard", "train"), y, 0, s)
    layers = [m for m in net if isinstance(m, torch.nn.Linear)]
    arrays = {f"{k}{i}": getattr(m, k).detach().cpu().numpy() for i, m in enumerate(layers) for k in ("weight", "bias")}
    threshold = best_f1_threshold(table("val").target["action"], score(features(encoder, "hazard", "val")))
    return dict(arrays, text=text_matrix(encoder, "hazard"), mean=scaler.mean.astype(np.float32),
                std=scaler.std.astype(np.float32)), threshold


def main():
    encoder = sys.argv[1]
    folder = OUTPUTS / "embedded" / encoder
    folder.mkdir(parents=True, exist_ok=True)
    arrays, threshold = detector(encoder)
    np.savez(folder / "detector.npz", **arrays)
    tau = OUTPUTS / f"settings/ema_{encoder}_hazard.json"
    info = dict(encoder=encoder, size=SIZE[encoder], threshold=threshold, tau=json.loads(tau.read_text()) if tau.exists() else None)
    (folder / "info.json").write_text(json.dumps(info, indent=1))

    torch.backends.mha.set_fastpath_enabled(False)
    model, x = Encoder(encoder), torch.rand(1, 3, SIZE[encoder], SIZE[encoder])
    with torch.inference_mode():
        before = model(x)
        if encoder == "mobileclip2-s2":
            split_attention(model.vision)
        difference = float((model(x) - before).abs().max())
        if difference > 1e-5:
            raise RuntimeError(f"the exported encoder differs from the original by {difference}")
        torch.onnx.export(model, (x,), str(folder / "encoder.onnx"), opset_version=17, input_names=["pixels"],
                          output_names=["embedding"], dynamo=False)
    print("wrote", folder)


if __name__ == "__main__":
    main()

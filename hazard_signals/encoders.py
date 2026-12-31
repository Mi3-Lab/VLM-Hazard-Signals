"""Frozen encoders with their official preprocessing. Every embedding is float32 with unit length."""
import hashlib
from pathlib import Path

import torch
import yaml

from . import OUTPUTS, ROOT

CONFIG = yaml.safe_load((ROOT / "configs/encoders.yaml").read_text())
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DINOV2 = "facebookresearch/dinov2:7764ea0f912e53c92e82eb78a2a1631e92725fc8"
IMAGENET = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


def _checkpoint(c):
    path = OUTPUTS / "weights" / c["url"].split("/")[-1]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(c["url"], str(path))
    if hashlib.sha256(path.read_bytes()).hexdigest() != c["sha256"]:
        raise ValueError(f"{path} is not the expected checkpoint")
    return torch.load(path, map_location="cpu", weights_only=True)


def _open_clip(c):
    import open_clip
    from huggingface_hub import hf_hub_download
    weights = hf_hub_download(c["repo"], "open_clip_model.safetensors", revision=c["revision"])
    # With a local checkpoint, open_clip does not know its preprocessing and would assume that of CLIP.
    model, _, transform = open_clip.create_model_and_transforms(c["open_clip"], pretrained=weights, precision="fp32",
                                                                **c.get("preprocessing", {}))
    return model.to(DEVICE).eval(), transform, open_clip.get_tokenizer(c["open_clip"])


def _centre_square(image):
    """The region that DINOv2 sees with its official crop."""
    w, h = image.size
    side = round(min(w, h) * 224 / 256)
    left, top = (w - side) // 2, (h - side) // 2
    return image.crop((left, top, left + side, top + side))


def image_encoder(name):
    """(transform, encode): transform maps one PIL image to a tensor, encode maps a batch to embeddings."""
    c = CONFIG[name]
    if "open_clip" in c:
        model, transform, _ = _open_clip(c)
        forward = model.encode_image
    elif "repo" in c:
        from transformers import AutoModel, AutoProcessor
        model = AutoModel.from_pretrained(c["repo"], revision=c["revision"], dtype=torch.float32).to(DEVICE).eval()
        processor = AutoProcessor.from_pretrained(c["repo"], revision=c["revision"])

        def transform(image):
            image = _centre_square(image) if c.get("crop") else image
            return processor(images=[image], return_tensors="pt")["pixel_values"][0]

        def forward(x):
            y = model.get_image_features(pixel_values=x)
            return y if torch.is_tensor(y) else y.pooler_output
    else:
        from torchvision import models, transforms as T
        if name.startswith("resnet50"):
            model = models.resnet50(weights=None)
            model.load_state_dict(_checkpoint(c))
            model.fc = torch.nn.Identity()
        else:
            entry = "dinov2_" + name.split("-")[1]
            model = torch.hub.load(DINOV2, entry, pretrained=False, trust_repo=True)
            model.load_state_dict(_checkpoint(c))
        forward = model.to(DEVICE).eval()
        resize = T.Resize(c["resize"], interpolation=T.InterpolationMode(c["interpolation"]))
        crop = [T.CenterCrop(c["crop"])] if "crop" in c else []
        transform = T.Compose([resize, *crop, T.ToTensor(), T.Normalize(*IMAGENET)])

    @torch.inference_mode()
    def encode(x):
        # The stored MobileCLIP2 embeddings were computed with automatic mixed precision.
        with torch.autocast(DEVICE, enabled=name == "mobileclip2-s2" and DEVICE == "cuda"):
            y = forward(x.to(DEVICE))
        return torch.nn.functional.normalize(y.float(), dim=-1).cpu().numpy()

    return transform, encode


def text_encoder(name):
    """Function from a list of descriptions to unit-length embeddings."""
    c = CONFIG[name]
    if "open_clip" in c:
        model, _, tokenizer = _open_clip(c)
        forward = lambda texts: model.encode_text(tokenizer(texts).to(DEVICE))
    else:
        from transformers import AutoModel, AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(c["repo"], revision=c["revision"])
        model = AutoModel.from_pretrained(c["repo"], revision=c["revision"], dtype=torch.float32).text_model
        model = model.to(DEVICE).eval()

        def forward(texts):  # SigLIP2 was trained on lower-case text
            ids = tokenizer([t.lower() for t in texts], padding="max_length", max_length=64, truncation=True,
                            return_tensors="pt")["input_ids"]
            return model(input_ids=ids.to(DEVICE)).pooler_output

    @torch.inference_mode()
    def encode(texts):
        y = torch.cat([forward(texts[i:i + 128]).double() for i in range(0, len(texts), 128)])
        return torch.nn.functional.normalize(y, dim=-1).float().cpu().numpy()

    return encode

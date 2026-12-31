"""Asks generative vision-language models whether an active hazard is present (Table V, panel C, and Sec. VII-C).

python -m experiments.generative score <model> [--prompt definition] [--history SECONDS] [--repeat]
python -m experiments.generative reason
python -m experiments.generative evaluate

score     log P(Yes) - log P(No) at the first answer token; a positive score counts as an alarm.
          --history 1 or 2 adds one image every 0.5 s before the current one. --repeat replaces those images
          with copies of the current frame, the control for the number of images.
reason    lets Cosmos3-Edge write its reasoning before it answers.
evaluate  metrics of everything that has been scored.
"""
import argparse
import re

import numpy as np
import torch
import yaml
from PIL import Image

from experiments.common import RESULTS, load_scores, save_scores, saved, write_csv
from hazard_signals import OUTPUTS, ROOT
from hazard_signals.data import table, videos
from hazard_signals.metrics import evaluate
from hazard_signals.video import read_frames

MODELS = yaml.safe_load((ROOT / "configs/vlms.yaml").read_text())
PROMPTS = ("minimal", "definition", "definition_with_categories")
HISTORY_SIZE = {"qwen": (960, 540), "cosmos": (960, 540), "internvl": (448, 448)}


def prompt_text(name):
    return (ROOT / f"prompts/vlm/{name}.txt").read_text()


class FloatHead(torch.nn.Module):
    """The unchanged output layer in float32. In bfloat16, many scores would be tied."""

    def __init__(self, head):
        super().__init__()
        self.weight = head.weight

    def forward(self, h):
        return torch.cat([h.float() @ w.float().T for w in self.weight.split(16384)], -1)


class Model:
    def __init__(self, name):
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.config = c = MODELS[name]
        self.processor = AutoProcessor.from_pretrained(c["repo"], revision=c["revision"])
        self.net = AutoModelForImageTextToText.from_pretrained(
            c["repo"], revision=c["revision"], dtype=torch.bfloat16, attn_implementation="sdpa",
            device_map="cuda", use_kernels=False).eval()
        self.net.lm_head = FloatHead(self.net.lm_head)
        tokens = [self.processor.tokenizer.encode(a, add_special_tokens=False) for a in ("Yes", "No")]
        if any(len(t) != 1 for t in tokens):
            raise ValueError("Yes and No must be single tokens")
        self.yes, self.no = tokens[0][0], tokens[1][0]

    def inputs(self, images, prompt, **template):
        """Images from oldest to current. The current image keeps its full size."""
        c, options = self.config, self.config.get("processor", {})
        content = [dict(type="image")] * len(images) + [dict(type="text", text=prompt)]
        text = self.processor.apply_chat_template([dict(role="user", content=content)], tokenize=False,
                                                  add_generation_prompt=True, **(c.get("template", {}) | template))
        if c["family"] != "internvl":
            x = self.processor(text=[text], images=list(images), return_tensors="pt", device="cuda", **options)
        else:  # one tile for every earlier image, the official tiling for the current one
            parts = text.split("<IMG_CONTEXT>")
            each = [self.processor(text=["<IMG_CONTEXT>"], images=[[im]], return_tensors="pt", device="cuda",
                                   **(options if i == len(images) - 1 else dict(crop_to_patches=False)))
                    for i, im in enumerate(images)]
            tok = self.processor.tokenizer
            full = parts[0] + "".join(tok.decode(e["input_ids"][0]) + p for e, p in zip(each, parts[1:]))
            x = dict(tok(full, return_tensors="pt", add_special_tokens=False),
                     pixel_values=torch.cat([e["pixel_values"] for e in each]))
        return {k: (v.to(self.net.dtype) if torch.is_floating_point(v) else v).to("cuda") for k, v in x.items()}

    @torch.inference_mode()
    def score(self, images, prompt):
        logits = self.net(**self.inputs(images, prompt), use_cache=False, logits_to_keep=1).logits[0, -1]
        p = torch.log_softmax(logits.double(), -1)
        return float(p[self.yes] - p[self.no])

    @torch.inference_mode()
    def reason(self, image, prompt, limit=4096):
        """1 for Yes, 0 for No, -1 when the output has no readable answer."""
        x = self.inputs([image], prompt, enable_thinking=True)
        ids = self.net.generate(**x, max_new_tokens=limit, do_sample=False)[0, x["input_ids"].shape[1]:]
        text = self.processor.tokenizer.decode(ids, skip_special_tokens=False).replace("<|im_end|>", "")
        answer = text.split("</think>", 1)[1] if "</think>" in text else text
        words = re.sub(r"[^a-z ]", " ", answer.lower()).split()
        if "</think>" not in text and len(words) != 1:
            return -1
        return {"yes": 1, "no": 0}.get(words[0] if words else "", -1)


def windows(video, history, size):
    """Yields the images from oldest to current at every step. The first frame fills missing history."""
    t = table("test")
    frames = t.frame[t.video == video]
    offsets = range(int(round(history / 0.5)) * 5, 0, -5)  # 0.5 s is five steps
    small = []
    for frame, image in read_frames(video, np.unique(frames)):
        for step in np.flatnonzero(frames == frame):
            small.append(image.resize(size, Image.LANCZOS))
            yield [small[max(step - o, 0)] for o in offsets], image, small[-1]


def score(name, prompt, history, repeat):
    model, size = Model(name), HISTORY_SIZE[MODELS[name]["family"]]
    text = prompt_text("definition_with_history" if history else prompt)
    label = f"{'repeat' if repeat else 'history'}_{history:g}s" if history else prompt
    for video in videos("test"):
        target = f"generative/{name}/{label}/{video[:-4]}"
        if not saved(target):
            save_scores(target, score=np.array([model.score([*([copy] * len(past) if repeat else past), now], text)
                                                for past, now, copy in windows(video, history, size)]))
            print(name, label, video, flush=True)


def reason():
    model, text = Model("cosmos3-edge"), prompt_text("definition")
    for video in videos("test"):
        target = f"generative/cosmos3-edge/reasoning/{video[:-4]}"
        if not saved(target):
            save_scores(target, answer=np.array([model.reason(now, text) for _, now, _ in windows(video, 0, (960, 540))]))
            print("reasoning", video, flush=True)


def balanced_accuracy(y, alarm, missing):
    """A missing answer is wrong for every frame, whatever its label."""
    return float((alarm[y == 1].mean() + (~alarm & ~missing)[y == 0].mean()) / 2)


def evaluate_all():
    """For events and time, a missing answer raises no alarm."""
    rows, t = [], table("test")
    for folder in sorted((OUTPUTS / "scores/generative").glob("*/*")):
        name = str(folder.relative_to(OUTPUTS / "scores"))
        parts = [load_scores(f"{name}/{v[:-4]}") for v in videos("test") if saved(f"{name}/{v[:-4]}")]
        if len(parts) < len(videos("test")):
            print(name, "is incomplete")
            continue
        s = np.concatenate([next(iter(p.values())) for p in parts]).astype(float)
        threshold = 0.5 if folder.name == "reasoning" else np.nextafter(0, 1)
        r = dict(model=folder.parent.name, condition=folder.name) | evaluate(t, s, threshold)
        missing = (s < 0) & (folder.name == "reasoning")
        for task in ("action", "relevance"):
            r[f"balanced_accuracy_{task}"] = balanced_accuracy(t.target[task], s >= threshold, missing)
        rows.append(r)
    write_csv(RESULTS / "generative.csv", rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["score", "reason", "evaluate"])
    p.add_argument("model", nargs="?", choices=list(MODELS))
    p.add_argument("--prompt", default="definition", choices=PROMPTS)
    p.add_argument("--history", type=float, default=0, choices=[0, 1, 2])
    p.add_argument("--repeat", action="store_true")
    a = p.parse_args()
    if a.command == "score":
        if a.model is None:
            p.error("score needs a model")
        score(a.model, a.prompt, a.history, a.repeat)
    else:
        dict(reason=reason, evaluate=evaluate_all)[a.command]()


if __name__ == "__main__":
    main()

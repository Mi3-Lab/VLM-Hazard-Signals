"""Latency and replay benchmark for one exported encoder. See README.md in this folder."""
import argparse
import collections
import json
import math
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

CLIP = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
NORMALIZE = {"clip-b16-openai": CLIP, "mobileclip2-s2": ((0,) * 3, (1,) * 3)}  # SigLIP2: 0.5 and 0.5


class Engine:
    """TensorRT engine with batch size one. GPU tensors are bound directly."""

    def __init__(self, path):
        import tensorrt as trt
        torch.zeros(1).cuda()
        self.engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(path.read_bytes())
        self.context, self.stream = self.engine.create_execution_context(), torch.cuda.current_stream()
        self.input, self.output = self.engine.get_tensor_name(0), self.engine.get_tensor_name(1)
        self.result = torch.empty(tuple(self.engine.get_tensor_shape(self.output)), device="cuda")

    def __call__(self, x):
        x = x.contiguous().float()
        self.context.set_input_shape(self.input, tuple(x.shape))
        self.context.set_tensor_address(self.input, x.data_ptr())
        self.context.set_tensor_address(self.output, self.result.data_ptr())
        if not self.context.execute_async_v3(self.stream.cuda_stream):
            raise RuntimeError("TensorRT execution failed")
        return self.result


class OnnxRuntime:
    """Runs the ONNX file without TensorRT, to test the pipeline on a desktop."""

    def __init__(self, path):
        import onnxruntime
        self.session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])

    def __call__(self, x):
        return torch.from_numpy(self.session.run(None, {"pixels": x.cpu().numpy()})[0]).to(x.device)


class Detector:
    """Image to score: encoder, similarities to the 240 descriptions, MLP, and optional smoothing."""

    def __init__(self, folder, backend):
        self.info = json.loads((folder / "info.json").read_text())
        self.device = "cuda" if backend == "tensorrt" or torch.cuda.is_available() else "cpu"
        self.encoder = Engine(folder / "encoder.engine") if backend == "tensorrt" else OnnxRuntime(folder / "encoder.onnx")
        with np.load(folder / "detector.npz") as z:
            self.a = {k: torch.as_tensor(z[k], dtype=torch.float32, device=self.device) for k in z.files}
        self.reset()

    def reset(self):
        self.smoothed = self.last = None

    def pixels(self, image):
        name, n = self.info["encoder"], self.info["size"]
        if name in NORMALIZE:  # shorter side to n, then the centre
            mode = Image.BICUBIC if name.startswith("clip") else Image.BILINEAR
            w, h = image.size
            image = image.resize((n, int(n * h / w)) if w <= h else (int(n * w / h), n), mode)
            left, top = round((image.width - n) / 2), round((image.height - n) / 2)
            image = image.crop((left, top, left + n, top + n))
        else:
            image = image.resize((n, n), Image.BILINEAR)
        mean, std = NORMALIZE.get(name, ((0.5,) * 3, (0.5,) * 3))
        x = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255
        return ((x - torch.tensor(mean).view(3, 1, 1)) / torch.tensor(std).view(3, 1, 1))[None]

    @torch.inference_mode()
    def __call__(self, image, t, smooth):
        a = self.a
        x = (self.encoder(self.pixels(image).to(self.device)) @ a["text"].T - a["mean"]) / a["std"]
        x = torch.relu(x @ a["weight0"].T + a["bias0"])
        x = torch.relu(x @ a["weight1"].T + a["bias1"])
        logit = float(x @ a["weight2"].T + a["bias2"])
        if not smooth:
            return logit
        p = 1 / (1 + math.exp(-max(-700.0, min(700.0, logit))))
        alpha = 1 if self.last is None else 1 - math.exp(-(t - self.last) / self.info["tau"])
        self.smoothed = p if self.last is None else alpha * p + (1 - alpha) * self.smoothed
        self.last = t
        return self.smoothed


def build(folder):
    import tensorrt as trt
    log = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(log)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, log)
    if not parser.parse_from_file(str(folder / "encoder.onnx")):
        raise RuntimeError([str(parser.get_error(i)) for i in range(parser.num_errors)])
    config = trt.BuilderConfig()
    config.set_flag(trt.BuilderFlag.FP16)
    engine = builder.build_serialized_network(network, config)
    if engine is None:
        raise RuntimeError("the engine could not be built")
    (folder / "encoder.engine").write_bytes(memoryview(engine))


def frames(path, hz):
    """Yields (time in the recording, RGB image): the most recent frame at every step, or every frame without hz."""
    capture, step, previous, first = cv2.VideoCapture(str(path)), 0, None, None
    while True:
        ok, image = capture.read()
        if not ok:
            break
        t = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
        first = t if first is None else first
        t -= first
        if hz is None:
            yield t, Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            continue
        while previous is not None and step / hz + 1e-6 < t:
            yield step / hz, Image.fromarray(cv2.cvtColor(previous, cv2.COLOR_BGR2RGB))
            step += 1
        previous = image
    if hz is not None and previous is not None and step / hz <= t + 1e-6:
        yield step / hz, Image.fromarray(cv2.cvtColor(previous, cv2.COLOR_BGR2RGB))
    capture.release()


def summary(ms):
    return dict(mean_ms=float(np.mean(ms)), median_ms=float(np.median(ms)), p99_ms=float(np.quantile(ms, 0.99)))


def latency(detector, paths, hz, smooth):
    """Reading and decoding, preprocessing, encoder, and detector, one frame after another."""
    ms = []
    for path in paths:
        detector.reset()
        start = time.perf_counter()
        for t, image in frames(path, hz or 10):
            detector(image, t, smooth)
            now = time.perf_counter()
            ms.append(1000 * (now - start))
            start = now
    return dict(frames=len(ms)) | summary(ms)


def replay(detector, path, hz, smooth, waiting=3):
    """Frames become available at their recorded times. The age of a score includes the time its frame waited."""
    queue, changed, state = collections.deque(), threading.Condition(), dict(done=False, scheduled=0, dropped=0)
    begin = time.perf_counter() + 1.0

    def camera():
        for t, image in frames(path, hz):
            time.sleep(max(0.0, begin + t - time.perf_counter()))
            with changed:
                state["scheduled"] += 1
                if len(queue) == waiting:
                    queue.popleft()
                    state["dropped"] += 1
                queue.append((t, image))
                changed.notify()
        with changed:
            state["done"] = True
            changed.notify()

    thread = threading.Thread(target=camera, daemon=True)
    thread.start()
    detector.reset()
    age = []
    while True:
        with changed:
            changed.wait_for(lambda: queue or state["done"])
            if not queue:
                break
            t, image = queue.popleft()
        detector(image, t, smooth)
        age.append(1000 * (time.perf_counter() - begin - t))
    thread.join()
    deadline = 1000 / (hz or 30)
    return dict(scheduled=state["scheduled"], dropped=state["dropped"], deadline_ms=deadline,
                on_time=float((np.array(age) <= deadline).sum() / state["scheduled"])) | summary(age)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["build", "latency", "replay"])
    p.add_argument("folder", type=Path)
    p.add_argument("--video", type=Path, nargs="+", default=[])
    p.add_argument("--hz", type=float, help="steps per second; without it, replay uses every recorded frame")
    p.add_argument("--smooth", action="store_true", help="exponential moving average of the scores")
    p.add_argument("--backend", choices=["tensorrt", "onnxruntime"], default="tensorrt")
    a = p.parse_args()
    if a.command == "build":
        return build(a.folder)
    if not a.video:
        p.error("--video is needed")
    detector = Detector(a.folder, a.backend)
    for t, image in list(frames(a.video[0], 10))[:20]:  # warm-up
        detector(image, t, False)
    if a.command == "latency":
        print(json.dumps(latency(detector, a.video, a.hz, a.smooth), indent=1))
    else:
        for path in a.video:
            print(path.name, json.dumps(replay(detector, path, a.hz, a.smooth), indent=1))


if __name__ == "__main__":
    main()

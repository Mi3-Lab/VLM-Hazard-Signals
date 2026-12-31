# Embedded inference

`export_onnx.py` runs on a desktop and writes one folder per encoder with the image encoder as ONNX and the weights of the trained detector. `benchmark.py` runs on the device.

```bash
# desktop, after experiments.frame_level and experiments.temporal
python -m experiments.embedded.export_onnx mobileclip2-s2

# device: copy outputs/embedded/ and a few videos, then
python benchmark.py build   mobileclip2-s2/                            # TensorRT FP16 engine
python benchmark.py latency mobileclip2-s2/ --video 12.mp4             # file to score, back to back
python benchmark.py replay  mobileclip2-s2/ --video 12.mp4 --hz 10     # frames arrive at their recorded times
```

`benchmark.py` is a single file without other project imports. It needs PyTorch, OpenCV, Pillow, and TensorRT, and it never changes clocks or power modes. During replay, up to three frames wait; a fourth pushes out the oldest. A dropped frame counts as a missed deadline.

The numbers in `results/embedded/` were measured with a longer internal version of this program that also recorded power, temperature, and memory. This shorter version follows the same procedure but has not been rerun on the three devices.

- TensorRT 10.3 computes a wrong attention map for the packed query-key-value layer of MobileCLIP2-S2. The export writes it as three layers with the same weights.
- SigLIP2 Giant loses accuracy when every layer runs in FP16. The configurations named `mixed` in the results keep the first block, the residual stream, the layer norms, and the pooling head in FP32. `benchmark.py build` does not reproduce this engine; it builds a plain FP16 one.

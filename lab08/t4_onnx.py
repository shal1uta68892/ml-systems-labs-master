import time
import numpy as np
import onnxruntime as ort
from common import *

_, test_dl = loaders()
model = load("baseline")
path = MODELS / "baseline.onnx"

dummy = torch.randn(1, 1, 28, 28)
kw = dict(input_names=["input"], output_names=["logits"],
          dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17)
try:
    torch.onnx.export(model, dummy, str(path), dynamo=False, **kw)
except TypeError:
    torch.onnx.export(model, dummy, str(path), **kw)

so = ort.SessionOptions()
so.intra_op_num_threads = 1
sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])

x, _ = next(iter(test_dl))
x = x[:256]
with torch.no_grad():
    ref = model(x).numpy()
out = sess.run(None, {"input": x.numpy()})[0]
diff = np.abs(ref - out).max()
print("max abs diff:", diff, "->", "OK" if diff < 1e-4 else "FAIL")

x1 = np.random.randn(1, 1, 28, 28).astype(np.float32)
for _ in range(30):
    sess.run(None, {"input": x1})
t = time.perf_counter()
for _ in range(300):
    sess.run(None, {"input": x1})
ort_ms = (time.perf_counter() - t) / 300 * 1000
print(f"ONNX Runtime: {ort_ms:.4f} ms | PyTorch: {latency_ms(model):.4f} ms | size: {path.stat().st_size / 1e6:.3f} MB")
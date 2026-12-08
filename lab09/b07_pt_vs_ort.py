import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import onnxruntime as ort
from scipy import stats
from common import *

ap = argparse.ArgumentParser()
ap.add_argument("--threads", type=int, default=1)
ap.add_argument("--runs", type=int, default=10)
ap.add_argument("--batch", type=int, default=1)
args = ap.parse_args()

set_seed()
torch.set_num_threads(args.threads)
model = load_model()
x = sample_input(args.batch)

onnx_path = REPO / "lab08" / "models" / "baseline.onnx"
if not onnx_path.exists():
    onnx_path = RESULTS / "baseline.onnx"
    kw = dict(input_names=["input"], output_names=["logits"],
              dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17)
    try:
        torch.onnx.export(model, x[:1], str(onnx_path), dynamo=False, **kw)
    except TypeError:
        torch.onnx.export(model, x[:1], str(onnx_path), **kw)
print("ONNX model:", onnx_path)

so = ort.SessionOptions()
so.intra_op_num_threads = args.threads
so.inter_op_num_threads = 1
sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
xn = x.numpy()
iname = sess.get_inputs()[0].name

diff = float(np.abs(model(x).numpy() - sess.run(None, {iname: xn})[0]).max())
print(f"max |PyTorch - ORT| = {diff:.2e}")


def pt():
    model(x)


def ox():
    sess.run(None, {iname: xn})


runs = {"pytorch": [], "onnxruntime": []}
pooled = {"pytorch": [], "onnxruntime": []}
for r in range(args.runs):
    order = [("pytorch", pt), ("onnxruntime", ox)]
    if r % 2:
        order.reverse()
    for name, fn in order:
        lat = time_ms(fn)
        runs[name].append(float(np.median(lat)))
        pooled[name].extend(lat.tolist())
    print(f"run {r + 1}/{args.runs}: PT p50={runs['pytorch'][-1]:.4f} ms  ORT p50={runs['onnxruntime'][-1]:.4f} ms")

a, b = np.array(runs["pytorch"]), np.array(runs["onnxruntime"])
diff_ms = float(a.mean() - b.mean())
sd_a, sd_b = float(a.std(ddof=1)), float(b.std(ddof=1))
noise = float(np.sqrt(sd_a ** 2 + sd_b ** 2))
t_stat, p_val = stats.ttest_ind(a, b, equal_var=False)
exceeds = abs(diff_ms) > 2 * noise and p_val < 0.01

summary = dict(threads=args.threads, runs=args.runs, batch=args.batch, onnx_model=str(onnx_path),
               max_abs_output_diff=diff,
               pytorch=dict(mean_of_run_p50_ms=float(a.mean()), run_to_run_std_ms=sd_a,
                            pooled=summarize(pooled["pytorch"])),
               onnxruntime=dict(mean_of_run_p50_ms=float(b.mean()), run_to_run_std_ms=sd_b,
                                pooled=summarize(pooled["onnxruntime"])),
               diff_ms_pt_minus_ort=diff_ms, ratio_pt_over_ort=float(a.mean() / b.mean()),
               noise_sd_of_diff_ms=noise, welch_p=float(p_val), difference_exceeds_variation=bool(exceeds))
save_json("pt_vs_ort.json", summary)

print(f"\nPyTorch : {a.mean():.4f} +- {sd_a:.4f} ms (mean of {args.runs} run medians +- std)")
print(f"ORT     : {b.mean():.4f} +- {sd_b:.4f} ms")
print(f"diff = {diff_ms:+.4f} ms, run-to-run noise of diff = {noise:.4f} ms, Welch p = {p_val:.3g}")
print("CONCLUSION:", "difference EXCEEDS run-to-run variation (|diff|>2*noise and p<0.01)"
      if exceeds else "difference does NOT exceed run-to-run variation - cannot claim one runtime is faster")

fig, ax = plt.subplots(figsize=(6, 4.5))
ax.boxplot([a, b], showmeans=True)
ax.set_xticks([1, 2], ["PyTorch", "ONNX Runtime"])
ax.scatter(np.full(len(a), 1), a, alpha=0.5); ax.scatter(np.full(len(b), 2), b, alpha=0.5)
ax.set_ylabel(f"Run median latency, ms (batch={args.batch}, {args.threads} thread(s))")
ax.set_title(f"{args.runs} runs x {REPS} reps; Welch p={p_val:.2g}"); ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(RESULTS / "pt_vs_ort.png", dpi=150)
print("saved results/pt_vs_ort.png")
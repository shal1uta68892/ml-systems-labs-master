import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import *

torch.set_num_threads(1)
set_seed()
t = time.perf_counter()
model = load_model()
load_ms = (time.perf_counter() - t) * 1e3
x = sample_input(1)


def f():
    model(x)


warm = []
for _ in range(WARMUP):
    t = time.perf_counter_ns()
    f()
    warm.append((time.perf_counter_ns() - t) / 1e6)

lat = time_ms(f, warmup=0, reps=REPS)
s = summarize(lat)
cold_ratio = warm[0] / s["p50"]

out = dict(model_load_ms=load_ms, first_call_ms=warm[0], warmup_ms=warm, latency=s,
           first_call_over_p50=cold_ratio, threads=1)
save_json("latency_summary.json", out)
np.savetxt(RESULTS / "latency_samples.csv", lat, header="latency_ms", comments="")

print(f"first call: {warm[0]:.3f} ms  ({cold_ratio:.1f}x p50)")
print(f"warm-up   : {[round(w, 3) for w in warm]}")
print(f"p50={s['p50']:.3f}  p95={s['p95']:.3f}  p99={s['p99']:.3f}  max={s['max']:.3f} ms  (n={s['n']})")
print("Cold start:", "YES, the first call is noticeably slower" if cold_ratio > 1.5 else "not noticeable (<1.5x p50)")
print("Note: with n=100, p99 is almost the max (1 point) - a limitation of the protocol.")

fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
ax[0].hist(lat, bins=30, color="C0", alpha=0.85)
for k, c in (("p50", "g"), ("p95", "orange"), ("p99", "r")):
    ax[0].axvline(s[k], color=c, ls="--", label=f"{k}={s[k]:.3f} ms")
ax[0].set_xlabel("Latency, ms"); ax[0].set_ylabel("Count"); ax[0].legend()
ax[0].set_title("Single-sample latency, 100 reps")

ax[1].plot(range(1, WARMUP + 1), warm, "o-", color="C3", label="warm-up")
ax[1].plot(range(WARMUP + 1, WARMUP + REPS + 1), lat, ".", color="C0", label="measured")
ax[1].set_yscale("log"); ax[1].set_xlabel("Call index"); ax[1].set_ylabel("Latency, ms (log)")
ax[1].set_title("Cold start: first calls"); ax[1].legend(); ax[1].grid(alpha=0.3)
fig.tight_layout()
fig.savefig(RESULTS / "latency_hist.png", dpi=150)
print("saved results/latency_hist.png")
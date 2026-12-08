import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import *

BATCHES = [1, 2, 4, 8, 16, 32, 64, 128]
GAIN_THRESHOLD = 0.10

torch.set_num_threads(torch.get_num_threads())
set_seed()
model = load_model()

rows = []
for bs in BATCHES:
    x = sample_input(bs)
    lat = time_ms(lambda: model(x))
    s = summarize(lat)
    rows.append(dict(batch=bs, p50_ms=s["p50"], p95_ms=s["p95"],
                     throughput_sps=bs / (s["p50"] / 1e3)))
    print(rows[-1])
df = pd.DataFrame(rows)
df.to_csv(RESULTS / "throughput.csv", index=False)

plateau = None
for i in range(1, len(df)):
    gain = df.throughput_sps[i] / df.throughput_sps[i - 1] - 1
    if gain < GAIN_THRESHOLD:
        plateau = int(df.batch[i - 1])
        break
best = int(df.batch[df.throughput_sps.idxmax()])
print(f"\nThroughput gain < {GAIN_THRESHOLD:.0%} after batch={plateau}; maximum at batch={best}")
save_json("throughput_summary.json", dict(plateau_after_batch=plateau, best_batch=best,
                                          threads=torch.get_num_threads(), gain_threshold=GAIN_THRESHOLD))

fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
ax[0].plot(df.batch, df.throughput_sps, "o-")
ax[0].set_xscale("log", base=2); ax[0].set_xlabel("Batch size"); ax[0].set_ylabel("Throughput, samples/s")
ax[0].set_title("Throughput vs batch size"); ax[0].grid(alpha=0.3)
if plateau:
    ax[0].axvline(plateau, color="r", ls="--", label=f"gain<{GAIN_THRESHOLD:.0%} after {plateau}")
    ax[0].legend()
ax[1].plot(df.batch, df.p50_ms, "o-", color="C1")
ax[1].set_xscale("log", base=2); ax[1].set_yscale("log")
ax[1].set_xlabel("Batch size"); ax[1].set_ylabel("Latency per batch (p50), ms")
ax[1].set_title("Batch latency"); ax[1].grid(alpha=0.3)
fig.tight_layout()
fig.savefig(RESULTS / "throughput.png", dpi=150)
print("saved results/throughput.png")
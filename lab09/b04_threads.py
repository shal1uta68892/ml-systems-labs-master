import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import *

MAXT = os.cpu_count()
THREADS = sorted({t for t in (1, 2, 4, 8) if t <= MAXT} | {MAXT})
BATCHES = (1, 64)

set_seed()
model = load_model()
print("threads:", THREADS)

rows = []
for bs in BATCHES:
    x = sample_input(bs)
    base = None
    for n in THREADS:
        torch.set_num_threads(n)
        lat = time_ms(lambda: model(x))
        p50 = float(np.median(lat))
        base = base or p50
        rows.append(dict(batch=bs, threads=n, p50_ms=p50, speedup=base / p50, ideal=n,
                         efficiency=base / p50 / n))
        print(rows[-1])
df = pd.DataFrame(rows)
df.to_csv(RESULTS / "threads.csv", index=False)

fig, ax = plt.subplots(figsize=(7, 5))
for bs, c in zip(BATCHES, ("C0", "C1")):
    d = df[df.batch == bs]
    ax.plot(d.threads, d.speedup, "o-", color=c, label=f"measured, batch={bs}")
ax.plot(THREADS, THREADS, "k--", label="ideal linear")
ax.set_xlabel("Threads"); ax.set_ylabel("Speedup vs 1 thread")
ax.set_title("Thread scaling"); ax.grid(alpha=0.3); ax.legend()
fig.tight_layout()
fig.savefig(RESULTS / "threads.png", dpi=150)
print("saved results/threads.png")
print("For the report: logical CPUs =", MAXT, "| physical =", system_info()["physical_cpus"],
      "- beyond the number of physical cores, speedup usually drops sharply (hyper-threading).")
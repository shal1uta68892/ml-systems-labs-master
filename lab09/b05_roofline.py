import argparse
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import *

ap = argparse.ArgumentParser()
ap.add_argument("--peak-gflops", type=float, default=None, help="published FP32 peak, GFLOP/s")
ap.add_argument("--peak-bw-gbs", type=float, default=None, help="published RAM bandwidth, GB/s")
ap.add_argument("--threads", type=int, default=None, help="default: all")
args = ap.parse_args()

if args.threads:
    torch.set_num_threads(args.threads)
set_seed()
SIZES = [128, 256, 512, 1024, 2048]
N_ADD = 2 ** 25

rows = []
for n in SIZES:
    a, b = torch.randn(n, n), torch.randn(n, n)
    c = torch.empty(n, n)
    lat = time_ms(lambda: torch.mm(a, b, out=c), warmup=3, reps=20 if n >= 1024 else 50)
    t = float(np.median(lat)) / 1e3
    flops = 2 * n ** 3 / t
    ai = 2 * n ** 3 / (3 * 4 * n * n)
    rows.append(dict(workload=f"matmul {n}", kind="matmul", n=n, time_ms=t * 1e3,
                     gflops=flops / 1e9, gbs=3 * 4 * n * n / t / 1e9, ai=ai))
    print(rows[-1])

a, b, c = torch.randn(N_ADD), torch.randn(N_ADD), torch.empty(N_ADD)
lat = time_ms(lambda: torch.add(a, b, out=c), warmup=3, reps=30)
t = float(np.median(lat)) / 1e3
bw = 3 * 4 * N_ADD / t
rows.append(dict(workload=f"add N=2^25", kind="add", n=N_ADD, time_ms=t * 1e3,
                 gflops=N_ADD / t / 1e9, gbs=bw / 1e9, ai=N_ADD / (3 * 4 * N_ADD)))
print(rows[-1])
df = pd.DataFrame(rows)

proxy = args.peak_gflops is None or args.peak_bw_gbs is None
peak_gflops = args.peak_gflops or df[df.kind == "matmul"].gflops.max()
peak_bw = args.peak_bw_gbs or df.gbs.max()
ridge = peak_gflops / peak_bw
df["pct_peak_flops"] = df.gflops / peak_gflops * 100
df["pct_peak_bw"] = df.gbs / peak_bw * 100
df["bound"] = np.where(df.ai > ridge, "compute-bound", "memory-bound")
df.to_csv(RESULTS / "roofline.csv", index=False)
save_json("roofline_summary.json", dict(peak_gflops=peak_gflops, peak_bw_gbs=peak_bw, ridge_flop_per_byte=ridge,
                                         peaks_are_measured_proxy=proxy, threads=torch.get_num_threads(),
                                         cpu=cpu_name()))

print(df[["workload", "gflops", "gbs", "ai", "pct_peak_flops", "pct_peak_bw", "bound"]].to_string(index=False))
print(f"\nridge point = {ridge:.2f} FLOP/byte (peak {peak_gflops:.1f} GFLOP/s, {peak_bw:.1f} GB/s)")
if proxy:
    print("!!! Peaks = measured maxima (proxy). For the report pass --peak-gflops and --peak-bw-gbs from the CPU documentation.")

fig, ax = plt.subplots(figsize=(8, 5.5))
xs = np.logspace(-2, 3, 200)
ax.plot(xs, np.minimum(peak_gflops, peak_bw * xs), "k-", label="roofline (peaks)")
for _, r in df.iterrows():
    ax.plot(r.ai, r.gflops, "o" if r.kind == "matmul" else "s", ms=8, label=r.workload)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("Arithmetic intensity, FLOP/byte"); ax.set_ylabel("Achieved, GFLOP/s")
ax.set_title("Roofline" + (" (peaks = measured proxy)" if proxy else ""))
ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(RESULTS / "roofline.png", dpi=150)
print("saved results/roofline.png")
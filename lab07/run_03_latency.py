import json
import time
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src import config as C
from src.models import load_model
from src.metrics import full_profile

torch.set_num_threads(C.LAT_THREADS)


def fc1_microbench(model, batch=1, runs=300):
    W = model.fc1.weight.detach().cpu()
    x = torch.randn(W.shape[1], batch)
    out = {}
    try:
        Ws = W.to_sparse_csr()
        for name, fn in (("dense_ms", lambda: W @ x), ("csr_ms", lambda: torch.sparse.mm(Ws, x))):
            for _ in range(30):
                fn()
            ts = []
            for _ in range(runs):
                t = time.perf_counter(); fn(); ts.append((time.perf_counter() - t) * 1e3)
            out[name] = float(np.median(ts))
    except Exception as e:   # some torch builds do not support CSR on CPU
        out["error"] = str(e)
    return out


keys = ["baseline"] + [f"{m}_{s}" for m in ("global", "layer") for s in C.SPARSITIES] \
       + [f"structured_{r}" for r in C.STRUCT_RATIOS]
res = {}
for k in keys:
    model = load_model(C.CKPT_DIR / f"{k}.pt", "cpu")
    res[k] = full_profile(model)
    if k.startswith("global"):
        res[k]["fc1_microbench_bs1"] = fc1_microbench(model, 1)
    print(f"{k:18s} sparsity={res[k]['weight_sparsity']:.2f} lat_bs1={res[k]['lat_bs1']['median_ms']:.3f} ms "
          f"dense={res[k]['dense_kb']:.0f}KB csr={res[k]['csr_kb']:.0f}KB")
json.dump(res, open(C.RES_DIR / "latency.json", "w"), indent=2)

fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.5))
for mode, col in (("global", "C0"), ("layer", "C1")):
    xs = [res[f"{mode}_{s}"]["weight_sparsity"] * 100 for s in C.SPARSITIES]
    a.plot(xs, [res[f"{mode}_{s}"]["lat_bs1"]["median_ms"] for s in C.SPARSITIES], "o-", color=col,
           label=f"{mode} (dense kernels)")
xs = [(1 - res[f"structured_{r}"]["params"] / res["baseline"]["params"]) * 100 for r in C.STRUCT_RATIOS]
a.plot(xs, [res[f"structured_{r}"]["lat_bs1"]["median_ms"] for r in C.STRUCT_RATIOS], "s-", color="C2",
       label="structured (smaller model)")
a.set_xlabel("Sparsity / parameter reduction, %"); a.set_ylabel("Latency, ms (batch=1, CPU)")
a.set_title("Latency"); a.grid(alpha=0.3); a.legend()

xs = [res[f"global_{s}"]["weight_sparsity"] * 100 for s in C.SPARSITIES]
b.plot(xs, [res[f"global_{s}"]["dense_kb"] for s in C.SPARSITIES], "o-", label="dense (state_dict)")
b.plot(xs, [res[f"global_{s}"]["csr_kb"] for s in C.SPARSITIES], "s-", label="CSR")
b.plot(xs, [res[f"global_{s}"]["gzip_kb"] for s in C.SPARSITIES], "^-", label="dense + gzip")
b.set_xlabel("Sparsity, %"); b.set_ylabel("On-disk size, KB"); b.set_title("Size: dense vs sparse (global)")
b.grid(alpha=0.3); b.legend()
fig.tight_layout()
fig.savefig(C.RES_DIR / "latency_size.png", dpi=150)
print("saved results/latency_size.png")
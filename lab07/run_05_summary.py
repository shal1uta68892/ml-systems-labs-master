import json
from src import config as C

R = lambda n: json.load(open(C.RES_DIR / n))
base, prune, lat, dist = R("baseline.json"), R("pruning.json"), R("latency.json"), R("distill.json")
ft = C.FT_EPOCHS


def row(name, acc, epochs, extra, p):
    return (f"| {name} | {acc*100:.2f} | {epochs}{extra} | {p['nonzero']:,} / {p['params']:,} | "
            f"{p['dense_kb']:.0f} / {p['csr_kb']:.0f} | {p['macs']/1e6:.2f} / {p['effective_macs']/1e6:.2f} | "
            f"{p['lat_bs1']['median_ms']:.3f} | {p['energy_proxy_dense_uJ']:.0f} / {p['energy_proxy_ideal_sparse_uJ']:.0f} | "
            f"{p['energy_cpu_power_mJ']:.3f} |")


lines = [
    "| Model | Acc, % | **Data**: epochs | **Model**: nonzero / params | **Model**: dense / CSR, KB | "
    "**Compute**: MMAC dense / effective | **Compute**: latency bs1, ms | **Energy**: proxy uJ dense / ideal-sparse | "
    "**Energy**: latency x P, mJ |",
    "|---|---|---|---|---|---|---|---|---|",
    row("Baseline", base["acc"], C.BASE_EPOCHS, "", lat["baseline"]),
    row("Global 90%", prune["global_0.9"]["acc_after"], C.BASE_EPOCHS, f" + {ft} FT", lat["global_0.9"]),
    row("Layer-wise 90%", prune["layer_0.9"]["acc_after"], C.BASE_EPOCHS, f" + {ft} FT", lat["layer_0.9"]),
    row("Structured 50%", prune["structured_0.5"]["acc_after"], C.BASE_EPOCHS, f" + {ft} FT", lat["structured_0.5"]),
    row("Student (plain)", dist["plain"]["mean"], C.STUDENT_EPOCHS, "", dist["plain"]["profile"]),
    row("Student (KD)", dist["kd"]["mean"], C.STUDENT_EPOCHS, " + teacher soft labels", dist["kd"]["profile"]),
]
text = "\n".join(lines)
print(text)
print(f"\nStudent plain: {dist['plain']['mean']*100:.2f} +- {dist['plain']['std']*100:.2f} %, "
      f"KD: {dist['kd']['mean']*100:.2f} +- {dist['kd']['std']*100:.2f} % (seeds={C.DISTILL_SEEDS})")
open(C.RES_DIR / "summary.md", "w").write(text + "\n")
print("saved results/summary.md -> write your conclusion by hand based on these numbers")
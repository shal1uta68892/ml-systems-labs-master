import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import *

PRUNED_U = "global_0.5"
PRUNED_S = "structured_0.25"

_, test_dl = loaders()
cal = calib_loader(500)
base, pu, ps, ds = load("baseline"), load(PRUNED_U), load(PRUNED_S), load("student_kd")

rows = [
    report("baseline", base, test_dl),
    report(f"pruned unstructured ({PRUNED_U})", pu, test_dl),
    report(f"pruned structured ({PRUNED_S})", ps, test_dl),
    report("distilled (student_kd)", ds, test_dl),
    report("dynamic quant", dynamic_quantize(base), test_dl),
    report("static quant", static_quantize(base, cal), test_dl),
    report("pruned unstr + static", static_quantize(pu, cal), test_dl),
    report("pruned struct + static", static_quantize(ps, cal), test_dl),
    report("distilled + static", static_quantize(ds, cal), test_dl),
]
df = pd.DataFrame(rows)
print(df.to_string(index=False))
df.to_csv(RESULTS / "t5_comparison.csv", index=False)
open(RESULTS / "t5_comparison.md", "w", encoding="utf-8").write(df.to_markdown(index=False))

fig, ax = plt.subplots(1, 2, figsize=(13, 5))
for a, col, lab in [(ax[0], "latency_ms", "Latency (ms, batch=1)"),
                    (ax[1], "size_mb", "Size (MB)")]:
    a.scatter(df[col], df["acc"])
    for _, r in df.iterrows():
        a.annotate(r["name"], (r[col], r["acc"]), fontsize=7, xytext=(3, 3), textcoords="offset points")
    a.set_xlabel(lab); a.set_ylabel("Accuracy (%)"); a.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(RESULTS / "t5_tradeoff.png", dpi=150)
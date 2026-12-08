import copy
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src import config as C
from src.data import get_loaders
from src.models import load_model, save_model
from src.train import set_seed, fit, evaluate
from src.pruning import make_masks, apply_masks, structured_prune
from src.metrics import count_params, weight_sparsity

train_loader, test_loader = get_loaders()
base = load_model(C.CKPT_DIR / "baseline.pt", C.DEVICE)
base_params = count_params(base)
results = {}

for mode in ("global", "layer"):
    for s in C.SPARSITIES:
        set_seed(C.SEED)
        m = copy.deepcopy(base)
        masks = make_masks(m, s, mode)
        apply_masks(m, masks)
        acc_before = evaluate(m, test_loader, C.DEVICE)
        fit(m, train_loader, test_loader, C.FT_EPOCHS, C.FT_LR, C.DEVICE,
            post_step=lambda: apply_masks(m, masks), tag=f"{mode} {s}")   # mask is kept fixed
        acc_after = evaluate(m, test_loader, C.DEVICE)
        key = f"{mode}_{s}"
        save_model(m, C.CKPT_DIR / f"{key}.pt")
        results[key] = dict(mode=mode, target=s, sparsity=weight_sparsity(m),
                            acc_before=acc_before, acc_after=acc_after)
        print(key, results[key])

for r in C.STRUCT_RATIOS:
    set_seed(C.SEED)
    m = structured_prune(base, r)
    acc_before = evaluate(m, test_loader, C.DEVICE)
    fit(m, train_loader, test_loader, C.FT_EPOCHS, C.FT_LR, C.DEVICE, tag=f"structured {r}")
    acc_after = evaluate(m, test_loader, C.DEVICE)
    key = f"structured_{r}"
    save_model(m, C.CKPT_DIR / f"{key}.pt")
    results[key] = dict(mode="structured", target=r, sparsity=1 - count_params(m) / base_params,
                        widths=m.cfg, acc_before=acc_before, acc_after=acc_after)
    print(key, results[key])

json.dump(results, open(C.RES_DIR / "pruning.json", "w"), indent=2)

fig, ax = plt.subplots(figsize=(7.5, 4.8))
for mode, col in (("global", "C0"), ("layer", "C1"), ("structured", "C2")):
    rows = sorted((v for v in results.values() if v["mode"] == mode), key=lambda v: v["sparsity"])
    x = [v["sparsity"] * 100 for v in rows]
    ax.plot(x, [v["acc_after"] * 100 for v in rows], "o-", color=col, label=f"{mode} + fine-tune")
    ax.plot(x, [v["acc_before"] * 100 for v in rows], "x--", color=col, alpha=0.6, label=f"{mode} (no fine-tune)")
ax.set_xlabel("Parameters removed, % (structured: actual reduction in #params)")
ax.set_ylabel("Test accuracy, %")
ax.set_title("Accuracy vs sparsity")
ax.grid(alpha=0.3)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(C.RES_DIR / "sparsity_curve.png", dpi=150)
print("saved results/sparsity_curve.png")
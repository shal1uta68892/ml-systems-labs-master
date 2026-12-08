import json
import numpy as np
from src import config as C
from src.data import get_loaders
from src.models import CNN, load_model, save_model
from src.train import set_seed, fit, evaluate
from src.distill import kd_loss_fn
from src.metrics import full_profile

train_loader, test_loader = get_loaders()
teacher = load_model(C.CKPT_DIR / "baseline.pt", C.DEVICE)
teacher_acc = evaluate(teacher, test_loader, C.DEVICE)
print("teacher acc:", teacher_acc)

runs = {"plain": [], "kd": []}
for seed in C.DISTILL_SEEDS:
    set_seed(seed)
    s = CNN(**C.STUDENT_CFG).to(C.DEVICE)
    fit(s, train_loader, test_loader, C.STUDENT_EPOCHS, C.LR, C.DEVICE, tag=f"plain seed{seed}")
    runs["plain"].append(evaluate(s, test_loader, C.DEVICE))
    if seed == C.DISTILL_SEEDS[0]:
        save_model(s, C.CKPT_DIR / "student_plain.pt")

    set_seed(seed)
    s = CNN(**C.STUDENT_CFG).to(C.DEVICE)
    fit(s, train_loader, test_loader, C.STUDENT_EPOCHS, C.LR, C.DEVICE,
        loss_fn=kd_loss_fn(teacher, C.KD_T, C.KD_ALPHA), tag=f"kd seed{seed}")
    runs["kd"].append(evaluate(s, test_loader, C.DEVICE))
    if seed == C.DISTILL_SEEDS[0]:
        save_model(s, C.CKPT_DIR / "student_kd.pt")

out = {"teacher_acc": teacher_acc, "T": C.KD_T, "alpha": C.KD_ALPHA, "epochs": C.STUDENT_EPOCHS}
for k in ("plain", "kd"):
    out[k] = {"accs": runs[k], "mean": float(np.mean(runs[k])), "std": float(np.std(runs[k]))}
    out[k]["profile"] = full_profile(load_model(C.CKPT_DIR / f"student_{k}.pt", "cpu"))
json.dump(out, open(C.RES_DIR / "distill.json", "w"), indent=2)
print(f"plain: {out['plain']['mean']:.4f} +- {out['plain']['std']:.4f}")
print(f"kd   : {out['kd']['mean']:.4f} +- {out['kd']['std']:.4f}")
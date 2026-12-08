import json
from src import config as C
from src.data import get_loaders
from src.models import CNN, save_model
from src.train import set_seed, fit, evaluate
from src.metrics import full_profile

set_seed(C.SEED)
train_loader, test_loader = get_loaders()
model = CNN(**C.BASE_CFG).to(C.DEVICE)
print("params:", sum(p.numel() for p in model.parameters()))

t = fit(model, train_loader, test_loader, C.BASE_EPOCHS, C.LR, C.DEVICE, tag="baseline")
acc = evaluate(model, test_loader, C.DEVICE)
save_model(model, C.CKPT_DIR / "baseline.pt")

prof = full_profile(model)
out = {"acc": acc, "train_time_s": t, "epochs": C.BASE_EPOCHS, **prof}
json.dump(out, open(C.RES_DIR / "baseline.json", "w"), indent=2)
print(json.dumps(out, indent=2))
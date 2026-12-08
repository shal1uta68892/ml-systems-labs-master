import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import *

W = load("baseline").fc1.weight.detach().clone()
print("tensor shape:", tuple(W.shape))


def quant(W, bits, per_channel):
    qmax = 2 ** (bits - 1) - 1
    amax = W.abs().amax(dim=1, keepdim=True) if per_channel else W.abs().max()
    scale = amax.clamp(min=1e-12) / qmax
    q = torch.clamp(torch.round(W / scale), -qmax - 1, qmax).to(torch.int8)
    return q.float() * scale, q


rows = []
for bits in (8, 4, 2):
    for pc in (False, True):
        Wd, q = quant(W, bits, pc)
        rows.append(dict(bits=bits, scaling="per-channel" if pc else "per-tensor",
                         mse=((W - Wd) ** 2).mean().item(),
                         q_min=int(q.min()), q_max=int(q.max())))
df = pd.DataFrame(rows)
print(df.to_string(index=False))
df.to_csv(RESULTS / "t1_manual_quant.csv", index=False)

pv = df.pivot(index="bits", columns="scaling", values="mse")
pv.plot(marker="o", logy=True)
plt.ylabel("MSE (log)"); plt.title("fc1.weight quantization error")
plt.savefig(RESULTS / "t1_mse.png", dpi=150)
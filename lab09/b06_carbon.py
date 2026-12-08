import argparse
import time
import warnings
import torch.nn.functional as F
from codecarbon import OfflineEmissionsTracker
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from common import *

warnings.filterwarnings("ignore", category=FutureWarning)

ap = argparse.ArgumentParser()
ap.add_argument("--country", default="POL", help="ISO-3 country code for grid carbon intensity")
ap.add_argument("--epochs", type=int, default=1)
ap.add_argument("--infer-n", type=int, default=20000, help="number of single-sample inferences")
ap.add_argument("--data-dir", default=None)
args = ap.parse_args()

torch.set_num_threads(torch.get_num_threads())
set_seed()
tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.2860,), (0.3530,))])
data_dir = args.data_dir or find_data_dir()
train = datasets.FashionMNIST(data_dir, train=True, download=True, transform=tf)
loader = DataLoader(train, batch_size=128, shuffle=True, generator=torch.Generator().manual_seed(SEED))


def run_tracked(name, fn):
    tr = OfflineEmissionsTracker(country_iso_code=args.country, measure_power_secs=1,
                                 save_to_file=False, log_level="error", project_name=name)
    tr.start()
    t = time.perf_counter()
    try:
        fn()
    finally:
        dur = time.perf_counter() - t
        kg = tr.stop()
    d = getattr(tr, "final_emissions_data", None)
    g = lambda k: float(getattr(d, k, float("nan")) or 0.0) if d is not None else float("nan")
    res = dict(run=name, duration_s=dur, emissions_kg_co2e=float(kg or 0.0),
               energy_kwh=g("energy_consumed"), cpu_energy_kwh=g("cpu_energy"),
               ram_energy_kwh=g("ram_energy"), gpu_energy_kwh=g("gpu_energy"),
               cpu_power_w=g("cpu_power"), country=args.country)
    print(res)
    return res


def train_fn():
    model = CNN().train()
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    with torch.enable_grad():
        for _ in range(args.epochs):
            for x, y in loader:
                loss = F.cross_entropy(model(x), y)
                opt.zero_grad(); loss.backward(); opt.step()


model = load_model()
x1 = sample_input(1)


def infer_fn():
    for _ in range(args.infer_n):
        model(x1)


r_train = run_tracked("training_1_run", train_fn)
r_inf = run_tracked("inference_run", infer_fn)
r_inf["n_inferences"] = args.infer_n
r_inf["energy_per_inference_wh"] = r_inf["energy_kwh"] * 1000 / args.infer_n
r_inf["co2_per_inference_g"] = r_inf["emissions_kg_co2e"] * 1000 / args.infer_n
r_train["epochs"] = args.epochs

notes = [
    "CodeCarbon does NOT measure wall-socket power: CPU/RAM energy comes from RAPL (if available) or is estimated from TDP and utilization.",
    "Power is modelled approximately for the whole machine/process; background OS processes end up in the result.",
    "Carbon intensity is a country average (not hourly/local), so CO2 = energy x an averaged factor.",
    "Embodied carbon of hardware, cooling, data-center PUE, network and data storage are not included.",
    "Short runs (seconds) have low resolution: the sampling interval is 1 s.",
]
save_json("carbon.json", dict(training=r_train, inference=r_inf, why_estimates=notes))
print("\nTraining / inference energy ratio per ONE inference:",
      f"{r_train['energy_kwh'] / max(r_inf['energy_kwh'] / args.infer_n, 1e-18):.3g}x")
print("\n".join("- " + n for n in notes))
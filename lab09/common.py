import gc
import json
import os
import platform
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SEED = 42
WARMUP = 10
REPS = 100

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

CKPT_CANDIDATES = [
    REPO / "lab08" / "models" / "baseline.pt",
    REPO / "lab07" / "checkpoints" / "baseline.pt",
    ROOT / "baseline.pt",
]
DATA_CANDIDATES = [REPO / "lab07" / "data", ROOT / "data"]

torch.set_grad_enabled(False)


class CNN(nn.Module):

    def __init__(self, c1=32, c2=64, c3=128, hidden=150):
        super().__init__()
        self.cfg = dict(c1=c1, c2=c2, c3=c3, hidden=hidden)
        self.conv1 = nn.Conv2d(1, c1, 3, padding=1)
        self.conv2 = nn.Conv2d(c1, c2, 3, padding=1)
        self.conv3 = nn.Conv2d(c2, c3, 3, padding=1)
        self.fc1 = nn.Linear(c3 * 7 * 7, hidden)
        self.fc2 = nn.Linear(hidden, 10)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = F.relu(self.conv3(x))
        x = F.relu(self.fc1(x.flatten(1)))
        return self.fc2(x)


def find_checkpoint():
    for p in CKPT_CANDIDATES:
        if p.exists():
            return p
    raise FileNotFoundError("baseline.pt not found. Searched: " + ", ".join(map(str, CKPT_CANDIDATES)))


def load_model():
    ck = torch.load(find_checkpoint(), map_location="cpu")
    m = CNN(**ck["cfg"])
    m.load_state_dict(ck["state"])
    return m.eval()


def find_data_dir():
    for p in DATA_CANDIDATES:
        if (p / "FashionMNIST").exists():
            return p
    return DATA_CANDIDATES[0]


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def sample_input(batch=1):
    g = torch.Generator().manual_seed(SEED)
    return torch.randn(batch, 1, 28, 28, generator=g)


def time_ms(fn, warmup=WARMUP, reps=REPS):
    for _ in range(warmup):
        fn()
    out = np.empty(reps)
    gc.collect()
    gc.disable()
    try:
        for i in range(reps):
            t = time.perf_counter_ns()
            fn()
            out[i] = (time.perf_counter_ns() - t) / 1e6
    finally:
        gc.enable()
    return out


def summarize(a):
    a = np.asarray(a, dtype=float)
    return dict(
        n=int(a.size),
        p50=float(np.percentile(a, 50)),
        p95=float(np.percentile(a, 95)),
        p99=float(np.percentile(a, 99)),
        mean=float(a.mean()),
        std=float(a.std(ddof=1)) if a.size > 1 else 0.0,
        min=float(a.min()),
        max=float(a.max()),
    )


def cpu_name():
    try:
        if sys.platform.startswith("win"):
            import winreg
            k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                               r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        if sys.platform == "darwin":
            return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"],
                                           text=True).strip()
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for line in f:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "unknown"


def system_info():
    import psutil
    info = dict(
        cpu=cpu_name(),
        machine=platform.machine(),
        os=platform.platform(),
        python=sys.version.split()[0],
        logical_cpus=os.cpu_count(),
        physical_cpus=psutil.cpu_count(logical=False),
        ram_gb=round(psutil.virtual_memory().total / 1e9, 1),
        torch=torch.__version__,
        torch_threads_default=torch.get_num_threads(),
        seed=SEED, warmup=WARMUP, reps=REPS,
    )
    try:
        import onnxruntime as ort
        info["onnxruntime"] = ort.__version__
    except Exception:
        pass
    b = psutil.sensors_battery()
    info["battery_plugged_in"] = None if b is None else bool(b.power_plugged)
    return info


def save_json(name, obj):
    with open(RESULTS / name, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
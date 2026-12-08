import copy, io, platform, time
from pathlib import Path

import torch
import torch.nn as nn
import torch.ao.quantization as tq
from torch.ao.quantization import QuantStub, DeQuantStub
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

torch.set_num_threads(1)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT.parent / "lab07" / "data"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
MODELS.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)

BACKEND = "qnnpack" if platform.machine().lower() in ("arm64", "aarch64") else "fbgemm"
TF = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.2860,), (0.3530,))])


class CNN(nn.Module):
    def __init__(self, c1=32, c2=64, c3=128, hidden=150):
        super().__init__()
        self.cfg = dict(c1=c1, c2=c2, c3=c3, hidden=hidden)
        self.quant = QuantStub()
        self.dequant = DeQuantStub()
        self.conv1 = nn.Conv2d(1, c1, 3, padding=1)
        self.relu1 = nn.ReLU()
        self.conv2 = nn.Conv2d(c1, c2, 3, padding=1)
        self.relu2 = nn.ReLU()
        self.conv3 = nn.Conv2d(c2, c3, 3, padding=1)
        self.relu3 = nn.ReLU()
        self.pool = nn.MaxPool2d(2)
        self.fc1 = nn.Linear(c3 * 7 * 7, hidden)
        self.relu4 = nn.ReLU()
        self.fc2 = nn.Linear(hidden, 10)

    def forward(self, x):
        x = self.quant(x)
        x = self.pool(self.relu1(self.conv1(x)))   # 28 -> 14
        x = self.pool(self.relu2(self.conv2(x)))   # 14 -> 7
        x = self.relu3(self.conv3(x))
        x = self.relu4(self.fc1(torch.flatten(x, 1)))
        x = self.fc2(x)
        return self.dequant(x)


def load(name):
    ck = torch.load(MODELS / f"{name}.pt", map_location="cpu")
    m = CNN(**ck["cfg"])
    m.load_state_dict(ck["state"])
    return m.eval()


def loaders(bs=128):
    tr = datasets.FashionMNIST(DATA_DIR, train=True, download=True, transform=TF)
    te = datasets.FashionMNIST(DATA_DIR, train=False, download=True, transform=TF)
    return DataLoader(tr, bs, shuffle=True), DataLoader(te, 512)


def calib_loader(n=500, seed=0):
    ds = datasets.FashionMNIST(DATA_DIR, train=True, download=True, transform=TF)
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(len(ds), generator=g)[:n].tolist()
    return DataLoader(Subset(ds, idx), batch_size=50)


@torch.no_grad()
def evaluate(model, loader):
    model.cpu().eval()
    ok = n = 0
    for x, y in loader:
        ok += (model(x).argmax(1) == y).sum().item()
        n += len(y)
    return ok / n


@torch.no_grad()
def latency_ms(model, n=300, warmup=30):
    model.cpu().eval()
    x = torch.randn(1, 1, 28, 28)
    for _ in range(warmup):
        model(x)
    t = time.perf_counter()
    for _ in range(n):
        model(x)
    return (time.perf_counter() - t) / n * 1000


def size_mb(model):
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.tell() / 1e6


def report(name, model, test_loader):
    r = dict(name=name,
             acc=round(evaluate(model, test_loader) * 100, 2),
             size_mb=round(size_mb(model), 4),
             latency_ms=round(latency_ms(model), 4))
    print(r)
    return r


def dynamic_quantize(model):
    torch.backends.quantized.engine = BACKEND
    return tq.quantize_dynamic(copy.deepcopy(model).cpu().eval(), {nn.Linear}, dtype=torch.qint8)


def static_quantize(model, calib):
    torch.backends.quantized.engine = BACKEND
    m = copy.deepcopy(model).cpu().eval()
    m.qconfig = tq.get_default_qconfig(BACKEND)
    tq.fuse_modules(m, [["conv1", "relu1"], ["conv2", "relu2"],
                        ["conv3", "relu3"], ["fc1", "relu4"]], inplace=True)
    tq.prepare(m, inplace=True)
    with torch.no_grad():
        for x, _ in calib:
            m(x)
    tq.convert(m, inplace=True)
    return m
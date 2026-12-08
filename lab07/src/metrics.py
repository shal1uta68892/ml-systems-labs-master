import copy
import gzip
import io
import time
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
from . import config as C


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def count_nonzero(model):
    return int(sum((p != 0).sum().item() for p in model.parameters()))


def weight_sparsity(model):
    tot = z = 0
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            tot += m.weight.numel()
            z += (m.weight == 0).sum().item()
    return z / tot


def _dense_blob(model):
    buf = io.BytesIO()
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, buf)
    return buf.getvalue()


def dense_bytes(model):
    return len(_dense_blob(model))


def gzip_bytes(model):
    return len(gzip.compress(_dense_blob(model)))


def sparse_csr_bytes(model):
    total = 0
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            W = m.weight.detach().cpu().numpy().reshape(m.weight.shape[0], -1)
            csr = sp.csr_matrix(W)
            total += csr.data.nbytes + csr.indices.nbytes + csr.indptr.nbytes + m.bias.numel() * 4
    return total


@torch.no_grad()
def count_macs(model, effective=False):
    total = 0
    hooks = []

    def hook(m, inp, out):
        nonlocal total
        macs = m.weight.numel() * (out.shape[2] * out.shape[3] if isinstance(m, nn.Conv2d) else 1)
        if effective:
            macs *= (m.weight != 0).float().mean().item()
        total += macs

    cpu_model = copy.deepcopy(model).cpu().eval()
    for m in cpu_model.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            hooks.append(m.register_forward_hook(hook))
    cpu_model(torch.zeros(1, 1, 28, 28))
    for h in hooks:
        h.remove()
    return float(total)


@torch.inference_mode()
def measure_latency(model, batch=1):
    torch.set_num_threads(C.LAT_THREADS)
    m = copy.deepcopy(model).cpu().eval()
    x = torch.randn(batch, 1, 28, 28)
    for _ in range(C.LAT_WARMUP):
        m(x)
    ts = []
    for _ in range(C.LAT_RUNS):
        t = time.perf_counter()
        m(x)
        ts.append((time.perf_counter() - t) * 1e3)
    return {"median_ms": float(np.median(ts)), "p95_ms": float(np.percentile(ts, 95))}


def energy_proxy_uJ(macs, nnz_params):
    return macs * C.PJ_PER_MAC * 1e-6 + nnz_params * C.PJ_PER_DRAM_WORD * 1e-6


def full_profile(model):
    model = model.cpu()
    nnz = count_nonzero(model)
    macs, eff = count_macs(model), count_macs(model, effective=True)
    lat1, lat128 = measure_latency(model, 1), measure_latency(model, 128)
    return {
        "params": count_params(model),
        "nonzero": nnz,
        "weight_sparsity": weight_sparsity(model),
        "dense_kb": dense_bytes(model) / 1024,
        "gzip_kb": gzip_bytes(model) / 1024,
        "csr_kb": sparse_csr_bytes(model) / 1024,
        "macs": macs,
        "effective_macs": eff,
        "lat_bs1": lat1,
        "lat_bs128": lat128,
        "energy_proxy_dense_uJ": energy_proxy_uJ(macs, count_params(model)),
        "energy_proxy_ideal_sparse_uJ": energy_proxy_uJ(eff, nnz),
        "energy_cpu_power_mJ": lat1["median_ms"] * C.CPU_POWER_W,  # ms * W = mJ
    }
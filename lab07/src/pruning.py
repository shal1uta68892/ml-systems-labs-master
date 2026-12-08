import torch
import torch.nn as nn
from .models import CNN


def prunable(model):
    return [(n, m) for n, m in model.named_modules() if isinstance(m, (nn.Conv2d, nn.Linear))]


@torch.no_grad()
def make_masks(model, sparsity, mode):
    layers = prunable(model)
    if sparsity <= 0:
        return {n: torch.ones_like(m.weight) for n, m in layers}
    masks = {}
    if mode == "global":
        allw = torch.cat([m.weight.abs().flatten() for _, m in layers])
        thr = torch.kthvalue(allw, int(sparsity * allw.numel())).values
        for n, m in layers:
            masks[n] = (m.weight.abs() > thr).float()
    elif mode == "layer":
        for n, m in layers:
            w = m.weight.abs()
            thr = torch.kthvalue(w.flatten(), max(1, int(sparsity * w.numel()))).values
            masks[n] = (w > thr).float()
    else:
        raise ValueError(mode)
    return masks


@torch.no_grad()
def apply_masks(model, masks):
    for n, m in prunable(model):
        m.weight.mul_(masks[n])


@torch.no_grad()
def structured_prune(model, ratio):
    dev = next(model.parameters()).device
    keep = {}
    for name in ("conv1", "conv2", "conv3"):
        conv = getattr(model, name)
        norms = conv.weight.flatten(1).norm(p=2, dim=1)
        k = max(1, int(round(conv.out_channels * (1 - ratio))))
        keep[name] = torch.topk(norms, k).indices.sort().values
    k1, k2, k3 = keep["conv1"], keep["conv2"], keep["conv3"]
    new = CNN(c1=len(k1), c2=len(k2), c3=len(k3), hidden=model.cfg["hidden"]).to(dev)
    new.conv1.weight.copy_(model.conv1.weight[k1]);          new.conv1.bias.copy_(model.conv1.bias[k1])
    new.conv2.weight.copy_(model.conv2.weight[k2][:, k1]);   new.conv2.bias.copy_(model.conv2.bias[k2])
    new.conv3.weight.copy_(model.conv3.weight[k3][:, k2]);   new.conv3.bias.copy_(model.conv3.bias[k3])
    cols = (k3[:, None] * 49 + torch.arange(49, device=k3.device)[None]).flatten()  # channel j -> columns j*49..j*49+48
    new.fc1.weight.copy_(model.fc1.weight[:, cols]);         new.fc1.bias.copy_(model.fc1.bias)
    new.fc2.load_state_dict(model.fc2.state_dict())
    return new
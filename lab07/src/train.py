import time
import random
import numpy as np
import torch
import torch.nn.functional as F


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = n = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        correct += (model(x).argmax(1) == y).sum().item()
        n += y.numel()
    return correct / n


def fit(model, train_loader, test_loader, epochs, lr, device, loss_fn=None, post_step=None, tag=""):
    loss_fn = loss_fn or (lambda out, x, y: F.cross_entropy(out, y))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        total = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), x, y)
            loss.backward()
            opt.step()
            if post_step:
                post_step()
            total += loss.item() * y.size(0)
        acc = evaluate(model, test_loader, device)
        print(f"[{tag}] epoch {ep}/{epochs} loss={total / len(train_loader.dataset):.4f} test_acc={acc:.4f}")
    return time.time() - t0
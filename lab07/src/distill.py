import torch
import torch.nn.functional as F


def kd_loss_fn(teacher, T, alpha):
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    def fn(s_logits, x, y):
        with torch.no_grad():
            t_logits = teacher(x)
        ce = F.cross_entropy(s_logits, y)
        kl = F.kl_div(F.log_softmax(s_logits / T, dim=1), F.softmax(t_logits / T, dim=1), reduction="batchmean")
        return alpha * ce + (1 - alpha) * T * T * kl

    return fn
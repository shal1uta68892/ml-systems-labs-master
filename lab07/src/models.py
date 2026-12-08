import torch
import torch.nn as nn
import torch.nn.functional as F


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
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)   # 28 -> 14
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)   # 14 -> 7
        x = F.relu(self.conv3(x))
        x = F.relu(self.fc1(x.flatten(1)))
        return self.fc2(x)


def save_model(model, path):
    torch.save({"cfg": model.cfg, "state": model.state_dict()}, path)


def load_model(path, device="cpu"):
    ck = torch.load(path, map_location="cpu")
    m = CNN(**ck["cfg"])
    m.load_state_dict(ck["state"])
    return m.to(device)
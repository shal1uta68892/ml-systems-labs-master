import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from .config import DATA_DIR, BATCH_SIZE, SEED


def get_loaders(batch_size=BATCH_SIZE):
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.2860,), (0.3530,))])
    train = datasets.FashionMNIST(DATA_DIR, train=True, download=True, transform=tf)
    test = datasets.FashionMNIST(DATA_DIR, train=False, download=True, transform=tf)
    g = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(train, batch_size=batch_size, shuffle=True, num_workers=0, generator=g)
    test_loader = DataLoader(test, batch_size=512, shuffle=False, num_workers=0)
    return train_loader, test_loader
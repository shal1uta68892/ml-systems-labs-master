from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CKPT_DIR = ROOT / "checkpoints"
RES_DIR = ROOT / "results"
for d in (DATA_DIR, CKPT_DIR, RES_DIR):
    d.mkdir(exist_ok=True)

SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

BATCH_SIZE = 128
BASE_EPOCHS = 10
LR = 1e-3
FT_EPOCHS = 3
FT_LR = 5e-4

SPARSITIES = [0, 0.25, 0.5, 0.75, 0.9, 0.95]
STRUCT_RATIOS = [0.10, 0.25, 0.50]

BASE_CFG = dict(c1=32, c2=64, c3=128, hidden=150)
STUDENT_CFG = dict(c1=16, c2=32, c3=64, hidden=24)

KD_T = 4.0
KD_ALPHA = 0.5
STUDENT_EPOCHS = 10
DISTILL_SEEDS = [0, 1, 2]
LAT_THREADS = 1
LAT_WARMUP = 30
LAT_RUNS = 300
PJ_PER_MAC = 4.6
PJ_PER_DRAM_WORD = 640.0
CPU_POWER_W = 15.0
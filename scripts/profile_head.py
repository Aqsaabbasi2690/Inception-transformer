"""Time forward+backward of the Inceptive head components under different CUDA settings."""
import sys
import time
from pathlib import Path
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.models.inception import InceptionModule, InceptiveHead

dev = torch.device("cuda")
B, L, D, C = 32, 128, 768, 2


def bench(fn, n=10, warm=3):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / n * 1000


def run(label):
    h = torch.randn(B, L, D, device=dev, requires_grad=True)
    r = torch.randn(B, L, 832, device=dev, requires_grad=True)
    mask = torch.ones(B, L, dtype=torch.long, device=dev)
    inc = InceptionModule(D, 16).to(dev).train()
    head = InceptiveHead(D, C, 16).to(dev).train()
    attn = nn.MultiheadAttention(832, 8, dropout=0.1, batch_first=True).to(dev).train()
    t_inc = bench(lambda: inc(h).sum().backward())
    t_att = bench(lambda: attn(r, r, r, need_weights=False)[0].sum().backward())
    t_head = bench(lambda: head(h, mask).sum().backward())
    ks = []
    for k in (2, 3, 5, 7):
        conv = nn.Conv1d(D, 16, k).to(dev)
        x = torch.randn(B, D, L + k - 1, device=dev, requires_grad=True)
        ks.append(f"k{k}={bench(lambda: conv(x).sum().backward()):.1f}")
    print(f"{label:24s} inception={t_inc:7.1f}  attention={t_att:7.1f}  full_head={t_head:7.1f} ms | "
          f"conv alone: {' '.join(ks)}")


print(f"GPU: {torch.cuda.get_device_name(0)}, torch {torch.__version__}, "
      f"cuDNN {torch.backends.cudnn.version()}")
run("default")
torch.backends.cudnn.benchmark = True
run("cudnn.benchmark")
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
run("benchmark + tf32")
torch.backends.cudnn.enabled = False
run("cudnn disabled")
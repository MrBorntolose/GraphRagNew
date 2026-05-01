import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.path.insert(0, r"c:\Users\ASUS\Downloads\2wikimultihop-main\2wikimultihop-main")
import torch
from experiments.train_path_gat import PathScorer

m = PathScorer(384, 256, 4, 0.15)
x = torch.randn(10, 384)
ei = torch.randint(0, 10, (2, 30))
ea = torch.randn(30, 384)
pn = torch.randint(0, 10, (5, 3))
pm = torch.ones(5, 3)
qe = torch.randn(384)
nqe = torch.randn(10, 384)

try:
    out = m(x, ei, ea, pn, pm, qe.unsqueeze(0).expand(5, -1), nqe)
    total = sum(p.numel() for p in m.parameters())
    result = f"Output shape: {out.shape}\nTotal params: {total:,}\nPASSED"
except Exception as e:
    result = f"FAILED: {e}"

with open(r"c:\Users\ASUS\Downloads\2wikimultihop-main\2wikimultihop-main\_model_check.txt", "w") as f:
    f.write(result)

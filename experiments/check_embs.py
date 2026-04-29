import torch, os, sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "artifacts", "precomputed_embs.pt")
print(f'Exists: {os.path.exists(p)}, Size: {os.path.getsize(p)//1024//1024}MB')
d = torch.load(p, map_location='cpu', weights_only=True)
print(f'Keys: {len(d)}')
keys = list(d.keys())[:5]
for k in keys:
    print(f'  Key: {k[:60]}... dim: {d[k].shape}')

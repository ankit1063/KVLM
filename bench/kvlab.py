"""Fit codecs that store one small code per token for the keys and values of all layers.

    python bench/kvlab.py cal.bin out-folder        (cal.bin comes from `kvlab dump`)

Follows "The 2KB Token" (arXiv 2612.40502): remove the rotating key mean, weight every direction
by its effect on attention, then code linearly. Written from the paper; no code was reused.
`flat` gives every code element 4 bits, as the paper does. `mixed` is our own variant: elements
with a large spread get 8 bits, small ones 4 or 2, chosen to minimise the error for the size.
"""
import struct, sys, time
from pathlib import Path
import numpy as np, torch

src, out = sys.argv[1], Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
with open(src, "rb") as f:
    docs, length, layers, kvh = struct.unpack("<4I", f.read(16))
    freqs = torch.tensor(np.fromfile(f, "<f4", 64))
    width = layers * 2 * kvh * 128
    x = torch.tensor(np.fromfile(f, "<f2", docs * length * width).astype("f4")).view(-1, width)
    gram = torch.tensor(np.fromfile(f, "<f4", 2 * layers * kvh * 128 * 128)).view(2, layers, kvh, 128, 128)
n = len(x)
pos = torch.arange(length).repeat(docs)

# The mean key before rotation, and its rotated copy for every position.
angle = pos[:, None].float() * freqs
cos, sin = angle.cos(), angle.sin()
h = x.view(n, layers, 2, kvh, 128)
key_mean = torch.zeros(layers, 2, kvh, 128)
for l in range(layers):
    for k in range(kvh):
        a, b = h[:, l, 0, k, :64], h[:, l, 0, k, 64:]
        ma, mb = (a * cos + b * sin).mean(0), (b * cos - a * sin).mean(0)
        key_mean[l, 0, k] = torch.cat([ma, mb])
        a -= ma * cos - mb * sin
        b -= ma * sin + mb * cos
mean = x.mean(0)
x -= mean

# Square roots of the weightings; every key or value block then gets unit energy.
fwd, inv = [], []
for l in range(layers):
    for part in range(2):
        roots = []
        for k in range(kvh):
            w, u = torch.linalg.eigh(gram[part, l, k].double())
            w = w.clamp_min(w.max() * 1e-4).sqrt()
            roots.append(((u * w) @ u.T, (u / w) @ u.T))
        lo = (l * 2 + part) * kvh * 128
        block = torch.cat([x[:, lo + k * 128 : lo + k * 128 + 128] @ roots[k][0].float() for k in range(kvh)], 1)
        s = block.pow(2).mean().sqrt()
        x[:, lo : lo + kvh * 128] = block / s
        for k in range(kvh):
            fwd.append((roots[k][0] / s).float())
            inv.append((roots[k][1] * s).float())
t = time.time()
cov = (x.T @ x).double() / n
var, basis = torch.linalg.eigh(cov)
var, basis = var.flip(0), basis.flip(1).float()
print(f"eigen {time.time() - t:.0f}s; energy kept by 256/512/1024/2048 directions:",
      [f"{var[:m].sum() / var.sum():.3f}" for m in (256, 512, 1024, 2048)])

# Best step for a unit normal at each bit width, and the error it leaves.
g = torch.randn(200000)
STEP = {}
for b in (2, 4, 8):
    top = (2**b - 1) / 2
    STEP[b] = min((((g - ((g / s - 0.5).round() + 0.5).clamp(-top, top) * s) ** 2).mean().item(), s)
                  for s in torch.linspace(0.005, 1.6, 320).tolist())
print("steps", STEP)


def save(name, bits):
    m = len(bits)
    spread = var[:m].float().sqrt()
    step = spread * torch.tensor([STEP[int(b)][1] for b in bits])
    top = (2.0 ** bits - 1) / 2
    code = ((x @ basis[:, :m] / step - 0.5).round() + 0.5)
    code = torch.minimum(torch.maximum(code, -top), top)
    # Refit the decoder on the rounded codes.
    a = (code.T @ code).double()
    a += torch.eye(m) * a.diagonal().mean() * 1e-5
    dec = torch.linalg.solve(a, (code.T @ x).double()).float()
    err = (x - code @ dec).pow(2).mean().item() / x.pow(2).mean().item()
    enc = (basis[:, :m] / step).T.contiguous()
    for i in range(len(fwd)):
        c = slice(i * 128, i * 128 + 128)
        enc[:, c], dec[:, c] = enc[:, c] @ fwd[i].T, dec[:, c] @ inv[i]
    size = int(bits.sum()) // 8
    with open(out / f"{name}-{size}B.codec", "wb") as f:
        for v in (torch.tensor([float(m)]), bits, key_mean.reshape(-1), mean, enc, dec):
            v.float().numpy().astype("<f4").tofile(f)
    print(f"{name}-{size}B: {m} elements, error {err:.3f}", flush=True)


for size in (512, 1024, 2048):
    save("flat", torch.full((size * 2,), 4.0))
    # Greedy bit allocation: give the next bits to the element where they remove the most error.
    gain = []
    v = var.tolist()
    for i in range(min(width, size * 4)):
        e2, e4, e8 = (v[i] * STEP[b][0] for b in (2, 4, 8))
        gain += [((v[i] - e2) / 2, i, 2), ((e2 - e4) / 2, i, 4), ((e4 - e8) / 4, i, 8)]
    bits, left = torch.zeros(width), size * 8
    for _, i, b in sorted(gain, reverse=True):
        cost = b - int(bits[i])
        if cost <= left:
            bits[i], left = b, left - cost
    save("mixed", bits[: int((bits > 0).sum())])

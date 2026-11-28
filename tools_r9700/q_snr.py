"""How much does 8-bit storage distort the real 14B weights? CPU only.
usage: q_snr.py SHARD.safetensors [max_tensors=16]
For every 2D weight >= 2^20 elements: signal-to-noise ratio (dB, higher is better) of
  bf16 (what upstream uses), int8 per-row scale, fp8 with power-of-two row scale, fp8 plain cast (ComfyUI style)."""
import pathlib as _pl, sys as _sy
_REPO = _pl.Path(__file__).resolve().parents[1]; _sy.path.insert(0, str(_REPO))
from r9700.paths import HOME as _HOME
import sys, torch
sys.path.insert(0, str(_HOME))
from safetensors import safe_open
from r9700.qlinear import quantize

path = sys.argv[1]; limit = int(sys.argv[2]) if len(sys.argv) > 2 else 16
snr = lambda w, a: float(10 * torch.log10(w.pow(2).sum() / (w - a).pow(2).sum().clamp_min(1e-30)))
rows = []; tot = {k: [0.0, 0.0] for k in ("bf16", "int8", "fp8", "fp8plain")}
with safe_open(path, "pt") as f:
    keys = [k for k in f.keys() if k.endswith(".weight")]
    for k in keys:
        w = f.get_tensor(k)
        if w.dim() != 2 or w.numel() < (1 << 20):
            continue
        w = w.float(); ap = {"bf16": w.to(torch.bfloat16).float()}
        for m in ("int8", "fp8"):
            q, s = quantize(w, m); ap[m] = q.float() * s
        ap["fp8plain"] = w.to(torch.float8_e4m3fn).float()
        kurt = float(((w - w.mean()) ** 4).mean() / w.var() ** 2)
        rows.append((k, tuple(w.shape), float(w.std()), float(w.abs().max()), kurt, *[snr(w, ap[m]) for m in tot]))
        for m in tot:
            tot[m][0] += float(w.pow(2).sum()); tot[m][1] += float((w - ap[m]).pow(2).sum())
        if len(rows) >= limit:
            break
print(f"{'tensor':58s} {'shape':>14s} {'std':>8s} {'max':>7s} {'kurt':>6s} {'bf16':>6s} {'int8':>6s} {'fp8':>6s} {'fp8pl':>6s}")
for r in rows:
    print(f"{r[0][-58:]:58s} {str(r[1]):>14s} {r[2]:8.4f} {r[3]:7.3f} {r[4]:6.1f} {r[5]:6.1f} {r[6]:6.1f} {r[7]:6.1f} {r[8]:6.1f}")
import math
print("overall SNR dB:", {m: round(10 * math.log10(v[0] / max(v[1], 1e-30)), 1) for m, v in tot.items()})

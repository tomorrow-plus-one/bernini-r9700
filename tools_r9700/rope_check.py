"""Correctness, speed and peak memory of r9700.fused.rope against the upstream fp64 expression.
Includes awkward sizes (odd token counts, 1 head, tiny inputs) and the real 1.3B / 14B shapes."""
import pathlib as _pl, sys as _sy
_REPO = _pl.Path(__file__).resolve().parents[1]; _sy.path.insert(0, str(_REPO))
from r9700.paths import HOME as _HOME
import sys, time, torch
sys.path.insert(0, str(_HOME))
from r9700 import fused

dev = "cuda"; torch.manual_seed(0)


def upstream(x, freqs):
    xr = torch.view_as_complex(x.to(torch.float64).unflatten(3, (-1, 2)))
    return torch.view_as_real(xr * freqs).flatten(3, 4).type_as(x)


def ulps(a, b):
    def key(t):
        i = t.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
        return torch.where(i >= 0x8000, 0x8000 - i, i)
    d = (key(a) - key(b)).abs()
    return int((d != 0).sum()), int(d.max())


def bench(fn, n=5):
    torch.cuda.synchronize(); fn(); torch.cuda.synchronize()
    m0 = torch.cuda.memory_allocated(); torch.cuda.reset_peak_memory_stats(); t = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / n * 1e3, (torch.cuda.max_memory_allocated() - m0) / 2**30


bad = 0
for (B, N, H, D, timed) in [(1, 1, 1, 2, 0), (1, 33, 1, 128, 0), (1, 47, 12, 128, 0), (2, 257, 3, 6, 0), (1, 1023, 40, 128, 0), (1, 4097, 5, 64, 0),
                            (1, 15900, 12, 128, 1), (1, 15900, 40, 128, 1), (1, 66780, 12, 128, 1), (1, 66780, 40, 128, 1)]:
    x = (torch.randn(B, N, H, D, device=dev) * 2).to(torch.bfloat16)
    ang = torch.rand(1, N, 1, D // 2, device=dev, dtype=torch.float64) * 6.283185307179586 * 40
    freqs = torch.polar(torch.ones_like(ang), ang)
    out = fused.rope(x, freqs)
    assert out is not None, "fast path refused"
    try:
        ref = upstream(x, freqs); diff, mx = ulps(out, ref); n = out.numel(); del ref
    except torch.OutOfMemoryError:
        diff, mx, n = -1, -1, out.numel()
    line = f"x={B}x{N}x{H}x{D}: {diff} of {n} bf16 values differ from upstream ({diff / n:.2e}), max {mx} step"
    bad += (mx > 1)
    if timed:
        tf, mf = bench(lambda: fused.rope(x, freqs))
        try:
            tu, mu = bench(lambda: upstream(x, freqs), 3)
            line += f" | upstream {tu:.1f} ms peak +{mu:.2f} GB, fused {tf:.2f} ms peak +{mf:.2f} GB ({tu / tf:.0f}x)"
        except torch.OutOfMemoryError:
            line += f" | upstream OOM, fused {tf:.2f} ms peak +{mf:.2f} GB"
        line += f" | fused traffic {x.numel() * 4 / tf / 1e6:.0f} GB/s"
    print(line, flush=True)
    del x, out, freqs, ang; torch.cuda.empty_cache()
print("RESULT:", "OK (no value off by more than one bf16 step)" if not bad else f"{bad} cases off by more than one step")

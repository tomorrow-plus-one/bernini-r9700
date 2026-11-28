"""Cost of expanding 8-bit weights at use (r9700.qlinear) vs a plain bf16 Linear, at 14B layer sizes."""
import pathlib as _pl, sys as _sy
_REPO = _pl.Path(__file__).resolve().parents[1]; _sy.path.insert(0, str(_REPO))
from r9700.paths import HOME as _HOME
import sys, time, torch, torch.nn as nn
sys.path.insert(0, str(_HOME))
from r9700.qlinear import QLinear

dev = "cuda"; torch.manual_seed(0)


def bench(fn, n=10):
    torch.cuda.synchronize(); fn(); torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize(); return (time.perf_counter() - t) / n * 1e3


for rows in (15900, 66780):
    for i, o in ((5120, 5120), (5120, 13824), (13824, 5120)):
        lin = nn.Linear(i, o).to(torch.bfloat16)
        x = torch.randn(1, rows, i, device=dev).to(torch.bfloat16)
        res = {}
        for mode in ("int8", "fp8"):
            q = QLinear(lin, mode).to(dev)
            res[mode] = bench(lambda: q(x))
            res[mode + "_expand_only"] = bench(lambda: q.q.to(torch.bfloat16) * q.s)
            if mode == "int8":
                ref = lin.to(dev)(x).float(); out = q(x).float()
                res["int8_out_snr_db"] = float(10 * torch.log10(ref.pow(2).sum() / (ref - out).pow(2).sum()))
            del q
        lin = lin.to(dev); res["bf16"] = bench(lambda: lin(x))
        print(f"rows={rows} {i}->{o}: " + "  ".join(f"{k}={v:.2f}" for k, v in res.items()), flush=True)
        del lin, x; torch.cuda.empty_cache()

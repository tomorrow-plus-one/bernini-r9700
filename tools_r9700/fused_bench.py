"""Speed of the fused kernels vs the upstream fp32 expressions and the plain-bf16 shortcut, at Wan 1.3B and 14B sizes."""
import pathlib as _pl, sys as _sy
_REPO = _pl.Path(__file__).resolve().parents[1]; _sy.path.insert(0, str(_REPO))
from r9700.paths import HOME as _HOME
import json, sys, time, torch, torch.nn.functional as F
sys.path.insert(0, str(_HOME))
from r9700 import fused

dev = "cuda"; R = []


def bench(fn, n=10):
    fn(); torch.cuda.synchronize(); ts = []
    for _ in range(n):
        t = time.perf_counter(); fn(); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
    return round(min(ts) * 1e3, 3)


for label, S, D in (("1.3B 17f [15900,1536]", 15900, 1536), ("1.3B 81f [66780,1536]", 66780, 1536), ("14B [32768,5120]", 32768, 5120)):
    x = torch.randn(1, S, D, device=dev).to(torch.bfloat16); a = torch.randn(1, S, D, device=dev).to(torch.bfloat16)
    for mode in ("broadcast", "per-token"):
        if mode == "broadcast":
            shift, scale, gate = (torch.randn(1, 6, D, device=dev)).chunk(6, dim=1)[:3]
        else:
            shift, scale, gate = torch.randn(1, S, 6, D, device=dev).unbind(dim=2)[:3]
        r = {"size": label, "params": mode,
             "norm_ms upstream": bench(lambda: (F.layer_norm(x.float(), (D,), None, None, 1e-6) * (1 + scale) + shift).type_as(x)),
             "norm_ms native_bf16": bench(lambda: torch.addcmul(shift.to(x.dtype), F.layer_norm(x, (D,), None, None, 1e-6), (1 + scale).to(x.dtype))),
             "norm_ms fused": bench(lambda: fused.ln_mod(x, None, None, 1e-6, scale, shift)),
             "res_ms upstream": bench(lambda: (x.float() + a * gate).type_as(x)),
             "res_ms native_bf16": bench(lambda: torch.addcmul(x, a, gate.to(x.dtype))),
             "res_ms fused": bench(lambda: fused.res_gate(x, a, gate))}
        gb = S * D * 2 / 1e9
        r["fused norm GB/s (read+write)"] = round(2 * gb / (r["norm_ms fused"] / 1e3), 0)
        r["fused res GB/s (2 reads+write)"] = round(3 * gb / (r["res_ms fused"] / 1e3), 0)
        R.append(r); print(r, flush=True)
        del shift, scale, gate; torch.cuda.empty_cache()
    del x, a; torch.cuda.empty_cache()
json.dump(R, open(str(_HOME / r"logs\fused_bench.json"), "w"), indent=1)

"""Fused kernels on awkward sizes: tiny, prime, not multiples of the block / unroll sizes. Residual must be bit-exact
with the upstream expression; layernorm may differ from upstream only in a tiny fraction of values (rounding ties)."""
import pathlib as _pl, sys as _sy
_REPO = _pl.Path(__file__).resolve().parents[1]; _sy.path.insert(0, str(_REPO))
from r9700.paths import HOME as _HOME
import json, sys, torch, torch.nn.functional as F
sys.path.insert(0, str(_HOME))
from r9700 import fused

dev = "cuda"; torch.manual_seed(1); R = []; bad = 0
for S, D in ((1, 1536), (2, 1536), (7, 1536), (15901, 1536), (333, 5120), (1001, 1300), (97, 100), (513, 257), (4099, 31), (3, 1), (65537, 64)):
    x = (torch.randn(1, S, D, device=dev) * 3 + 0.5).to(torch.bfloat16); a = torch.randn(1, S, D, device=dev).to(torch.bfloat16)
    for mode in ("broadcast", "per-token"):
        p = torch.randn(1, 6, D, device=dev).chunk(6, dim=1) if mode == "broadcast" else torch.randn(1, S, 6, D, device=dev).unbind(dim=2)
        shift, scale, gate = p[0], p[1], p[2]
        r = fused.res_gate(x, a, gate); up = (x.float() + a * gate).type_as(x)
        res_diff = int((r.view(torch.int16) != up.view(torch.int16)).sum())
        n = fused.ln_mod(x, None, None, 1e-6, scale, shift)
        upn = (F.layer_norm(x.float(), (D,), None, None, 1e-6) * (1 + scale) + shift).type_as(x)
        ln_diff = int((n.view(torch.int16) != upn.view(torch.int16)).sum())
        ln_rel = float((n.float() - upn.float()).norm() / upn.float().norm().clamp_min(1e-30))
        ok = res_diff == 0 and not torch.isnan(n).any() and ln_rel < 2e-3
        bad += not ok
        R.append({"S": S, "D": D, "params": mode, "res_diff": res_diff, "ln_diff": ln_diff, "ln_frac": round(ln_diff / (S * D), 6), "ln_rel_err": ln_rel, "ok": bool(ok)})
        print(R[-1], flush=True)
json.dump(R, open(str(_HOME / r"logs\fused_odd_sizes.json"), "w"), indent=1)
print("FAILED" if bad else "ALL OK", bad)

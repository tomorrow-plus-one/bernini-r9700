"""Correctness of r9700/fused.py against (a) the upstream fp32 expressions on the GPU and (b) an fp64 CPU reference.
Reports, per case, how many bf16 outputs differ and by how many bf16 steps (ulp) at most."""
import pathlib as _pl, sys as _sy
_REPO = _pl.Path(__file__).resolve().parents[1]; _sy.path.insert(0, str(_REPO))
from r9700.paths import HOME as _HOME
import json, sys, torch, torch.nn.functional as F
sys.path.insert(0, str(_HOME))
from r9700 import fused

dev = "cuda"; torch.manual_seed(0); S, D = 15900, 1536; R = []


def ulps(a, b):  # bf16 tensors -> (#different, max step distance); sign-magnitude bits -> ordered ints
    def key(t):
        i = t.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
        return torch.where(i >= 0x8000, 0x8000 - i, i)
    d = (key(a) - key(b)).abs()
    return int((d != 0).sum()), int(d.max())


def rep(name, fused_out, upstream, ref64=None, native=None):
    r = {"case": name, "n": fused_out.numel()}
    r["fused_vs_upstream(diff,max_ulp)"] = ulps(fused_out, upstream)
    if ref64 is not None:
        ref = ref64.to(torch.bfloat16)
        r["fused_vs_fp64"] = ulps(fused_out.cpu(), ref); r["upstream_vs_fp64"] = ulps(upstream.cpu(), ref)
        if native is not None:
            r["native_bf16_vs_fp64"] = ulps(native.cpu(), ref)
    R.append(r); print(r, flush=True)


x = (torch.randn(1, S, D, device=dev) * 3 + 0.7).to(torch.bfloat16)
a = (torch.randn(1, S, D, device=dev) * 2).to(torch.bfloat16)
table = torch.randn(1, 6, D, device=dev) * 0.5
temb_tok = torch.randn(1, S, 6, D, device=dev) * 0.5
for label, comb in (("broadcast", (table + torch.randn(1, 6, D, device=dev)).chunk(6, dim=1)), ("per-token", (table.unsqueeze(1) + temb_tok).unbind(dim=2))):
    shift, scale, gate = comb[0], comb[1], comb[2]
    # residual: bit-exact expected
    rep(f"res_gate {label}", fused.res_gate(x, a, gate), (x.float() + a * gate).type_as(x))
    # norm + modulate
    up = (F.layer_norm(x.float(), (D,), None, None, 1e-6) * (1 + scale) + shift).type_as(x)
    nat = torch.addcmul(shift.to(x.dtype), F.layer_norm(x, (D,), None, None, 1e-6), (1 + scale).to(x.dtype))
    x64 = x.double().cpu()
    ref = F.layer_norm(x64, (D,), None, None, 1e-6) * (1 + scale.double().cpu()) + shift.double().cpu()
    rep(f"ln_mod {label}", fused.ln_mod(x, None, None, 1e-6, scale, shift), up, ref, nat)
# affine, no modulate (norm2)
w = torch.randn(D, device=dev) * 0.2 + 1; b = torch.randn(D, device=dev) * 0.1
up = F.layer_norm(x.float(), (D,), w, b, 1e-6).type_as(x)
ref = F.layer_norm(x.double().cpu(), (D,), w.double().cpu(), b.double().cpu(), 1e-6)
rep("ln affine", fused.ln_mod(x, w, b, 1e-6), up, ref, F.layer_norm(x, (D,), w.to(x.dtype), b.to(x.dtype), 1e-6))
print("compile log:", repr(fused._state["log"][:300]))
json.dump(R, open(str(_HOME / r"logs\fused_check.json"), "w"), indent=1)

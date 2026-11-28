"""Run infer_single_gpu.py with synchronized timers around the main op classes, to see where a Bernini run spends
GPU time on the R9700. usage: profile_run.py TAG <infer_single_gpu args...>   -> logs/profile_<TAG>.json
Timers force a sync before and after each op, so absolute times are inflated; use the shares.
"__dit_forward_total__" minus the listed DiT ops = everything untimed (casts, fp32 norm math, residuals, rope, reshapes)."""
import pathlib as _pl, sys as _sy
_REPO = _pl.Path(__file__).resolve().parents[1]; _sy.path.insert(0, str(_REPO))
from r9700.paths import HOME as _HOME
import collections, json, os, runpy, sys, time
import torch, torch.nn as nn, torch.nn.functional as F

tag = sys.argv[1]; sys.argv = ["infer_single_gpu.py"] + sys.argv[2:]
T = collections.defaultdict(lambda: [0.0, 0]); depth = [0]
MEMTRACE = os.environ.get("BERNINI_MEMTRACE") == "1"   # per-op VRAM: (highest peak reached inside the op, allocated just before it)
M = collections.defaultdict(lambda: (0, 0))


def timed(key_fn, fn):
    def w(*a, **k):
        if depth[0] or not torch.cuda.is_initialized():
            return fn(*a, **k)
        depth[0] += 1
        try:
            if MEMTRACE:
                m0 = torch.cuda.memory_allocated(); torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize(); t = time.perf_counter(); out = fn(*a, **k); torch.cuda.synchronize()
            kk = key_fn(*a, **k)
            e = T[kk]; e[0] += time.perf_counter() - t; e[1] += 1
            if MEMTRACE:
                pk = torch.cuda.max_memory_allocated()
                if pk > M[kk][0]:
                    M[kk] = (pk, m0)
            return out
        finally:
            depth[0] -= 1
    return w


def shp(x):
    return "x".join(map(str, x.shape))


def dt(x):
    return str(x.dtype)[6:]


nn.Linear.forward = timed(lambda s, x: f"linear {s.in_features}->{s.out_features} {dt(x)} rows={x.numel() // x.shape[-1]}", nn.Linear.forward)
nn.LayerNorm.forward = timed(lambda s, x: f"layernorm {dt(x)} {shp(x)}", nn.LayerNorm.forward)
nn.Conv3d.forward = timed(lambda s, x: f"conv3d {dt(x)}", nn.Conv3d.forward)
nn.Conv2d.forward = timed(lambda s, x: f"conv2d {dt(x)}", nn.Conv2d.forward)
F.scaled_dot_product_attention = timed(lambda q, k, v, **kw: f"sdpa {dt(q)} q={shp(q)} k={shp(k)}", F.scaled_dot_product_attention)
F.gelu = timed(lambda x, **kw: f"gelu {dt(x)}", F.gelu)
nn.GELU.forward = timed(lambda s, x: f"gelu {dt(x)}", nn.GELU.forward)

REPO = str(_REPO)
sys.path.insert(0, REPO)
import bernini.models.transformer_wan as tw
from r9700 import qlinear as _ql, fused as _fz
_ql.QLinear.forward = timed(lambda s, x: f"qlinear({s.mode}) {s.in_features}->{s.out_features} {dt(x)} rows={x.numel() // x.shape[-1]}", _ql.QLinear.forward)
_fz.ln_mod = timed(lambda x, *a, **k: f"fused ln_mod {shp(x)}", _fz.ln_mod)
_fz.res_gate = timed(lambda h, *a, **k: f"fused res_gate {shp(h)}", _fz.res_gate)
_fz.rope = timed(lambda x, *a, **k: f"fused rope {shp(x)}", _fz.rope)
_orig_model = tw.WanTransformer3DModel.forward


def model_fwd(self, *a, **k):  # does not touch `depth`, so the inner timers still run
    _m0 = torch.cuda.memory_allocated(); torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize(); t = time.perf_counter(); out = _orig_model(self, *a, **k); torch.cuda.synchronize()
    e = T["__dit_forward_total__"]; e[0] += time.perf_counter() - t; e[1] += 1
    if e[1] in (1, 2) or e[1] % 20 == 0:   # VRAM seen by PyTorch: before this forward / peak during it / held by the allocator
        print(f"[mem] dit forward #{e[1]}: {time.perf_counter() - t:.1f}s before={_m0 / 2**30:.2f}GB peak={torch.cuda.max_memory_allocated() / 2**30:.2f}GB "
              f"reserved={torch.cuda.memory_reserved() / 2**30:.2f}GB", flush=True)
    return out


tw.WanTransformer3DModel.forward = model_fwd
t0 = time.perf_counter()
try:
    runpy.run_path(os.path.join(REPO, "infer_single_gpu.py"), run_name="__main__")
finally:
    wall = time.perf_counter() - t0
    rows = sorted(((k, round(v[0], 2), v[1]) for k, v in T.items()), key=lambda r: -r[1])
    json.dump({"wall_sec": round(wall, 1), "ops": rows}, open(str(_HOME / rf"logs\profile_{tag}.json"), "w"), indent=1)
    print("WALL", round(wall, 1))
    for kk, (pk, m0) in sorted(M.items(), key=lambda r: -r[1][0])[:14]:
        print(f"[memtrace] peak {pk / 2**30:6.2f} GB (before {m0 / 2**30:6.2f}, +{(pk - m0) / 2**30:5.2f})  {kk}")
    for r in rows[:30]:
        print(f"{r[1]:9.2f}s  n={r[2]:6d}  {r[0]}")

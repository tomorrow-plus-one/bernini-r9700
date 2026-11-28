"""SDPA backend check on R9700 (gfx1201). usage: attn_check.py BACKEND  (math|flash|efficient|default)
Compares each backend with a CPU float32 reference on a subset of query rows. Appends JSON lines to logs/attn_check.jsonl."""
import pathlib as _pl, sys as _sy
_REPO = _pl.Path(__file__).resolve().parents[1]; _sy.path.insert(0, str(_REPO))
from r9700.paths import HOME as _HOME
import json, os, sys, time, torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

backend = sys.argv[1]
BK = {"math": SDPBackend.MATH, "flash": SDPBackend.FLASH_ATTENTION, "efficient": SDPBackend.EFFICIENT_ATTENTION}
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs", "attn_check.jsonl")
dev = "cuda"
NQ = 256  # query rows checked against the CPU reference


def ref_rows(q, k, v):
    q, k, v = q[:, :, :NQ].float().cpu(), k.float().cpu(), v.float().cpu()
    w = torch.softmax(q @ k.transpose(-1, -2) / (q.shape[-1] ** 0.5), dim=-1)
    return w @ v


def run(q, k, v):
    if backend == "default":
        return F.scaled_dot_product_attention(q, k, v)
    with sdpa_kernel(BK[backend]):
        return F.scaled_dot_product_attention(q, k, v)


for heads in (12, 40):
    for seq in (1024, 4096, 16384, 32768):
        rec = {"backend": backend, "heads": heads, "seq": seq, "head_dim": 128, "dtype": "bf16",
               "env_exp": os.environ.get("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "")}
        if backend == "math" and heads * seq * seq * 2 > 20 * 2**30:
            rec["status"] = "skipped (attention matrix would not fit)"
            open(OUT, "a").write(json.dumps(rec) + "\n"); print(rec, flush=True); continue
        try:
            g = torch.Generator().manual_seed(heads * 100000 + seq)
            q, k, v = (torch.randn(1, heads, seq, 128, generator=g).to(dev, torch.bfloat16) for _ in range(3))
            torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
            out = run(q, k, v); torch.cuda.synchronize()  # warm-up, also surfaces launch errors
            ts = []
            for _ in range(3):
                t = time.perf_counter(); out = run(q, k, v); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
            ref = ref_rows(q, k, v)
            got = out[:, :, :NQ].float().cpu()
            rec.update(status="ok", ms=round(min(ts) * 1000, 2), peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2),
                       max_abs_err=float((got - ref).abs().max()), rel_err=float((got - ref).norm() / ref.norm()),
                       nan=bool(torch.isnan(out).any()))
        except Exception as e:
            rec.update(status="error", error=f"{type(e).__name__}: {str(e)[:300]}")
        # does an error stick to later launches?
        try:
            x = torch.ones(4, device=dev) * 2; torch.cuda.synchronize(); rec["after_ok"] = bool((x == 2).all())
        except Exception as e:
            rec["after_ok"] = False; rec["after_error"] = str(e)[:200]
        open(OUT, "a").write(json.dumps(rec) + "\n"); print(rec, flush=True)
        del q, k, v
        try:
            del out
        except NameError:
            pass
        torch.cuda.empty_cache()
        if rec.get("after_ok") is False:
            sys.exit(3)

"""Peak VRAM (PyTorch allocator) of single DiT ops at 14B sizes. usage: mem_probe.py [tokens=15900]"""
import pathlib as _pl, sys as _sy
_REPO = _pl.Path(__file__).resolve().parents[1]; _sy.path.insert(0, str(_REPO))
from r9700.paths import HOME as _HOME
import sys, time, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, str(_HOME))
N = int(sys.argv[1]) if len(sys.argv) > 1 else 15900
dev = "cuda"; H, D, C, FF = 40, 128, 5120, 13824


def probe(name, fn):
    torch.cuda.synchronize(); torch.cuda.empty_cache()
    m0 = torch.cuda.memory_allocated(); torch.cuda.reset_peak_memory_stats(); t = time.perf_counter()
    out = fn(); torch.cuda.synchronize(); dt = time.perf_counter() - t
    pk = torch.cuda.max_memory_allocated() - m0
    osz = out.numel() * out.element_size() if torch.is_tensor(out) else 0
    print(f"{name:42s} peak +{pk / 2**30:5.2f} GB (output {osz / 2**30:4.2f} GB)  {dt * 1e3:8.1f} ms", flush=True)
    del out


q = torch.randn(1, H, N, D, device=dev).to(torch.bfloat16); k = torch.randn_like(q); v = torch.randn_like(q)
probe("sdpa self-attn (default backend)", lambda: F.scaled_dot_product_attention(q, k, v))
probe("sdpa self-attn again", lambda: F.scaled_dot_product_attention(q, k, v))
kt = torch.randn(1, H, 512, D, device=dev).to(torch.bfloat16)
probe("sdpa cross-attn (512 text tokens)", lambda: F.scaled_dot_product_attention(q, kt, kt))
del q, k, v, kt
x = torch.randn(1, N, C, device=dev).to(torch.bfloat16)
ffn = nn.Sequential(nn.Linear(C, FF), nn.GELU(approximate="tanh"), nn.Linear(FF, C)).to(dev).to(torch.bfloat16)
probe("ffn Linear->GELU(tanh)->Linear", lambda: ffn(x))
h = torch.randn(1, N, FF, device=dev).to(torch.bfloat16)
probe("gelu tanh alone on [N, 13824]", lambda: F.gelu(h, approximate="tanh"))
del h
rms = nn.RMSNorm(C, eps=1e-6).to(dev).to(torch.bfloat16)
probe("rms_norm across heads (qk norm)", lambda: rms(x))
probe("upstream out-norm math (fp32 round trip)", lambda: (F.layer_norm(x.float(), (C,)) * (1 + torch.zeros(1, N, C, device=dev)) + torch.zeros(1, N, C, device=dev)).type_as(x))
probe("x.transpose(1,2) style unflatten/contiguous", lambda: x.unflatten(2, (H, D)).transpose(1, 2).contiguous())

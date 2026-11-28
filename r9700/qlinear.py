"""8-bit weight storage for the big Linear layers of the 14B DiT (one expert is 26 GB in bf16; the R9700 has ~22-26 GB free).
The weight lives in VRAM as 8 bits per element plus one scale per output row and is expanded to the activation
dtype right before the matmul, so the matmul itself still runs on the bf16 matrix path.

BERNINI_QWEIGHT=int8  round(w / s) with s = rowmax / 127 (s is chosen bf16-representable, so no extra gain error)
BERNINI_QWEIGHT=fp8   float8_e4m3fn with a power-of-two row scale (keeps small weights out of the subnormal range)
unset                 nothing changes
BERNINI_QCACHE=<dir>  keep the converted expert on disk (13.6 GB each) and load that next time instead of the
                      52 GB fp32 checkpoint (start-up minutes -> seconds, RAM commit ~180 GB -> ~30 GB)
BERNINI_QTAG=<name>   extra cache key, for weights that were modified before conversion (e.g. a merged LoRA)
Only Linear layers under `blocks.` with >= 2^20 weights are converted; everything else stays bf16."""
import os, time, torch, torch.nn as nn, torch.nn.functional as F


def quantize(w, mode):
    """w: float32 [out, in] -> (q, s) with w ~= q * s, s float32 [out, 1]"""
    amax = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-20)
    if mode == "int8":
        s = (amax / 127.0).to(torch.bfloat16).float()
        q = torch.round(w / s).clamp_(-127, 127).to(torch.int8)
    elif mode == "fp8":
        s = torch.pow(2.0, torch.ceil(torch.log2(amax / 448.0)))
        q = (w / s).to(torch.float8_e4m3fn)
    else:
        raise ValueError(mode)
    return q, s


class QLinear(nn.Module):
    def __init__(self, lin=None, mode="int8", *, q=None, s=None, bias=None):
        super().__init__()
        self.mode = mode
        if lin is not None:
            q, s = quantize(lin.weight.data.float(), mode)
            s = s.to(lin.weight.dtype); bias = lin.bias
        self.out_features, self.in_features = q.shape
        self.register_buffer("q", q, persistent=False)
        self.register_buffer("s", s, persistent=False)
        self.bias = bias

    def _apply(self, fn, recurse=True):
        qd = self.q.dtype
        super()._apply(fn, recurse)
        if self.q.dtype != qd:          # .to(dtype) / .float() must not expand the stored weight (fp8 -> wider -> fp8 is exact)
            self.q = self.q.to(qd)
        return self

    def forward(self, x):
        w = self.q.to(x.dtype) * self.s.to(x.dtype)
        b = self.bias
        return F.linear(x, w, None if b is None else b.to(x.dtype))

    def extra_repr(self):
        return f"in_features={self.in_features}, out_features={self.out_features}, mode={self.mode}"


def quantize_blocks(model, mode=None, prefix="blocks.", min_numel=1 << 20):
    mode = mode or os.environ.get("BERNINI_QWEIGHT")
    if not mode or getattr(model, "_r9700_quantized", False):
        return model
    t0 = time.time(); n = 0; before = after = 0
    for name, mod in list(model.named_modules()):
        for cname, child in list(mod.named_children()):
            full = f"{name}.{cname}" if name else cname
            if isinstance(child, nn.Linear) and full.startswith(prefix) and child.weight.numel() >= min_numel:
                before += child.weight.numel() * child.weight.element_size()
                ql = QLinear(child, mode); setattr(mod, cname, ql); n += 1
                after += ql.q.numel() + ql.s.numel() * ql.s.element_size()
    rest = sum(p.numel() * p.element_size() for p in model.parameters())
    model._r9700_quantized = True
    print(f"[r9700.qlinear] {mode}: {n} Linear layers {before / 2**30:.1f} GB -> {after / 2**30:.1f} GB, "
          f"other parameters {rest / 2**30:.2f} GB, {time.time() - t0:.0f} s", flush=True)
    return model


def cache_file(base, subfolder, mode=None):
    d = os.environ.get("BERNINI_QCACHE"); mode = mode or os.environ.get("BERNINI_QWEIGHT")
    if not d or not mode:
        return None
    tag = os.environ.get("BERNINI_QTAG", "")
    name = os.path.basename(os.path.normpath(str(base)))
    return os.path.join(d, f"{name}__{subfolder}__{mode}{('__' + tag) if tag else ''}.pt")


def save_cache(model, path):
    t0 = time.time(); os.makedirs(os.path.dirname(path), exist_ok=True)
    qs = {n: m for n, m in model.named_modules() if isinstance(m, QLinear)}
    d = {"mode": next(iter(qs.values())).mode, "q": {n: m.q.cpu() for n, m in qs.items()}, "s": {n: m.s.cpu() for n, m in qs.items()},
         "state": {k: v.cpu() for k, v in model.state_dict().items()}}
    torch.save(d, path + ".tmp"); os.replace(path + ".tmp", path)
    print(f"[r9700.qlinear] cache written: {path} ({os.path.getsize(path) / 2**30:.1f} GB, {time.time() - t0:.0f} s)", flush=True)


def load_cached(cls, base, subfolder, **init_kwargs):
    """Build the model from its config without allocating the fp32/bf16 weights, then attach the cached 8-bit weights.
    Returns None when there is no cache for this (model, subfolder, mode, tag)."""
    path = cache_file(base, subfolder)
    if not path or not os.path.exists(path):
        return None
    from accelerate import init_empty_weights
    t0 = time.time()
    d = torch.load(path, map_location="cpu", weights_only=False)
    cfg = cls.load_config(base, subfolder=subfolder)
    with init_empty_weights():
        model = cls.from_config(cfg, **init_kwargs)
    for name, q in d["q"].items():
        parent, _, child = name.rpartition(".")
        mod = model.get_submodule(parent); lin = getattr(mod, child)
        assert tuple(q.shape) == (lin.out_features, lin.in_features), name
        bias = None if lin.bias is None else nn.Parameter(torch.empty(lin.out_features, dtype=torch.bfloat16), requires_grad=False)
        setattr(mod, child, QLinear(mode=d["mode"], q=q, s=d["s"][name], bias=bias))
    missing, unexpected = model.load_state_dict(d["state"], strict=False, assign=True)
    assert not missing and not unexpected, (missing[:5], unexpected[:5])
    assert not any(p.is_meta for p in model.parameters()), "a parameter was left without weights"
    model.requires_grad_(False); model.eval(); model._r9700_quantized = True
    print(f"[r9700.qlinear] loaded cache {os.path.basename(path)} in {time.time() - t0:.0f} s", flush=True)
    return model

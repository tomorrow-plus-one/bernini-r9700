"""Fused HIP kernels for the R9700 (gfx1201): bf16 in memory, fp32 math in registers, bf16 out.

Upstream Bernini/Wan does every norm and residual as  bf16 -> fp32 tensor -> math -> fp32 tensor -> bf16.
That keeps fp32 accuracy but moves 2-3x the bytes through a 640 GB/s memory bus. These kernels do the same
fp32 math per element without ever storing an fp32 activation tensor.

  ln_mod(x, weight, bias, eps, scale, shift)  ==  (layer_norm(x.float()) [*w+b] [*(1+scale)+shift]).to(bf16)
  res_gate(h, a, gate)                        ==  (h.float() + a.float() * gate).to(bf16)
  rope(x, freqs)                              ==  view_as_real(view_as_complex(x.double()) * freqs).to(bf16)

Kernels are compiled at first use with hiprtc and launched on the default stream (the one PyTorch uses), so
ordering with surrounding torch ops is preserved. Inputs that do not fit the fast path return None and the
caller falls back to the upstream expression."""
import ctypes, os, torch

SRC = r'''
__device__ static inline float bf2f(unsigned short h) { unsigned int u = ((unsigned int)h) << 16; float f; __builtin_memcpy(&f, &u, 4); return f; }
// same rounding as c10::BFloat16 (round to nearest even; NaN -> 0x7FC0)
__device__ static inline unsigned short f2bf(float f) {
  unsigned int u; __builtin_memcpy(&u, &f, 4);
  if ((u & 0x7fffffffu) > 0x7f800000u) return (unsigned short)0x7FC0;
  u += 0x7fffu + ((u >> 16) & 1u);
  return (unsigned short)(u >> 16);
}

// One block per row (token). Two-pass mean / variance in fp32 with a tree reduction, then normalize (+affine, +modulate).
extern "C" __global__ void ln_mod(const unsigned short* x, unsigned short* out, const float* w, const float* b,
                                  const float* scale, const float* shift, int dim, long long sstride, long long hstride, float eps) {
  __shared__ float red[256];
  const int t = threadIdx.x, T = blockDim.x;
  const long long row = blockIdx.x;
  const unsigned short* xr = x + row * dim;
  float s = 0.f;
  for (int i = t; i < dim; i += T) s += bf2f(xr[i]);
  red[t] = s; __syncthreads();
  for (int o = T >> 1; o > 0; o >>= 1) { if (t < o) red[t] += red[t + o]; __syncthreads(); }
  const float mean = red[0] / (float)dim; __syncthreads();
  float v = 0.f;
  for (int i = t; i < dim; i += T) { const float d = bf2f(xr[i]) - mean; v += d * d; }
  red[t] = v; __syncthreads();
  for (int o = T >> 1; o > 0; o >>= 1) { if (t < o) red[t] += red[t + o]; __syncthreads(); }
  const float rstd = 1.0f / sqrtf(red[0] / (float)dim + eps);
  const float* sc = scale ? scale + row * sstride : (const float*)0;
  const float* sh = shift ? shift + row * hstride : (const float*)0;
  unsigned short* o_ = out + row * dim;
  for (int i = t; i < dim; i += T) {
    float y = (bf2f(xr[i]) - mean) * rstd;
    if (w) y = y * w[i] + b[i];
    if (sc) y = y * (1.0f + sc[i]) + sh[i];
    o_[i] = f2bf(y);
  }
}

// Elementwise gated residual. One thread per 4 elements.
extern "C" __global__ void res_gate(const unsigned short* h, const unsigned short* a, unsigned short* out,
                                    const float* gate, int dim, long long gstride, long long n) {
  const long long base = ((long long)blockIdx.x * blockDim.x + threadIdx.x) * 4;
  for (int k = 0; k < 4; ++k) {
    const long long i = base + k;
    if (i >= n) return;
    const long long row = i / dim; const int col = (int)(i - row * dim);
    out[i] = f2bf(bf2f(h[i]) + bf2f(a[i]) * gate[row * gstride + col]);
  }
}
// RoPE: rotate the pair (x[2j], x[2j+1]) of token n by angle (n, j). cs = [ntok, pairs, 2] = (cos, sin) in fp64.
// The two multiplies and the subtract/add run in fp64 like upstream (near-cancelling pairs need it); nothing wider than bf16 is stored.
// x is [batch, ntok, heads, 2*pairs]. One thread per 4 pairs.
extern "C" __global__ void rope(const unsigned short* x, unsigned short* out, const double* cs,
                                int pairs, int heads, long long ntok, long long npairs, int heads_first) {
  const long long base = ((long long)blockIdx.x * blockDim.x + threadIdx.x) * 4;
  const long long per_tok = (long long)pairs * heads;
  for (int k = 0; k < 4; ++k) {
    const long long p = base + k;
    if (p >= npairs) return;
    const long long tok = (p / per_tok) % ntok; const int j = (int)(p % pairs);
    const double c = cs[(tok * pairs + j) * 2], s = cs[(tok * pairs + j) * 2 + 1];
    const double re = (double)bf2f(x[2 * p]), im = (double)bf2f(x[2 * p + 1]);
    long long o = 2 * p;
    if (heads_first) {   // input [batch, tok, head, pair] -> output [batch, head, tok, pair]
      const long long b = (p / per_tok) / ntok; const long long h = (p / pairs) % heads;
      o = (((b * heads + h) * ntok + tok) * pairs + j) * 2;
    }
    out[o] = f2bf((float)(re * c - im * s));
    out[o + 1] = f2bf((float)(re * s + im * c));
  }
}
'''

_state = {}
_avail = {}


def _libs():
    """Load the HIP runtime and its runtime compiler (shipped with ROCm builds of PyTorch)."""
    import sys
    env = os.environ.get("BERNINI_HIP_LIBS")
    if env:
        cands = [tuple(env.split(";"))]
    elif sys.platform == "win32":
        cands = [("amdhip64_7.dll", "hiprtc0716.dll"), ("amdhip64_6.dll", "hiprtc0607.dll")]
    else:
        cands = [("libamdhip64.so", "libhiprtc.so"), ("libamdhip64.so.7", "libhiprtc.so.7"), ("libamdhip64.so.6", "libhiprtc.so.6")]
    load = ctypes.WinDLL if sys.platform == "win32" else ctypes.CDLL
    err = None
    for a, b in cands:
        try:
            return load(a), load(b)
        except OSError as e:
            err = e
    raise OSError(f"HIP libraries not found ({err}); set BERNINI_HIP_LIBS=<hip library>;<hiprtc library>")


def available():
    """True when the kernels can be compiled: AMD GPU, ROCm build of PyTorch, HIP runtime compiler loadable.
    Otherwise every wrapper below returns None and the callers use the upstream expressions (same math, more memory).
    BERNINI_FUSED_DISABLE=1 forces that fallback."""
    if "ok" not in _avail:
        ok = (os.environ.get("BERNINI_FUSED_DISABLE") != "1" and torch.cuda.is_available()
              and getattr(torch.version, "hip", None) is not None)
        if ok:
            try:
                _load()
            except Exception as e:
                print(f"[r9700.fused] kernels unavailable, using the upstream math instead: {e}", flush=True); ok = False
        _avail["ok"] = ok
    return _avail["ok"]


def _load():
    if _state:
        return _state
    torch.cuda.init()
    hip, rtc = _libs()
    prog = ctypes.c_void_p()
    assert rtc.hiprtcCreateProgram(ctypes.byref(prog), SRC.encode(), b"r9700_fused.hip", 0, None, None) == 0
    opts = (ctypes.c_char_p * 2)(b"-O3", b"-ffp-contract=off")
    rc = rtc.hiprtcCompileProgram(prog, 2, opts)
    n = ctypes.c_size_t(); rtc.hiprtcGetProgramLogSize(prog, ctypes.byref(n))
    log = ctypes.create_string_buffer(max(n.value, 1)); rtc.hiprtcGetProgramLog(prog, log)
    if rc != 0:
        raise RuntimeError("hiprtc compile failed:\n" + log.value.decode(errors="replace"))
    rtc.hiprtcGetCodeSize(prog, ctypes.byref(n)); code = ctypes.create_string_buffer(n.value); rtc.hiprtcGetCode(prog, code)
    mod = ctypes.c_void_p(); assert hip.hipModuleLoadData(ctypes.byref(mod), code) == 0
    fns = {}
    for name in (b"ln_mod", b"res_gate", b"rope"):
        f = ctypes.c_void_p(); assert hip.hipModuleGetFunction(ctypes.byref(f), mod, name) == 0; fns[name.decode()] = f
    hip.hipModuleLaunchKernel.argtypes = [ctypes.c_void_p] + [ctypes.c_uint] * 7 + [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
    _state.update(hip=hip, fns=fns, code=code, log=log.value.decode(errors="replace"))
    return _state


def _launch(name, grid, block, args):
    st = _load()
    arr = (ctypes.c_void_p * len(args))(*[ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in args])
    rc = st["hip"].hipModuleLaunchKernel(st["fns"][name], grid, 1, 1, block, 1, 1, 0, None, arr, None)
    if rc != 0:
        raise RuntimeError(f"hipModuleLaunchKernel({name}) failed: {rc}")


def _ptr(t):
    return ctypes.c_void_p(t.data_ptr() if t is not None else 0)


def _rowwise(p, rows, dim):
    """fp32 per-channel parameter, shape [..., 1 or rows, dim] -> (tensor, row stride in elements) or None."""
    if p.dtype != torch.float32 or p.shape[-1] != dim or p.stride(-1) != 1:
        return None
    lead = p.numel() // dim
    if lead == 1:
        return p, 0
    if lead != rows or p.dim() < 2 or p.shape[-2] != rows:
        return None
    return p, p.stride(-2)


def ln_mod(x, weight=None, bias=None, eps=1e-6, scale=None, shift=None):
    if not available():
        return None
    if x.dtype != torch.bfloat16 or not x.is_contiguous() or not x.is_cuda:
        return None
    dim = x.shape[-1]; rows = x.numel() // dim
    ss = hs = 0
    if scale is not None:
        a, b = _rowwise(scale, rows, dim), _rowwise(shift, rows, dim)
        if a is None or b is None:
            return None
        (scale, ss), (shift, hs) = a, b
    if weight is not None:
        weight = weight.float().contiguous(); bias = bias.float().contiguous()
    out = torch.empty_like(x)
    _launch("ln_mod", rows, 256, [_ptr(x), _ptr(out), _ptr(weight), _ptr(bias), _ptr(scale), _ptr(shift),
                                  ctypes.c_int(dim), ctypes.c_longlong(ss), ctypes.c_longlong(hs), ctypes.c_float(eps)])
    return out


def res_gate(h, a, gate):
    if not available():
        return None
    if h.dtype != torch.bfloat16 or a.dtype != torch.bfloat16 or h.shape != a.shape or not (h.is_contiguous() and a.is_contiguous()):
        return None
    dim = h.shape[-1]; rows = h.numel() // dim
    g = _rowwise(gate, rows, dim)
    if g is None:
        return None
    gate, gs = g
    out = torch.empty_like(h); n = h.numel()
    _launch("res_gate", (n + 1023) // 1024, 256, [_ptr(h), _ptr(a), _ptr(out), _ptr(gate), ctypes.c_int(dim), ctypes.c_longlong(gs), ctypes.c_longlong(n)])
    return out


_rope_table = {}


def rope(x, freqs, heads_first=False):
    """x: bf16 [batch, tokens, heads, head_dim]; freqs: complex [1, tokens, 1, head_dim/2]."""
    if not available():
        return None
    if x.dtype != torch.bfloat16 or x.dim() != 4 or not x.is_contiguous() or not x.is_cuda or not freqs.is_complex():
        return None
    B, N, H, D = x.shape
    if D % 2 or freqs.dim() != 4 or tuple(freqs.shape) != (1, N, 1, D // 2):
        return None
    hit = _rope_table.get("last")
    if hit is None or hit[0] is not freqs:      # the same rotary tensor is reused by every block of one forward
        cs = torch.view_as_real(freqs.reshape(N, D // 2)).to(torch.float64).contiguous()
        _rope_table["last"] = hit = (freqs, cs)
    out = torch.empty((B, H, N, D), dtype=x.dtype, device=x.device) if heads_first else torch.empty_like(x)
    npairs = x.numel() // 2
    _launch("rope", (npairs + 1023) // 1024, 256, [_ptr(x), _ptr(out), _ptr(hit[1]), ctypes.c_int(D // 2), ctypes.c_int(H),
                                                    ctypes.c_longlong(N), ctypes.c_longlong(npairs), ctypes.c_int(int(heads_first))])
    return out

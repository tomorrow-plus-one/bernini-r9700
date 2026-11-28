"""One-off: convert one 14B expert to 8-bit storage and write the cache (run once per expert, in its own process,
because loading the 52 GB fp32 checkpoint commits a lot of RAM).
usage: build_qcache.py MODEL_DIR SUBFOLDER [LORA.safetensors [strength=1.0]]   with BERNINI_QWEIGHT and BERNINI_QCACHE set
A LoRA is merged into the bf16 weights first; BERNINI_QTAG must then name the variant (it becomes part of the cache file name)."""
import pathlib as _pl, sys as _sy
_REPO = _pl.Path(__file__).resolve().parents[1]; _sy.path.insert(0, str(_REPO))
from r9700.paths import HOME as _HOME
import os, sys, time, torch
ROOT = str(_HOME); sys.path.insert(0, ROOT); sys.path.insert(0, str(_REPO))
from r9700 import qlinear
from bernini.models.transformer_wan import WanTransformer3DModel

base, sub = sys.argv[1], sys.argv[2]
lora = sys.argv[3] if len(sys.argv) > 3 else None; strength = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
assert not lora or os.environ.get("BERNINI_QTAG"), "set BERNINI_QTAG when merging a LoRA"
path = qlinear.cache_file(base, sub); assert path, "set BERNINI_QWEIGHT and BERNINI_QCACHE"
t0 = time.time()
m = WanTransformer3DModel.from_pretrained(base, subfolder=sub, use_src_id_rotary_emb=True, torch_dtype=torch.bfloat16)
print(f"loaded in {time.time() - t0:.0f} s", flush=True)
if lora:
    from r9700.lora import merge_lora
    merge_lora(m, lora, strength)
qlinear.quantize_blocks(m); qlinear.save_cache(m, path)
# round trip: the cached model must hold exactly the same tensors
m2 = qlinear.load_cached(WanTransformer3DModel, base, sub, use_src_id_rotary_emb=True)
a, b = m.state_dict(), m2.state_dict()
assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) and a[k].dtype == b[k].dtype for k in a)
qa = {n: x for n, x in m.named_modules() if isinstance(x, qlinear.QLinear)}; qb = {n: x for n, x in m2.named_modules() if isinstance(x, qlinear.QLinear)}
assert qa.keys() == qb.keys() and all(torch.equal(qa[n].q, qb[n].q) and torch.equal(qa[n].s.float(), qb[n].s.float()) for n in qa)
print(f"round trip OK: {len(a)} state tensors, {len(qa)} quantized layers, dtype {m2.dtype}, eval={not m2.training}", flush=True)

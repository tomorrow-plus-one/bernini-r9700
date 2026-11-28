"""Look at a LoRA file and at the ComfyUI workflow that came with it (keys, ranks, sampler settings). CPU only."""
import pathlib as _pl, sys as _sy
_REPO = _pl.Path(__file__).resolve().parents[1]; _sy.path.insert(0, str(_REPO))
from r9700.paths import HOME as _HOME
import sys, json, collections, re
from safetensors import safe_open
for path in sys.argv[1:]:
    if path.endswith(".json"):
        wf = json.load(open(path, encoding="utf-8"))
        for n in wf.get("nodes", []):
            t = n.get("type", "")
            if any(k in t for k in ("Sampler", "ModelSampling", "Lora", "CFG", "Bernini", "Scheduler", "Wan")):
                print(f"  node {t}: widgets={n.get('widgets_values')}")
        continue
    with safe_open(path, "pt") as f:
        keys = list(f.keys()); meta = f.metadata()
        print(path, "tensors:", len(keys), "metadata:", {k: (v[:80] if isinstance(v, str) else v) for k, v in (meta or {}).items()})
        suff = collections.Counter(re.sub(r"^.*?(\.lora[._][A-Za-z_]+(\.weight)?|\.alpha|\.diff(_b)?|\.[a-z_]+)$", r"\1", k) for k in keys)
        print("  suffixes:", dict(suff))
        pref = collections.Counter(re.sub(r"\d+", "N", k.rsplit(".lora", 1)[0].rsplit(".alpha", 1)[0].rsplit(".diff", 1)[0]) for k in keys)
        for k, v in list(pref.items())[:40]:
            print(f"  {v:4d} x {k}")
        for k in keys[:6] + keys[-4:]:
            t = f.get_tensor(k); print("  ", k, tuple(t.shape), t.dtype, (float(t) if t.numel() == 1 else ""))

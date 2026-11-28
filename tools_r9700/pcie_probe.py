"""RAM -> VRAM copy speed into an existing VRAM tensor (what block streaming would do). int8, sizes like one DiT block."""
import pathlib as _pl, sys as _sy
_REPO = _pl.Path(__file__).resolve().parents[1]; _sy.path.insert(0, str(_REPO))
from r9700.paths import HOME as _HOME
import time, torch
dev = "cuda"
for name, nbytes in (("one FFN weight 71 MB", 13824 * 5120), ("one block 340 MB", 340 << 20), ("2 GB", 2 << 30)):
    dst = torch.empty(nbytes, dtype=torch.int8, device=dev)
    for kind in ("pageable", "pinned"):
        src = torch.randint(-127, 127, (nbytes,), dtype=torch.int8)
        if kind == "pinned":
            src = src.pin_memory()
        dst.copy_(src); torch.cuda.synchronize()
        n = 5; t = time.perf_counter()
        for _ in range(n):
            dst.copy_(src, non_blocking=(kind == "pinned"))
        torch.cuda.synchronize(); dt = (time.perf_counter() - t) / n
        ok = bool((dst[:1000].cpu() == src[:1000]).all())
        print(f"{name:22s} {kind:9s}: {nbytes / dt / 1e9:6.2f} GB/s  ({dt * 1e3:7.1f} ms)  -> a 13.6 GB expert in {13.6e9 / (nbytes / dt):5.2f} s  data ok={ok}", flush=True)
        del src
    del dst; torch.cuda.empty_cache()

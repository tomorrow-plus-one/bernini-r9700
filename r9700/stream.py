"""Block streaming: keep the weights of ONE transformer block in VRAM and overwrite them, block by block, from RAM.

The DiT runs its 40 blocks in a fixed order and every block has the same tensor shapes, so all block modules of both
experts can share a single set of VRAM tensors (the "slot", ~0.34 GB). Right before a block runs, its weights are
copied from page-locked RAM into the slot. The copy is queued on the same GPU stream as the compute, so it is ordered
correctly without any explicit synchronisation. Measured RAM->VRAM speed on this machine (PCIe 4.0 x8): 14.4 GB/s,
i.e. ~0.94 s for a whole 13.6 GB expert per forward.

VRAM for block weights: 13.6 GB -> 0.34 GB. Nothing is allocated or freed while sampling, and switching between the
high-noise and low-noise expert costs nothing (it is just which RAM copy the next block is read from).
Enable with BERNINI_BLOCK_STREAM=1 (needs BERNINI_QWEIGHT, replaces BERNINI_EXPERT_SLOT)."""
import time, torch


def _refs(block):
    out = []
    for m in block.modules():
        for n, p in m._parameters.items():
            if p is not None:
                out.append((m, "p", n))
        for n, b in m._buffers.items():
            if b is not None:
                out.append((m, "b", n))
    return out


def _get(m, kind, n):
    return m._parameters[n].data if kind == "p" else m._buffers[n]


def _set(m, kind, n, t):
    if kind == "p":
        m._parameters[n].data = t
    else:
        m._buffers[n] = t


class BlockStreamer:
    def __init__(self, experts, device, pin=True):
        t0 = time.time()
        self.device, self.masters, self.loaded, self.slot, self.pinned = device, {}, None, None, pin
        self.copies = 0; total = 0
        for name, model in experts.items():
            if model is None:
                continue
            per = []
            for i, blk in enumerate(model.blocks):
                refs = _refs(blk); src = []
                for (m, k, n) in refs:
                    t = _get(m, k, n).detach().cpu().contiguous()
                    if pin:
                        try:
                            t = t.pin_memory()
                        except RuntimeError:
                            self.pinned = pin = False
                    src.append(t); total += t.numel() * t.element_size()
                if self.slot is None:
                    self.slot = [t.to(device) for t in src]
                assert len(src) == len(self.slot) and all(a.shape == b.shape and a.dtype == b.dtype for a, b in zip(src, self.slot)), \
                    f"block {i} of {name} does not have the same tensor layout as the slot"
                for (m, k, n), g in zip(refs, self.slot):
                    _set(m, k, n, g)
                per.append(src)
                blk._apply = (lambda fn, recurse=True, _b=blk: _b)       # .to(device) / .to('cpu') must leave the shared slot alone
                blk.register_forward_pre_hook(lambda mod, args, _key=(name, i): self.load(_key))
            self.masters[name] = per
        slot_gb = sum(t.numel() * t.element_size() for t in self.slot) / 2**30
        print(f"[r9700.stream] {sum(len(v) for v in self.masters.values())} blocks of {list(self.masters)} share one VRAM slot of {slot_gb:.2f} GB; "
              f"{total / 2**30:.1f} GB kept in {'page-locked' if self.pinned else 'pageable'} RAM; set up in {time.time() - t0:.0f} s", flush=True)

    def load(self, key):
        if key == self.loaded:
            return
        for g, s in zip(self.slot, self.masters[key[0]][key[1]]):
            g.copy_(s, non_blocking=self.pinned)
        self.loaded = key; self.copies += 1

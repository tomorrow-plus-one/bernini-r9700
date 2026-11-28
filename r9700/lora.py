"""Merge a ComfyUI/Wan-format LoRA (keys like diffusion_model.blocks.N.self_attn.q.lora_up.weight) into a diffusers
WanTransformer3DModel, before the weights are converted to 8 bits.
  W += strength * (alpha / rank) * up @ down      (.lora_up / .lora_down / .alpha)
  bias += strength * diff_b                       (.diff_b)
  weight += strength * diff                       (.diff: norm weights, modulation tables)
Every key must find its target with a matching size; anything unmapped is an error, not a silent skip."""
import re, torch
from safetensors import safe_open

_BLOCK = {"q": "to_q", "k": "to_k", "v": "to_v", "o": "to_out.0"}
_TOP = {"head.head": "proj_out", "head.modulation": "scale_shift_table", "patch_embedding": "patch_embedding",
        "text_embedding.0": "condition_embedder.text_embedder.linear_1", "text_embedding.2": "condition_embedder.text_embedder.linear_2",
        "time_embedding.0": "condition_embedder.time_embedder.linear_1", "time_embedding.2": "condition_embedder.time_embedder.linear_2",
        "time_projection.1": "condition_embedder.time_proj"}


def map_name(k):
    k = k[len("diffusion_model."):] if k.startswith("diffusion_model.") else k
    m = re.match(r"blocks\.(\d+)\.(.+)$", k)
    if not m:
        return _TOP.get(k)
    b, r = m.groups()
    a = re.match(r"(self_attn|cross_attn)\.(.+)$", r)
    if a:
        attn = "attn1" if a.group(1) == "self_attn" else "attn2"
        return f"blocks.{b}.{attn}.{_BLOCK.get(a.group(2), a.group(2))}"     # norm_q / norm_k keep their names
    r = {"ffn.0": "ffn.net.0.proj", "ffn.2": "ffn.net.2", "norm3": "norm2", "modulation": "scale_shift_table"}.get(r)
    return f"blocks.{b}.{r}" if r else None


@torch.no_grad()
def merge_lora(model, path, strength=1.0):
    params = dict(model.named_parameters())
    groups = {}
    with safe_open(path, "pt") as f:
        for k in f.keys():
            base, kind = re.match(r"(.+?)\.(lora_up\.weight|lora_down\.weight|alpha|diff_b|diff)$", k).groups()
            groups.setdefault(base, {})[kind] = f.get_tensor(k).float()
    n_lora = n_diff = n_bias = 0; rel = []
    for base, g in groups.items():
        name = map_name(base)
        if name is None:
            raise KeyError(f"no target for LoRA key '{base}'")
        wkey = name if name in params else name + ".weight"
        if "lora_up.weight" in g:
            up, down = g["lora_up.weight"], g["lora_down.weight"]; rank = down.shape[0]
            delta = (up.flatten(1) @ down.flatten(1)) * (float(g.get("alpha", rank)) / rank * strength)
            p = params[wkey]; assert delta.numel() == p.numel(), (base, tuple(delta.shape), tuple(p.shape))
            w = p.data.float(); rel.append(float(delta.norm() / w.norm()))
            p.data.copy_((w + delta.view_as(w)).to(p.dtype)); n_lora += 1
        if "diff" in g:
            p = params[wkey]; assert g["diff"].numel() == p.numel(), (base, tuple(g["diff"].shape), tuple(p.shape))
            p.data.copy_((p.data.float() + strength * g["diff"].view_as(p)).to(p.dtype)); n_diff += 1
        if "diff_b" in g:
            p = params[name + ".bias"]; assert g["diff_b"].numel() == p.numel(), (base, tuple(g["diff_b"].shape), tuple(p.shape))
            p.data.copy_((p.data.float() + strength * g["diff_b"].view_as(p)).to(p.dtype)); n_bias += 1
    rel.sort()
    print(f"[r9700.lora] merged {path}: {n_lora} low-rank updates, {n_diff} weight diffs, {n_bias} bias diffs, strength {strength}; "
          f"|delta|/|W| median {rel[len(rel) // 2]:.3f} max {rel[-1]:.3f}", flush=True)
    return model

"""Finish a 480p / 16 fps edit for use in a 1080p / 30 fps video (v1).

The model outputs 848x480 at 16 fps. For slide-style videos most of the frame is unchanged and the source has it at
full resolution and full frame rate, so the source is reused wherever the edit did not change the picture:
  1. frame rate: the edit is interpolated to the source's frame rate (ffmpeg motion-compensated); the unchanged parts
     come from the real source frames, so interpolation errors can only appear inside edited areas
  2. change mask: difference of the blurred pictures (soft text is not a change), minus the global brightness shift,
     held over +-1 frame, grown and feathered
  3. keep-out areas: rectangles that always show the source (subtitles, characters, logos)
  4. up-scaling of the edited areas: bicubic, or Real-ESRGAN compact models (anime / general) on the GPU
usage: upscale_composite.py TAG [fps=source|16] [interp=mci|blend|hold] [name=hd] [up=bicubic|anime|general] [keep=x0,y0,x1,y1;...] [thr=8] [grow=3] [feather=2.5]
  keep= uses fractions of the frame, e.g. keep=0,0.72,1,1 protects the bottom 28% (subtitle band + corner characters)
reads work\\out14\\TAG.mp4 and TAG_src.mp4 (or the case's video); writes TAG_hd.mp4 (+ audio from TAG_audio.mp4) and
TAG_hd_check.png (source | plain bicubic | result | mask, centre crop of the middle frame)"""
import pathlib as _pl, sys as _sy
_REPO = _pl.Path(__file__).resolve().parents[1]; _sy.path.insert(0, str(_REPO))
from r9700.paths import HOME as _HOME
import json, pathlib, subprocess, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, imageio.v3 as iio, imageio_ffmpeg
from PIL import Image
t_start = time.time()
BASE = _HOME; ROOT = BASE / "work" / "out14"; tag = sys.argv[1]
opt = dict(a.split("=", 1) for a in sys.argv[2:])
thr = float(opt.get("thr", 8)); grow = int(opt.get("grow", 3)); feather = float(opt.get("feather", 2.5))
fps_mode = opt.get("fps", "source"); up_mode = opt.get("up", "bicubic")
interp = opt.get("interp", "mci"); suffix = opt.get("name", "hd")
keep = [tuple(float(v) for v in r.split(",")) for r in opt["keep"].split(";")] if opt.get("keep") else []
FF = imageio_ffmpeg.get_ffmpeg_exe()
edit_p = ROOT / f"{tag}.mp4"; src_p = ROOT / f"{tag}_src.mp4"
if not src_p.exists():
    src_p = pathlib.Path(json.loads((ROOT / f"{tag}.json").read_text(encoding="utf-8"))["video"])
info = subprocess.run([FF, "-hide_banner", "-i", str(src_p)], capture_output=True, text=True, encoding="utf-8", errors="replace").stderr
src_fps = float(next(l for l in info.splitlines() if "Video:" in l).split(" fps")[0].split(",")[-1])
n16 = iio.improps(edit_p).shape[0]; dur = (n16 - 1) / 16.0

# ---- 1. edit frames on the output timeline
if fps_mode == "source":
    rate = "30000/1001" if abs(src_fps - 29.97) < 0.01 else f"{src_fps:g}"; out_fps = src_fps
    e30 = ROOT / f"{tag}_interp.mp4"
    vf = {"mci": f"minterpolate=fps={rate}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1",   # motion-compensated: smooth, can smear small fast objects
          "blend": f"minterpolate=fps={rate}:mi_mode=blend",                                    # cross-fade: no smears, moving things ghost
          "hold": f"fps={rate}"}[interp]                                                        # repeat frames: clean, edited areas move at 16 fps
    subprocess.run([FF, "-v", "error", "-y", "-i", str(edit_p), "-vf", vf,
                    "-c:v", "libx264", "-crf", "6", "-preset", "fast", "-pix_fmt", "yuv444p", str(e30)], check=True)
    e = torch.from_numpy(iio.imread(e30, index=None)).permute(0, 3, 1, 2).float(); e30.unlink()
else:
    out_fps = 16.0
    e = torch.from_numpy(iio.imread(edit_p, index=None)).permute(0, 3, 1, 2).float()
n, _, h, w = e.shape
src_index = [int(round(i * src_fps / out_fps)) for i in range(n)]
need = src_index[-1] + 1
src_frames = [f for i, f in zip(range(need), iio.imiter(src_p))]
if len(src_frames) < need:                                   # source slightly shorter than the edit: drop the tail
    n = sum(1 for j in src_index if j < len(src_frames)); e = e[:n]; src_index = src_index[:n]
H, W = src_frames[0].shape[:2]
to_t = lambda a: torch.from_numpy(a).permute(2, 0, 1)[None].float()

# ---- 2./3. change mask at edit resolution
box = lambda x, k: F.avg_pool2d(x, k, stride=1, padding=k // 2)
lo = lambda x: box(box(x, 7), 7)
masks = []
for i in range(n):
    s_lo = F.interpolate(to_t(src_frames[src_index[i]]), size=(h, w), mode="bilinear", antialias=True)
    d = (lo(s_lo) - lo(e[i:i + 1])).abs().amax(1, keepdim=True); d = d - d.median()
    masks.append((d > thr).float())
mk = torch.cat(masks)
mk = torch.maximum(mk, torch.maximum(torch.roll(mk, 1, 0), torch.roll(mk, -1, 0)))
if grow:
    mk = F.max_pool2d(mk, 2 * grow + 1, stride=1, padding=grow)
for (x0, y0, x1, y1) in keep:
    mk[:, :, int(y0 * h):int(round(y1 * h)), int(x0 * w):int(round(x1 * w))] = 0
frac = float(mk.mean())


# ---- 4. up-scaler
class SRVGGNetCompact(nn.Module):                            # Real-ESRGAN "compact" architecture
    def __init__(self, num_conv, num_feat=64, upscale=4):
        super().__init__()
        self.upscale = upscale; body = [nn.Conv2d(3, num_feat, 3, 1, 1), nn.PReLU(num_feat)]
        for _ in range(num_conv):
            body += [nn.Conv2d(num_feat, num_feat, 3, 1, 1), nn.PReLU(num_feat)]
        body.append(nn.Conv2d(num_feat, 3 * upscale * upscale, 3, 1, 1)); self.body = nn.ModuleList(body)

    def forward(self, x):
        out = x
        for m in self.body:
            out = m(out)
        return F.pixel_shuffle(out, self.upscale) + F.interpolate(x, scale_factor=self.upscale, mode="nearest")


net = None
if up_mode in ("anime", "general"):
    f, nc = {"anime": ("realesr-animevideov3.pth", 16), "general": ("realesr-general-x4v3.pth", 32)}[up_mode]
    sd = torch.load(BASE / "pretrained_models" / "upscalers" / f, map_location="cpu", weights_only=True); sd = sd.get("params_ema", sd.get("params", sd))
    net = SRVGGNetCompact(nc); net.load_state_dict(sd, strict=True); net = net.eval().cuda().half()


@torch.no_grad()
def upscale(x):                                              # [1,3,h,w] 0..255 -> [1,3,H,W]
    if net is None:
        return F.interpolate(x, size=(H, W), mode="bicubic", align_corners=False).clamp(0, 255)
    y = net((x / 255).cuda().half()).float().clamp(0, 1) * 255
    return F.interpolate(y, size=(H, W), mode="bicubic", antialias=True, align_corners=False).clamp(0, 255).cpu()


# ---- composite
sc = H / h; kk = int(feather * sc * 4) | 1; a2 = torch.arange(kk) - kk // 2
g2 = torch.exp(-a2.float() ** 2 / (2 * (feather * sc) ** 2)); g2 = g2 / g2.sum()
byte = lambda t: t[0].permute(1, 2, 0).round().clamp(0, 255).byte().numpy()
silent = ROOT / f"{tag}_{suffix}_silent.mp4"; frames_out = []
for i in range(n):
    s = to_t(src_frames[src_index[i]]); up = upscale(e[i:i + 1])
    mh = F.interpolate(mk[i:i + 1], size=(H, W), mode="bilinear", align_corners=False)
    mh = F.conv2d(F.conv2d(mh, g2.view(1, 1, 1, -1), padding=(0, kk // 2)), g2.view(1, 1, -1, 1), padding=(kk // 2, 0)).clamp(0, 1)
    for (x0, y0, x1, y1) in keep:                            # feathering must not leak into a keep-out area
        mh[:, :, int(y0 * H):int(round(y1 * H)), int(x0 * W):int(round(x1 * W))] = 0
    comp = s * (1 - mh) + up * mh; frames_out.append(byte(comp))
    if i == n // 2:
        x0, y0 = W // 2 - 480, H // 2 - 270; crop = lambda a: a[y0:y0 + 540, x0:x0 + 960]
        plain = F.interpolate(e[i:i + 1], size=(H, W), mode="bicubic", align_corners=False)
        Image.fromarray(np.concatenate([np.concatenate([crop(byte(s)), crop(byte(plain))], 1),
                                        np.concatenate([crop(frames_out[-1]), crop(byte(mh.expand(1, 3, H, W) * 255))], 1)], 0)).save(ROOT / f"{tag}_{suffix}_check.png")
        Image.fromarray(frames_out[-1]).save(ROOT / f"{tag}_{suffix}_frame.png")
iio.imwrite(silent, np.stack(frames_out), fps=out_fps, codec="libx264", quality=None, macro_block_size=1, output_params=["-crf", "14", "-preset", "medium"])
final = ROOT / f"{tag}_{suffix}.mp4"; aud = ROOT / f"{tag}_audio.mp4"
if aud.exists():
    subprocess.run([FF, "-v", "error", "-y", "-i", str(silent), "-i", str(aud), "-map", "0:v:0", "-map", "1:a:0?", "-c", "copy", "-shortest", str(final)], check=True)
    silent.unlink()
else:
    silent.replace(final)
print(f"{final}: {W}x{H}, {n} frames at {out_fps:g} fps ({n / out_fps:.2f} s), interpolation {interp if fps_mode == 'source' else 'none'}, up-scaler {up_mode}, {len(keep)} keep-out area(s); "
      f"{frac:.1%} of the picture comes from the edit; {time.time() - t_start:.0f} s")

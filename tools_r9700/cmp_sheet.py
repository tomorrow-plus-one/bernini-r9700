"""Side-by-side sheet: rows = frames, columns = source | authors' sample (optional) | ours.
usage: cmp_sheet.py OUT.jpg SOURCE.mp4 OURS.mp4 [AUTHORS.mp4] [crop=x0,y0,x1,y1 in output pixels]"""
import pathlib as _pl, sys as _sy
_REPO = _pl.Path(__file__).resolve().parents[1]; _sy.path.insert(0, str(_REPO))
from r9700.paths import HOME as _HOME
import sys, numpy as np, imageio.v3 as iio, torch, torch.nn.functional as F
from PIL import Image
args = [a for a in sys.argv[1:] if not a.startswith("crop=")]; crop = next((a[5:] for a in sys.argv[1:] if a.startswith("crop=")), None)
out, src, ours = args[:3]; auth = args[3] if len(args) > 3 else None
o = iio.imread(ours, index=None); n, H, W, _ = o.shape
s = iio.imread(src, index=None); fps = iio.immeta(src).get("fps", 16); stride = max(1, round(fps / 16))
idx = [min(i * stride, len(s) - 1) for i in range(n)]
s = F.interpolate(torch.from_numpy(s[idx]).permute(0, 3, 1, 2).float(), size=(H, W), mode="bilinear", antialias=True).clamp(0, 255).byte().permute(0, 2, 3, 1).numpy()
cols = [s] + ([iio.imread(auth, index=None)] if auth else []) + [o]
if crop:
    x0, y0, x1, y1 = map(int, crop.split(",")); cols = [c[:, y0:y1, x0:x1] for c in cols]
rows = [np.concatenate([c[min(f, len(c) - 1)] for c in cols], axis=1) for f in (0, n // 2, n - 1)]
Image.fromarray(np.concatenate(rows, axis=0)).save(out, quality=88)
print(out, "columns: source |", "authors |" if auth else "", "ours; rows: frame 0,", n // 2, ",", n - 1, "; source stride", stride)

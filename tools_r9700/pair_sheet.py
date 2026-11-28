"""Two videos side by side at 3 moments (start / middle / end). usage: pair_sheet.py OUT.jpg LEFT.mp4 RIGHT.mp4 [height=360]"""
import pathlib as _pl, sys as _sy
_REPO = _pl.Path(__file__).resolve().parents[1]; _sy.path.insert(0, str(_REPO))
from r9700.paths import HOME as _HOME
import sys, numpy as np, imageio.v3 as iio
from PIL import Image
out, a, b = sys.argv[1:4]; hh = int(sys.argv[4]) if len(sys.argv) > 4 else 360
A, B = iio.imread(a, index=None), iio.imread(b, index=None)
fit = lambda f: np.asarray(Image.fromarray(f).resize((round(f.shape[1] * hh / f.shape[0]), hh), Image.LANCZOS))
rows = [np.concatenate([fit(A[int(p * (len(A) - 1))]), fit(B[int(p * (len(B) - 1))])], 1) for p in (0, 0.5, 1)]
Image.fromarray(np.concatenate(rows, 0)).save(out, quality=88); print(out, A.shape, B.shape)

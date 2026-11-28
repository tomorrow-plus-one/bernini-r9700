"""Contact sheet of a long video: N frames spread evenly, each labelled with its time. Also finds where the picture changes.
usage: overview.py VIDEO OUT.jpg [n=16] [start_sec end_sec]"""
import pathlib as _pl, sys as _sy
_REPO = _pl.Path(__file__).resolve().parents[1]; _sy.path.insert(0, str(_REPO))
from r9700.paths import HOME as _HOME
import sys, subprocess, numpy as np, imageio_ffmpeg
from PIL import Image, ImageDraw
ff = imageio_ffmpeg.get_ffmpeg_exe()
video, out = sys.argv[1], sys.argv[2]; n = int(sys.argv[3]) if len(sys.argv) > 3 else 16
info = subprocess.run([ff, "-hide_banner", "-i", video], capture_output=True, text=True, encoding="utf-8", errors="replace").stderr
d = next(l for l in info.splitlines() if "Duration" in l).split("Duration:")[1].split(",")[0].strip(); h, m, s = d.split(":")
dur = int(h) * 3600 + int(m) * 60 + float(s)
t0 = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0; t1 = float(sys.argv[5]) if len(sys.argv) > 5 else dur
W, H = 480, 270; tiles = []; times = [t0 + (t1 - t0) * (i + 0.5) / n for i in range(n)]
for t in times:
    raw = subprocess.run([ff, "-v", "error", "-ss", f"{t:.3f}", "-i", video, "-frames:v", "1", "-vf", f"scale={W}:{H}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True).stdout
    im = Image.frombytes("RGB", (W, H), raw) if len(raw) == W * H * 3 else Image.new("RGB", (W, H))
    dr = ImageDraw.Draw(im); lab = f"{int(t // 60)}:{t % 60:04.1f}"; dr.rectangle([0, 0, 70, 16], fill=(0, 0, 0)); dr.text((4, 2), lab, fill=(255, 255, 0))
    tiles.append(np.asarray(im))
cols = 4; rows = [np.concatenate(tiles[i:i + cols], axis=1) for i in range(0, n, cols) if len(tiles[i:i + cols]) == cols]
Image.fromarray(np.concatenate(rows, axis=0)).save(out, quality=85)
print(f"{video}: {dur:.1f} s; sheet {out} covers {t0:.1f}-{t1:.1f} s at", ", ".join(f"{int(t // 60)}:{t % 60:04.1f}" for t in times))

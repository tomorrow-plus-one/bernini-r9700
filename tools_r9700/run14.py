"""Run the 14B model with the current recommended settings (int8 weights, 4-step LoRA, fused kernels, block streaming).
usage: run14.py TAG CASE.json [frames=81] [start=SEC] [extra infer_single_gpu args...]
  start=SEC   use the part of the source video that begins at SEC (default 0). The model always takes (frames-1)/16 s.
  extra args  e.g. --max_image_size 1280 for 720p (default 848 = 480p)
The case file's media paths may be relative to the repo.
Outputs in work\\out14\\:  TAG.mp4 (edited, 16 fps, silent)   TAG_audio.mp4 (same picture + the source's audio for that part)
                         TAG_src.mp4 (the part of the source that was used, when start= is given)   log: logs\\run14_TAG.log"""
import pathlib as _pl, sys as _sy
_REPO = _pl.Path(__file__).resolve().parents[1]; _sy.path.insert(0, str(_REPO))
from r9700.paths import HOME as _HOME
import json, os, pathlib, subprocess, sys, time
import imageio_ffmpeg
ROOT = _HOME; REPO = _REPO; FF = imageio_ffmpeg.get_ffmpeg_exe()
tag, case_path = sys.argv[1], pathlib.Path(sys.argv[2]); rest = sys.argv[3:]
frames = rest.pop(0) if rest and rest[0].isdigit() else "81"
start = 0.0
if rest and rest[0].startswith("start="):
    start = float(rest.pop(0)[6:])
extra = rest
case = json.loads(case_path.read_text(encoding="utf-8"))
ab = lambda p: p if os.path.isabs(p) else str(REPO / p)
for k in ("video", "image"):
    if case.get(k):
        case[k] = ab(case[k])
if case.get("images"):
    case["images"] = [ab(p) for p in case["images"]]
out = ROOT / "work" / "out14" / f"{tag}.mp4"; out.parent.mkdir(parents=True, exist_ok=True); case["output"] = str(out)
case.pop("guidance_mode", None)
dur = (int(frames) - 1) / 16.0
original = case.get("video")
if original and start > 0:   # cut the wanted part first (re-encoded near-lossless, so the cut is frame-accurate)
    src = out.with_name(f"{tag}_src.mp4")
    subprocess.run([FF, "-v", "error", "-y", "-ss", f"{start:.3f}", "-i", original, "-t", f"{dur + 0.25:.3f}",
                    "-c:v", "libx264", "-crf", "10", "-preset", "fast", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", str(src)], check=True)
    case["video"] = str(src)
cf = out.with_suffix(".json"); cf.write_text(json.dumps(case, ensure_ascii=False, indent=1), encoding="utf-8")
env = dict(os.environ, PYTHONUTF8="1", BERNINI_VAE_DTYPE="fp16", BERNINI_NORM_MODE="fused", BERNINI_QWEIGHT="int8",
           BERNINI_QCACHE=str(ROOT / "work" / "qcache"), BERNINI_QTAG="lightx2v4", BERNINI_SWITCH_BOUNDARY="0.9", BERNINI_BLOCK_STREAM="1")
cmd = [sys.executable, "-u", str(_pl.Path(__file__).with_name("profile_run.py")), "run14_" + tag, "--config", str(ROOT / "pretrained_models" / "Bernini-R-Diffusers"),
       "--case", str(cf), "--guidance_mode", "cond", "--num_frames", frames, "--num_inference_steps", "4", "--flow_shift", "8"] + extra
t = time.time()
if out.exists():
    out.unlink()
with open(ROOT / "logs" / f"run14_{tag}.log", "w", encoding="utf-8") as log:
    rc = subprocess.run(cmd, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
msg = f"{tag}: exit {rc}, {time.time() - t:.0f} s, {out if out.exists() else 'NO OUTPUT'}"
if rc == 0 and out.exists() and original:   # put the source's audio for the same part back (the model outputs picture only)
    wa = out.with_name(f"{tag}_audio.mp4")
    r = subprocess.run([FF, "-v", "error", "-y", "-i", str(out), "-ss", f"{start:.3f}", "-t", f"{int(frames) / 16.0:.3f}", "-i", original,
                        "-map", "0:v:0", "-map", "1:a:0?", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", str(wa)], capture_output=True, text=True)
    msg += f" | with audio: {wa if r.returncode == 0 and wa.exists() else 'FAILED ' + r.stderr[-200:]}"
print(msg, flush=True)
sys.exit(rc)

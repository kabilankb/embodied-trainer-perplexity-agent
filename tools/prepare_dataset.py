#!/usr/bin/env python3
"""Make a training copy of a LeRobot dataset with smaller, fast-to-seek camera videos.

    python tools/prepare_dataset.py <dataset> <out_dir> [--max_side 320]

Big camera frames (720p and up) make every training step decode and push far more pixels than
ACT or SmolVLA use. This copies meta/ and data/ unchanged and re-encodes each camera video with
ffmpeg to at most --max_side pixels on the long side, H.264 with a keyframe every 2 frames
(LeRobot reads frames at random positions, so short GOPs decode much faster). Timestamps are
kept as they are. The original dataset is not touched. Prints one JSON object.
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path


def ffmpeg_bin():
    for c in ("ffmpeg",):
        p = shutil.which(c)
        if p:
            return p
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        raise SystemExit(json.dumps({"error": "ffmpeg not found; install it (sudo apt install ffmpeg) or pip install imageio-ffmpeg"}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("out")
    ap.add_argument("--max_side", type=int, default=320)
    ap.add_argument("--revision")
    a = ap.parse_args()
    t0 = time.time()

    src = Path(a.dataset).expanduser()
    if not (src / "meta" / "info.json").exists():
        if not re.fullmatch(r"[\w.-]+/[\w.-]+", a.dataset):
            raise SystemExit(json.dumps({"error": f"'{a.dataset}' is not a dataset folder or a Hugging Face id"}))
        from huggingface_hub import snapshot_download
        src = Path(snapshot_download(a.dataset, repo_type="dataset", revision=a.revision))
    out = Path(a.out).expanduser()
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    info = json.loads((src / "meta" / "info.json").read_text())
    shutil.copytree(src / "meta", out / "meta")
    shutil.copytree(src / "data", out / "data")
    ff = ffmpeg_bin()
    changed = []
    for key, feat in info["features"].items():
        if feat.get("dtype") != "video":
            continue
        names = feat.get("names") or []
        shp = feat["shape"]
        hi = names.index("height") if "height" in names else 0
        wi = names.index("width") if "width" in names else 1
        h, w = int(shp[hi]), int(shp[wi])
        s = min(1.0, a.max_side / max(h, w))
        nh, nw = int(round(h * s / 2)) * 2, int(round(w * s / 2)) * 2
        vids = sorted((src / "videos").rglob("*.mp4"))
        vids = [v for v in vids if f"/{key}/" in str(v) or v.parent.parent.name == key or key in v.parts]
        for v in vids:
            dst = out / v.relative_to(src)
            dst.parent.mkdir(parents=True, exist_ok=True)
            cmd = [ff, "-loglevel", "error", "-y", "-i", str(v), "-vf", f"scale={nw}:{nh}:flags=area",
                   "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-g", "2", "-pix_fmt", "yuv420p",
                   "-fps_mode", "passthrough", "-an", str(dst)]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode:
                raise SystemExit(json.dumps({"error": f"ffmpeg failed on {v.name}", "detail": r.stderr[-400:]}))
        shp = list(shp)
        shp[hi], shp[wi] = nh, nw
        feat["shape"] = shp
        vi = feat.get("info") or feat.get("video_info") or {}
        for k in list(vi):
            if k.endswith("height"):
                vi[k] = nh
            elif k.endswith("width"):
                vi[k] = nw
            elif k.endswith("codec"):
                vi[k] = "h264"
            elif k.endswith("pix_fmt"):
                vi[k] = "yuv420p"
        changed.append({"camera": key.split(".")[-1], "from": f"{w}x{h}", "to": f"{nw}x{nh}", "files": len(vids)})
    (out / "meta" / "info.json").write_text(json.dumps(info, indent=4))
    mb = lambda p: round(sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e6, 1)
    print(json.dumps({"prepared": str(out), "repo_id": "local/" + out.name, "cameras": changed,
                      "size_mb": {"original": mb(src), "prepared": mb(out)}, "seconds": round(time.time() - t0, 1)}))


if __name__ == "__main__":
    main()

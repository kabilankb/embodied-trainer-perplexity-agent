#!/usr/bin/env python3
"""Read a LeRobot dataset (local folder or Hugging Face id) and describe the robot and the data.

    python tools/inspect_dataset.py <dataset> [--plot out.png] [--revision REV]

Downloads only meta/ and data/ (no videos). Prints one JSON object:
  robot   what the dataset says about the embodiment: arms, joints, gripper, cameras, rate
  data    episodes, frames, lengths, tasks
  checks  problems found in the recorded actions, each with what it means
Works with LeRobot dataset formats v2.x and v3.0.
"""
import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def fetch(ds, revision=None):
    p = Path(ds).expanduser()
    if (p / "meta" / "info.json").exists():
        return p, "local"
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", ds):
        raise SystemExit(json.dumps({"error": f"'{ds}' is neither a local LeRobot dataset folder nor a Hugging Face id like user/name"}))
    from huggingface_hub import snapshot_download
    path = snapshot_download(ds, repo_type="dataset", revision=revision,
                             allow_patterns=["meta/*", "meta/**", "data/*", "data/**"])
    return Path(path), "hub"


def tasks_of(root):
    t = root / "meta" / "tasks.parquet"
    if t.exists():
        df = pd.read_parquet(t)
        if "task" in df.columns:
            return [str(x) for x in df["task"]]
        return [str(x) for x in df.index]
    t = root / "meta" / "tasks.jsonl"
    if t.exists():
        return [json.loads(line).get("task", "") for line in t.read_text().splitlines() if line.strip()]
    return []


def arms_of(names):
    """Group joint names into arms by a left_/right_ (or l_/r_) prefix."""
    groups = {}
    for n in names:
        m = re.match(r"^(left|right|l|r)[_.]", n)
        groups.setdefault(m.group(1) if m else "arm", []).append(n)
    return groups


def is_gripper(n):
    return bool(re.search(r"grip|finger|claw|hand", n, re.I))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--plot")
    ap.add_argument("--revision")
    a = ap.parse_args()

    root, where = fetch(a.dataset, a.revision)
    info = json.loads((root / "meta" / "info.json").read_text())
    feats = info.get("features", {})
    fps = float(info.get("fps") or 30)
    act = feats.get("action", {})
    names = act.get("names")
    if isinstance(names, dict):  # some v2 datasets nest names under a key
        names = next(iter(names.values()), None)
    adim = int((act.get("shape") or [0])[0])
    if not isinstance(names, list) or len(names) != adim:
        names = [f"joint_{i}" for i in range(adim)]
    clean = [n.removesuffix(".pos") for n in names]
    state = feats.get("observation.state", {})
    cams = []
    for k, v in feats.items():
        if v.get("dtype") in ("video", "image"):
            shp = v.get("shape") or []
            hw = (shp[0], shp[1]) if len(shp) == 3 and shp[2] in (1, 3) else (shp[1], shp[2]) if len(shp) == 3 else (None, None)
            cams.append({"key": k, "name": k.split(".")[-1], "height": hw[0], "width": hw[1], "stored_as": v.get("dtype")})
    groups = arms_of(clean)

    files = sorted((root / "data").rglob("*.parquet"))
    if not files:
        print(json.dumps({"error": "the dataset has no data files (no episodes recorded?)", "robot_type": info.get("robot_type"),
                          "episodes_in_info": info.get("total_episodes")}))
        return
    df = pd.concat([pd.read_parquet(f, columns=[c for c in ("episode_index", "timestamp", "action", "task_index")
                                                   if c in pd.read_parquet(f, columns=None).columns]) for f in files],
                   ignore_index=True)
    A = np.stack(df["action"].to_numpy()).astype(np.float64)
    ep = df["episode_index"].to_numpy()
    ts = df["timestamp"].to_numpy() if "timestamp" in df else None
    episodes = sorted(set(ep.tolist()))
    lengths = {e: int((ep == e).sum()) for e in episodes}
    secs = np.array([lengths[e] / fps for e in episodes])
    med = float(np.median(secs))

    lo, hi = A.min(0), A.max(0)
    span = np.maximum(hi - lo, 1e-9)
    checks = []

    def warn(kind, what, means, episodes_=None):
        c = {"check": kind, "found": what, "means": means}
        if episodes_ is not None:
            c["episodes"] = episodes_[:20]
        checks.append(c)

    n_nan = int(np.isnan(A).sum())
    if n_nan:
        warn("missing values", f"{n_nan} NaN values in the actions", "training will fail or learn garbage; drop those episodes")

    short = [e for e in episodes if lengths[e] / fps < 0.4 * med]
    long_ = [e for e in episodes if lengths[e] / fps > 2.5 * med]
    if short:
        warn("short episodes", f"{len(short)} episodes under 40% of the median length ({med:.1f} s)",
             "often a recording that was stopped early; check them before training", short)
    if long_:
        warn("long episodes", f"{len(long_)} episodes over 2.5x the median length",
             "often a retry or an idle pause left in; the policy will learn the hesitation", long_)

    static = []
    jumps = {}
    grip_idx = [i for i, n in enumerate(clean) if is_gripper(n)]
    grip_used = 0
    for e in episodes:
        m = ep == e
        Ae = A[m]
        if (Ae.std(0) / span).max() < 0.01:
            static.append(e)
        if len(Ae) > 1:
            d = np.abs(np.diff(Ae, axis=0)) / span
            for j in np.where(d.max(0) > 0.25)[0]:
                jumps.setdefault(clean[j], []).append(e)
        if grip_idx and ((Ae[:, grip_idx].max(0) - Ae[:, grip_idx].min(0)) / span[grip_idx]).max() > 0.2:
            grip_used += 1
    tails = {}
    for e in episodes:
        Ae = A[ep == e]
        moving = np.where((np.abs(Ae - Ae[-1]) / span).max(1) > 0.02)[0]
        last = int(moving[-1]) + 1 if len(moving) else 0
        if len(Ae) > 30:
            tails[e] = (len(Ae) - last) / fps
    idle = [e for e, s in tails.items() if s > max(3.0, 0.25 * lengths[e] / fps)]
    if len(idle) >= max(1, 0.3 * len(episodes)):
        avg = float(np.mean([tails[e] for e in idle]))
        warn("idle endings", f"{len(idle)} episodes end with the arm standing still for {avg:.0f} s on average",
             "the policy learns to wait; trim the idle ends (or record shorter episodes) so it learns when the task is done", idle)
    if static:
        warn("robot did not move", f"{len(static)} episodes where no joint moved more than 1% of its range",
             "empty recordings; remove them", static)
    for j, es in jumps.items():
        warn("sudden jumps", f"'{j}' jumps more than 25% of its range in one frame in {len(es)} episodes",
             "usually a dropped frame, a calibration glitch or a teleop spike; the policy may copy the jerk", es)
    unused = [clean[i] for i in range(adim) if span[i] < 1e-6]
    if unused:
        warn("unused joints", f"never moves: {', '.join(unused)}", "fine if the joint is locked; otherwise the teleop is not mapped to it")
    if grip_idx and grip_used < max(1, 0.5 * len(episodes)):
        warn("gripper rarely used", f"the gripper opened or closed in {grip_used} of {len(episodes)} episodes",
             "for a pick task most episodes should grasp; check the gripper calibration")
    if ts is not None:
        gaps = 0
        for e in episodes:
            t = ts[ep == e]
            if len(t) > 1:
                gaps += int((np.diff(t) > 1.5 / fps).sum())
        if gaps:
            warn("dropped frames", f"{gaps} gaps longer than 1.5 frames in the timestamps", "the camera or the arm could not keep up with the recording rate")
    n = len(episodes)
    if n < 10:
        warn("few episodes", f"{n} episodes", "too few for any policy to generalise; record at least 30-50 for a single task")
    elif n < 30:
        warn("few episodes", f"{n} episodes", "enough for ACT to learn a fixed task; VLAs like SmolVLA are usually given 50 or more")

    out = {
        "dataset": a.dataset, "source": where, "format": info.get("codebase_version"),
        "robot": {
            "robot_type": info.get("robot_type"),
            "arms": len(groups), "arm_names": [k for k in groups],
            "joints_per_arm": {k: len(v) for k, v in groups.items()},
            "action_dim": adim, "state_dim": int((state.get("shape") or [0])[0]),
            "joint_names": clean,
            "grippers": [clean[i] for i in grip_idx],
            "cameras": cams, "fps": fps,
            "action_units": "degrees / gripper percent (LeRobot so101/b601 style)" if any(n.endswith(".pos") for n in names) else "as recorded",
        },
        "data": {
            "episodes": n, "frames": int(len(A)),
            "minutes": round(len(A) / fps / 60, 1),
            "episode_seconds": {"min": round(float(secs.min()), 1), "median": round(med, 1), "max": round(float(secs.max()), 1)},
            "tasks": tasks_of(root)[:10],
            "joint_range": {clean[i]: [round(float(lo[i]), 1), round(float(hi[i]), 1)] for i in range(adim)},
        },
        "checks": checks,
        "verdict": "usable" if not any(c["check"] in ("missing values",) for c in checks) and n >= 5 else "fix first",
    }

    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        cols = 4 if adim > 8 else 3
        rows = math.ceil(adim / cols)
        fig, axs = plt.subplots(rows, cols, figsize=(cols * 3.4, rows * 2.1), squeeze=False)
        show = episodes[:: max(1, n // 6)][:6]
        for i in range(rows * cols):
            ax = axs[i // cols][i % cols]
            if i >= adim:
                ax.axis("off")
                continue
            for e in show:
                Ae = A[ep == e]
                ax.plot(np.arange(len(Ae)) / fps, Ae[:, i], lw=1)
            ax.set_title(clean[i], fontsize=9)
            ax.tick_params(labelsize=7)
        fig.suptitle(f"{a.dataset}: actions of {len(show)} episodes (seconds)", fontsize=10)
        fig.tight_layout()
        fig.savefig(a.plot, dpi=90)
        out["plot"] = a.plot
    print(json.dumps(out))


if __name__ == "__main__":
    main()

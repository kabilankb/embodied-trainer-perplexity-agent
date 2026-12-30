#!/usr/bin/env python3
"""Replay held-out episodes through a trained policy and compare its actions with the recorded ones.

    python tools/offline_eval.py <checkpoint/pretrained_model> [--episodes 0,1] [--max_frames 900] [--plot out.png]

The held-out episodes are found the way lerobot-train chose them (the last ceil(n * eval_split)
episodes of each task), from the checkpoint's train_config.json, unless --episodes is given.
Each episode is fed frame by frame to policy.select_action, exactly as on the robot, but with the
RECORDED camera images and joint states (open loop). The result is how far the policy's action is
from the human's, per joint, in the dataset's units and as a share of each joint's range.

This is not a success rate: on the real robot small errors add up (or get corrected). It does show
whether the policy learned the task's motion, and which joints it gets wrong. Prints one JSON object.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--episodes")
    ap.add_argument("--max_frames", type=int, default=900)
    ap.add_argument("--plot")
    ap.add_argument("--save_actions", help="save the policy's actions per held-out episode (npz) for tools/sim_check.py")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    t0 = time.time()

    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    ck = Path(a.checkpoint).expanduser()
    if (ck / "pretrained_model").is_dir():
        ck = ck / "pretrained_model"
    tc = json.loads((ck / "train_config.json").read_text())
    dcfg = tc["dataset"]
    cfg = PreTrainedConfig.from_pretrained(ck)
    cfg.device = a.device
    policy = get_policy_class(cfg.type).from_pretrained(ck, config=cfg)
    policy.to(a.device).eval()
    pre, post = make_pre_post_processors(cfg, pretrained_path=ck,
                                         preprocessor_overrides={"device_processor": {"device": a.device}})

    ds = LeRobotDataset(dcfg["repo_id"], root=dcfg.get("root"), video_backend=dcfg.get("video_backend") or "pyav")
    if a.episodes:
        eval_eps = [int(x) for x in a.episodes.split(",")]
    else:
        split = float(dcfg.get("eval_split") or 0.0)
        if split <= 0:
            raise SystemExit(json.dumps({"error": "this run held out no episodes (eval_split=0); pass --episodes"}))
        tasks = ds.meta.episodes["tasks"]
        by_task = {}
        for e in range(ds.num_episodes):
            by_task.setdefault(tasks[e][0] if tasks[e] else "", []).append(e)
        eval_eps = []
        for eps in by_task.values():
            eval_eps += eps[len(eps) - math.ceil(len(eps) * split):]

    names = ds.meta.features["action"].get("names") or [f"joint_{i}" for i in range(ds.meta.features["action"]["shape"][0])]
    names = [n.removesuffix(".pos") for n in names]
    stats = ds.meta.stats["action"]
    rng = np.maximum(np.asarray(stats["max"]) - np.asarray(stats["min"]), 1e-6)

    rename = tc.get("rename_map") or {}
    ep_index = np.asarray(ds.hf_dataset["episode_index"])
    per_ep = []
    saved = {}
    first_trace = None
    with torch.no_grad():
        for e in eval_eps:
            idx = np.where(ep_index == e)[0][: a.max_frames]
            policy.reset()
            pred, true = [], []
            for i in idx:
                item = ds[int(i)]
                batch = {rename.get(k, k): (v.unsqueeze(0) if isinstance(v, torch.Tensor) else v) for k, v in item.items()}
                batch["task"] = [item.get("task", "")]
                obs = pre(batch)
                act = post(policy.select_action(obs))
                pred.append(act.squeeze(0).float().cpu().numpy())
                true.append(item["action"].float().numpy())
            P, T = np.stack(pred), np.stack(true)
            hold = np.repeat(T[:1], len(T), 0)  # baseline: the arm stays at its first commanded pose
            saved[f"ep{int(e)}"] = P
            per_ep.append({"episode": int(e), "frames": int(len(T)),
                           "mae": np.abs(P - T).mean(0), "hold_mae": np.abs(hold - T).mean(0)})
            if first_trace is None:
                first_trace = (e, P, T)

    mae = np.mean([p["mae"] for p in per_ep], 0)
    hold = np.mean([p["hold_mae"] for p in per_ep], 0)
    pct = 100 * mae / rng
    out = {
        "checkpoint": str(ck), "policy": cfg.type, "dataset": dcfg["repo_id"],
        "held_out_episodes": [p["episode"] for p in per_ep], "frames": int(sum(p["frames"] for p in per_ep)),
        "per_joint": {n: {"mean_abs_error": round(float(m), 2), "percent_of_range": round(float(q), 1),
                          "if_arm_stood_still": round(float(h), 2)} for n, m, q, h in zip(names, mae, pct, hold)},
        "mean_percent_of_range": round(float(pct.mean()), 1),
        "error_vs_standing_still": round(float(mae.mean() / max(hold.mean(), 1e-9)), 2),
        "worst_joint": names[int(np.argmax(pct))],
        "seconds": round(time.time() - t0, 1),
        "how_to_read": ("Open-loop replay on episodes the policy never trained on. percent_of_range is the policy's average "
                        "action error as a share of each joint's recorded range. error_vs_standing_still compares it with an "
                        "arm that never moves (1.0 = no better than standing still; lower is better). Not a success rate: "
                        "test on the robot for that."),
    }
    if a.save_actions:
        np.savez(a.save_actions, names=np.array(names), fps=np.array(float(ds.meta.fps)), **saved)
        out["actions_saved"] = a.save_actions
    if a.plot and first_trace:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        e, P, T = first_trace
        n = P.shape[1]
        cols = 4 if n > 8 else 3
        rows = math.ceil(n / cols)
        fps = ds.meta.fps
        fig, axs = plt.subplots(rows, cols, figsize=(cols * 3.4, rows * 2.1), squeeze=False)
        t = np.arange(len(T)) / fps
        for j in range(rows * cols):
            ax = axs[j // cols][j % cols]
            if j >= n:
                ax.axis("off")
                continue
            ax.plot(t, T[:, j], color="#222", lw=1.4, label="recorded")
            ax.plot(t, P[:, j], color="#2a9d8f", lw=1.1, label="policy")
            ax.set_title(names[j], fontsize=9)
            ax.tick_params(labelsize=7)
        axs[0][0].legend(fontsize=7)
        fig.suptitle(f"{cfg.type} on held-out episode {e}: policy vs recorded actions (seconds)", fontsize=10)
        fig.tight_layout()
        fig.savefig(a.plot, dpi=90)
        out["plot"] = a.plot
    print(json.dumps(out))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Simulation safety check: replay a motion on the robot before the real arm makes it.

The motion is a sequence of LeRobot actions: what a trained policy commanded on held-out episodes
(saved by offline_eval.py --save_actions) or a recorded episode. Checks:

  envelope       every policy target inside the joint ranges the human demonstrated (+ a margin);
                 needs no model and does not depend on how the arm was calibrated
  sudden jumps   no joint moves more than a set angle between two frames
  speed          no joint faster than a safe speed (a warning)
  joint limits   inside the URDF limits (a warning: URDF limits are approximate)
  self-collision, table
                 on the robot's URDF with pinocchio, ONLY when the twin agrees with this arm: the
                 human's own recorded episodes are replayed first, and if they "hit" the table or
                 themselves in simulation, the URDF does not match how this arm was calibrated and
                 these two checks are reported as not trusted instead of raising false alarms

Nothing here talks to hardware. Prints one JSON object; --plot saves a picture.
"""
import argparse
import json
import math
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODELS = json.loads((ROOT / "server" / "sim_models.json").read_text())
URDF_CACHE = Path(os.environ.get("TRAINER_RUNS", ROOT / "runs")) / "urdfs"


def model_spec(key):
    m = MODELS.get(key)
    if not m:
        raise SystemExit(json.dumps({"error": f"no simulation model for '{key}'", "have": [k for k in MODELS if not k.startswith("_")]}))
    if "same_as" in m:
        base = dict(MODELS[m["same_as"]])
        base.update({k: v for k, v in m.items() if k != "same_as"})
        m = base
    return m


def urdf_path(spec):
    u = spec["urdf"]
    if "hf" in u:
        p = URDF_CACHE / "hf" / u["hf"]
        if not p.exists():
            from huggingface_hub import snapshot_download        # ONLINE once: lerobot/robot-urdfs (public)
            snapshot_download("lerobot/robot-urdfs", repo_type="dataset", local_dir=str(URDF_CACHE / "hf"),
                              allow_patterns=[u["hf"].split("/")[0] + "/*"])
        return p
    for c in u.get("local", []):
        p = Path(c).expanduser()
        if p.exists():
            return p
    raise SystemExit(json.dumps({"error": "the URDF for this robot is not on this machine", "looked_in": u.get("local")}))


def load(path):
    import pinocchio as pin
    pkg = [str(path.parent), str(path.parent.parent)]
    model = pin.buildModelFromUrdf(str(path))
    geom = None
    try:
        geom = pin.buildGeomFromUrdf(model, str(path), pin.GeometryType.COLLISION, package_dirs=pkg)
        if len(geom.geometryObjects) == 0:
            geom = None
    except Exception:
        geom = None
    return pin, model, geom


def joint_map(spec, model, names, side):
    """LeRobot action index -> (URDF q index, scale, offset)."""
    out, missing = [], []
    if "side_joints" in spec:
        if side not in ("left", "right"):
            raise SystemExit(json.dumps({"error": "say which side this OpenArm is (left or right)"}))
        jm = {f"joint_{i}": spec["side_joints"].format(side=side, i=i) for i in range(1, spec["n_joints"] + 1)}
    else:
        jm = spec["joints"]
    for i, n in enumerate(names):
        u = jm.get(n)
        g = spec.get("gripper")
        if u is None and g and n == g["name"]:
            jid = model.getJointId(g["urdf"])
            lo, hi = model.lowerPositionLimit[model.joints[jid].idx_q], model.upperPositionLimit[model.joints[jid].idx_q]
            a, b = g["from"]
            out.append((i, model.joints[jid].idx_q, (hi - lo) / (b - a), lo - a * (hi - lo) / (b - a), n, True))
            continue
        if u is None:
            continue                                          # e.g. the gripper of a robot without a gripper map
        if not model.existJointName(u):
            missing.append(u)
            continue
        jid = model.getJointId(u)
        out.append((i, model.joints[jid].idx_q, math.pi / 180, 0.0, n, False))
    if missing:
        raise SystemExit(json.dumps({"error": f"URDF has no joints {missing}"}))
    return out


def to_q(pin, model, a, jmap):
    q = pin.neutral(model)
    for i, qi, s, o, _, _ in jmap:
        q[qi] = a[i] * s + o
    return q


def load_dataset(ds_id, episodes=None):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    local = Path(ds_id).expanduser()
    kw = {"root": str(local)} if local.exists() else {}
    rid = ("local/" + local.name) if kw else ds_id
    ds = LeRobotDataset(rid, episodes=episodes, video_backend="pyav", **kw)
    names = [n.removesuffix(".pos") for n in ds.meta.features["action"]["names"]]
    ep = np.asarray(ds.hf_dataset["episode_index"])
    A = np.asarray(ds.hf_dataset["action"], dtype=float)
    return ds, names, {f"ep{int(e)}": A[ep == e] for e in np.unique(ep)}


class Twin:
    def __init__(self, spec, side, names):
        self.spec = spec
        self.path = urdf_path(spec)
        self.pin, self.model, self.geom = load(self.path)
        pin, model = self.pin, self.model
        self.data = model.createData()
        self.jmap = joint_map(spec, model, names, side)
        self.body = [j for j in self.jmap if not j[5]]
        self.cdata = None
        if self.geom is not None:
            geom = self.geom
            geom.addAllCollisionPairs()
            cd = pin.GeometryData(geom)
            pin.computeCollisions(model, self.data, geom, cd, pin.neutral(model), False)
            keep = [geom.collisionPairs[k] for k, cp in enumerate(geom.collisionPairs)
                    if not cd.collisionResults[k].isCollision()
                    and abs(geom.geometryObjects[cp.first].parentJoint - geom.geometryObjects[cp.second].parentJoint) > 1]
            geom.removeAllCollisionPairs()
            for cp in keep:
                geom.addCollisionPair(cp)
            self.cdata = pin.GeometryData(geom)
        self.arm_frames = [f for f in range(model.nframes) if model.frames[f].parentJoint >= 3]

    def pose(self, act):
        pin, model, data = self.pin, self.model, self.data
        q = to_q(pin, model, act, self.jmap)
        pin.forwardKinematics(model, data, q)
        pin.updateFramePlacements(model, data)
        zmin = min(data.oMf[f].translation[2] for f in self.arm_frames) if self.arm_frames else 0.0
        hit = None
        if self.cdata is not None and len(self.geom.collisionPairs):
            pin.updateGeometryPlacements(model, data, self.geom, self.cdata, q)
            if pin.computeCollisions(self.geom, self.cdata, True):
                k = next(k for k in range(len(self.geom.collisionPairs)) if self.cdata.collisionResults[k].isCollision())
                cp = self.geom.collisionPairs[k]
                hit = (self.geom.geometryObjects[cp.first].name, self.geom.geometryObjects[cp.second].name)
        over = [(n, math.degrees(max(self.model.lowerPositionLimit[qi] - q[qi], q[qi] - self.model.upperPositionLimit[qi])))
                for i, qi, s, o, n, g in self.body]
        return q, zmin, hit, over

    def geometry_rate(self, motions):
        """Share of frames of these (human-recorded) motions that hit the table or the arm itself."""
        bad = n = 0
        for A in motions.values():
            for act in A[::3]:
                _, zmin, hit, _ = self.pose(act)
                n += 1
                bad += bool(hit) or (self.spec.get("table_check") and zmin < -0.01)
        return bad / max(n, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", required=True)
    ap.add_argument("--side", default=None)
    ap.add_argument("--actions", help="npz from offline_eval --save_actions (names, fps, ep<N> arrays)")
    ap.add_argument("--dataset", required=True, help="the dataset the policy was trained on, or the recording to check")
    ap.add_argument("--episode", type=int, default=None, help="with no --actions: the recorded episode to check")
    ap.add_argument("--plot", default=None)
    ap.add_argument("--arm", choices=["left", "right"], default=None, help="two-arm data: check only this arm (left_*/right_* actions)")
    a = ap.parse_args()
    spec = model_spec(a.robot)

    ds, names, recorded = load_dataset(a.dataset)
    fps = float(ds.meta.fps)
    if a.actions:
        z = np.load(a.actions, allow_pickle=False)
        if [str(n) for n in z["names"]] != names:
            raise SystemExit(json.dumps({"error": f"policy actions {list(z['names'])} do not match the dataset's {names}"}))
        motions = {k: z[k] for k in z.files if k.startswith("ep")}
        source = "the policy's actions on held-out episodes (open loop)"
        if a.arm:
            source += f", {a.arm} arm"
    else:
        e = a.episode if a.episode is not None else int(sorted(int(k[2:]) for k in recorded)[0])
        motions = {f"ep{e}": recorded[f"ep{e}"]}
        source = f"recorded episode {e}"

    if a.arm:          # two-arm data: keep this arm's columns and drop the left_/right_ prefix
        pre = a.arm + "_"
        idx = [i for i, n in enumerate(names) if n.startswith(pre)]
        if not idx:
            raise SystemExit(json.dumps({"error": f"no '{pre}' actions in this dataset: {names}"}))
        names = [names[i][len(pre):] for i in idx]
        recorded = {k: v[:, idx] for k, v in recorded.items()}
        motions = {k: v[:, idx] for k, v in motions.items()}

    # The human's demonstrated envelope, per joint.
    allA = np.concatenate(list(recorded.values()))
    lo_d, hi_d = allA.min(0), allA.max(0)
    span = np.maximum(hi_d - lo_d, 1e-6)

    twin, twin_note, twin_ok = None, None, False
    try:
        twin = Twin(spec, a.side, names)
        demo = dict(list(recorded.items())[:4])
        rate = twin.geometry_rate(demo)
        twin_ok = rate <= 0.02
        twin_note = (f"twin agrees with this arm: {100 * rate:.1f}% of the human's recorded frames touch the table or the arm in simulation"
                     if twin_ok else
                     f"twin does NOT match how this arm was calibrated: {100 * rate:.0f}% of the human's own recorded frames would touch the table "
                     f"or the arm in simulation, so the table and self-collision checks are not trusted for this data")
    except SystemExit as e:
        twin_note = f"no simulation model: {json.loads(str(e)).get('error')}"
    except Exception as e:
        twin_note = f"the URDF could not be loaded: {type(e).__name__}: {e}"

    body_idx = [i for i, n in enumerate(names) if n != "gripper"]
    issues = {k: [] for k in ("envelope_fail", "envelope_warn", "jump", "speed", "limits", "table", "self")}
    lowest, fastest, keyposes = [], [], []
    nframes = 0
    for ep, A in motions.items():
        prev = None
        for t, act in enumerate(A):
            nframes += 1
            out_by = np.maximum(lo_d - act, act - hi_d) / span          # share of the demonstrated range
            j = int(np.argmax(out_by))
            if a.actions and out_by[j] > 0.15:
                issues["envelope_fail"].append((ep, t, names[j], round(float(out_by[j] * 100))))
            elif a.actions and out_by[j] > 0.05:
                issues["envelope_warn"].append((ep, t, names[j], round(float(out_by[j] * 100))))
            if prev is not None:
                d = np.abs(act[body_idx] - prev[body_idx])
                v = d * fps
                fastest.append(float(v.max()))
                k = body_idx[int(d.argmax())]
                if d.max() > spec.get("jump_fail_deg", 30):
                    issues["jump"].append((ep, t, names[k], round(float(d.max()), 1)))
                elif v.max() > spec.get("speed_warn_deg_s", 180):
                    issues["speed"].append((ep, t, names[k], round(float(v.max()))))
            else:
                fastest.append(0.0)
            prev = act
            if twin is not None:
                q, zmin, hit, over = twin.pose(act)
                lowest.append(zmin)
                worst = max(over, key=lambda x: x[1])
                if worst[1] > 10:
                    issues["limits"].append((ep, t, worst[0], round(worst[1], 1)))
                if spec.get("table_check") and zmin < -0.01:
                    issues["table"].append((ep, t, round(zmin * 100, 1)))
                if hit:
                    issues["self"].append((ep, t, *hit))
                if t % max(1, len(A) // 6) == 0:
                    keyposes.append((ep, t, q.copy()))

    def first(lst, fmt):
        if not lst:
            return None
        e, t, *rest = lst[0]
        return f"{len(lst)} frames; first in {e} at {t / fps:.1f} s: " + fmt(*rest)

    checks = []
    if a.actions:
        checks.append({"check": "inside the demonstrated range", "result": "fail" if issues["envelope_fail"] else ("warn" if issues["envelope_warn"] else "pass"),
                       "detail": first(issues["envelope_fail"] or issues["envelope_warn"], lambda n, p: f"{n} {p}% of its demonstrated range outside what the human did")
                       or "every target is inside the joint ranges of the demonstrations (5% margin)"})
    checks += [
        {"check": "sudden jumps", "result": "fail" if issues["jump"] else "pass",
         "detail": first(issues["jump"], lambda n, d: f"{n} jumps {d} deg in one frame") or f"no joint moves more than {spec.get('jump_fail_deg', 30)} deg between frames"},
        {"check": "speed", "result": "warn" if issues["speed"] else "pass",
         "detail": first(issues["speed"], lambda n, v: f"{n} at {v} deg/s") or f"fastest joint {max(fastest):.0f} deg/s (warning above {spec.get('speed_warn_deg_s', 180)})"},
    ]
    if twin is not None:
        geo = "fail" if twin_ok else "not trusted"
        checks += [
            {"check": "URDF joint limits", "result": "warn" if issues["limits"] else "pass",
             "detail": first(issues["limits"], lambda n, o: f"{n} {o} deg past the URDF limit") or "inside the URDF limits (10 deg tolerance)"},
            {"check": "self-collision", "result": (geo if issues["self"] else "pass") if twin.cdata is not None and twin_ok else ("not checked" if twin.cdata is None else "not trusted"),
             "detail": (first(issues["self"], lambda x, y: f"{x} touches {y}") or f"no contact between non-adjacent links ({len(twin.geom.collisionPairs)} pairs)")
                       if twin.cdata is not None and twin_ok else ("this URDF has no collision shapes" if twin.cdata is None else twin_note)},
            {"check": "table", "result": (geo if issues["table"] else "pass") if spec.get("table_check") and twin_ok else ("not checked" if not spec.get("table_check") else "not trusted"),
             "detail": (first(issues["table"], lambda z: f"arm {abs(z)} cm below the base plane") or f"lowest point {min(lowest) * 100:.1f} cm above the base plane")
                       if spec.get("table_check") and twin_ok else ("no table plane for this model" if not spec.get("table_check") else twin_note)},
        ]
    verdict = "FAIL" if any(c["result"] == "fail" for c in checks) else ("WARN" if any(c["result"] in ("warn",) for c in checks) else "PASS")
    out = {"verdict": verdict, "robot": a.robot, "motion": source, "episodes": list(motions), "frames": nframes,
           "seconds": round(nframes / fps, 1), "checks": checks, "twin": twin_note,
           "model_source": spec.get("verified"), "urdf": str(twin.path) if twin else None,
           "how_to_read": "Replayed in simulation, not on the arm. FAIL: do not run it on the arm. PASS does not prove the "
                          "task works or that the scene is clear: objects, people and the real table are not in the model."}

    if a.plot and twin is not None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        pin, model, data = twin.pin, twin.model, twin.data
        fig = plt.figure(figsize=(11, 4.2))
        ax = fig.add_subplot(1, 2, 1, projection="3d")
        bad = {(e, t) for k in ("envelope_fail", "jump", "table", "self") for e, t, *_r in issues[k]}
        for n, (e, t, q) in enumerate(keyposes[:8]):
            pin.forwardKinematics(model, data, q)
            pin.updateFramePlacements(model, data)
            pts = np.array([data.oMi[j].translation for j in range(1, model.njoints)])
            tip = data.oMf[twin.arm_frames[-1]].translation if twin.arm_frames else pts[-1]
            pts = np.vstack([[0, 0, 0], pts, tip])
            ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], "-o", color="#d62828" if (e, t) in bad else plt.cm.viridis(n / 8), ms=2.5, lw=1.6)
        if spec.get("table_check"):
            xx, yy = np.meshgrid(np.linspace(-0.4, 0.4, 2), np.linspace(-0.4, 0.4, 2))
            ax.plot_surface(xx, yy, np.zeros_like(xx), alpha=0.12, color="#888")
        ax.set_title(f"{a.robot}: poses along the motion (red = a failed frame)", fontsize=9)
        ax2 = fig.add_subplot(1, 2, 2)
        tt = np.arange(len(fastest)) / fps
        ax2.plot(tt, fastest, color="#e9a23b", lw=1.0, label="fastest joint (deg/s)")
        ax2.axhline(spec.get("speed_warn_deg_s", 180), color="#e9a23b", lw=0.8, ls=":")
        ax2.set_xlabel("seconds (episodes one after another)")
        ax2.legend(loc="upper right", fontsize=7)
        ax2.set_title(f"verdict: {verdict}   (twin {'agrees' if twin_ok else 'not trusted'})", fontsize=10,
                      color={"PASS": "#2a9d8f", "WARN": "#e9a23b", "FAIL": "#d62828"}[verdict])
        fig.tight_layout()
        fig.savefig(a.plot, dpi=90)
        plt.close(fig)
        out["plot"] = a.plot
    print(json.dumps(out))


if __name__ == "__main__":
    main()

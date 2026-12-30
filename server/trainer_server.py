#!/usr/bin/env python3
"""Embodied Perplexity Agent: the local server behind the MCP tools.

From one request in Perplexity: read a robot's LeRobot dataset, work out the embodiment, check the
recordings, recommend a policy that fits this machine, make a fast training copy, train with
LeRobot, evaluate on held-out episodes, and hand back the command to run it on the robot.

    GET  /status                      GPU, memory, the running job
    GET  /policies                    the policy catalogue (what each needs, what was measured here)
    POST /robot {dataset}             the robot and the data: arms, joints, cameras, episodes, checks, plot
    POST /recommend {dataset, goal}   which policy to train, why, how long, whether it fits
    POST /train {dataset, policy, steps, batch_size, max_side}   prepare + train in the background
    GET  /training[?run=]             progress: step, loss, held-out loss, speed, time left, curve
    POST /evaluate {run}              replay held-out episodes through the policy, per-joint error, plot
    GET  /runs                        past runs and their results
    GET  /deploy?run=                 the lerobot command that runs the policy on the robot (not executed)
    GET  /help?q=                     troubleshooting notes for robot learning problems
    POST /hardware {probe, robot}     what is plugged in: motor boards, CAN, cameras, calibration (probe: motor ping + pictures)
    POST /setup {robot, ports, ids, cameras, task}   numbered steps from plugging in to recording (commands for the user)
    GET  /robots                      the real robots the setup knows
    POST /sim_check {run | dataset, episode}   replay a policy (or a recording) in simulation before the arm moves
    POST /stop                        stop the running job

Standard library only. One GPU job at a time. Listens on 127.0.0.1 unless TRAINER_HOST is set,
and then only with TRAINER_TOKEN (sent by the MCP as X-Trainer-Token).
"""
import base64
import html as _html
import hashlib
import json
import math
import os
import re
import signal
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(os.environ.get("TRAINER_AGENT_DIR", Path(__file__).resolve().parents[1]))
RUNS = Path(os.environ.get("TRAINER_RUNS", ROOT / "runs"))
DATASETS = RUNS / "datasets"
INSPECT = RUNS / "inspect"
PY = Path(os.environ.get("TRAINER_PYTHON", ROOT / ".venv" / "bin" / "python"))
TRAIN_BIN = PY.parent / "lerobot-train"
HOST = os.environ.get("TRAINER_HOST", "127.0.0.1")
PORT = int(os.environ.get("TRAINER_PORT", "5581"))
TOKEN = os.environ.get("TRAINER_TOKEN", "")
LOCAL_NAMES = {"127.0.0.1", "localhost", "[::1]", HOST}
# Data-loading processes per training run. Each holds decoded frames in RAM; on a GB10 that shares
# its memory with a loaded 27B model, use 2.
WORKERS = int(os.environ.get("TRAINER_WORKERS", "6"))
HF_ID = re.compile(r"^[A-Za-z0-9][\w.-]{0,95}/[\w.-]{1,95}$")
NAME = re.compile(r"^[\w.-]{1,120}$")

# What each policy is, and what was measured on this machine. "trainable" policies can be started
# from the agent; the others are listed so the recommendation can say why they are not used here.
CATALOG = json.loads((ROOT / "server" / "policies.json").read_text())


class Refused(RuntimeError):
    """A request that cannot be done, with a message meant for the user."""


# --------------------------------------------------------------------------- helpers
def gpu():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
        name, used, total, util = [x.strip() for x in out.splitlines()[0].split(",")]
        used_gb, total_gb = float(used) / 1024, float(total) / 1024
        if total_gb == 0 or "N/A" in out:
            raise ValueError
        return {"name": name, "used_gb": round(used_gb, 1), "total_gb": round(total_gb, 1),
                "free_gb": round(total_gb - used_gb, 1), "busy_percent": int(util)}
    except Exception:
        # unified-memory systems (GB10) report no framebuffer total: use system memory instead
        mi = {l.split(":")[0]: int(l.split()[1]) for l in Path("/proc/meminfo").read_text().splitlines()}
        return {"name": "unified memory", "free_gb": round(mi["MemAvailable"] / 1048576, 1),
                "total_gb": round(mi["MemTotal"] / 1048576, 1), "used_gb": round((mi["MemTotal"] - mi["MemAvailable"]) / 1048576, 1)}


def check_dataset(ds):
    ds = (ds or "").strip()
    if not ds:
        raise Refused("say which dataset: a Hugging Face id like user/name, or a local LeRobot dataset folder")
    p = Path(ds).expanduser()
    if p.is_dir():
        p = p.resolve()
        if not (p / "meta" / "info.json").exists():
            raise Refused(f"{p} is not a LeRobot dataset (no meta/info.json)")
        if not str(p).startswith(str(Path.home())):
            raise Refused("local datasets must be under the home folder")
        return str(p)
    if not HF_ID.match(ds):
        raise Refused(f"'{ds}' is neither a Hugging Face dataset id (user/name) nor a local dataset folder")
    return ds


def safe(ds):
    return re.sub(r"[^\w.-]+", "_", ds.strip("/").split("/")[-1] if "/" in ds and not ds.startswith("/") else Path(ds).name)


def run_py(args, timeout):
    r = subprocess.run([str(PY), *args], capture_output=True, text=True, timeout=timeout, cwd=ROOT,
                       env={**os.environ, "HF_HUB_DISABLE_TELEMETRY": "1"})
    line = (r.stdout.strip().splitlines() or [""])[-1]
    try:
        return json.loads(line)
    except json.JSONDecodeError:
        raise Refused(f"the tool failed: {(r.stderr or r.stdout)[-600:]}")


def img64(path):
    try:
        return base64.b64encode(Path(path).read_bytes()).decode()
    except OSError:
        return None


# --------------------------------------------------------------------------- robot + data
def describe(ds):
    ds = check_dataset(ds)
    INSPECT.mkdir(parents=True, exist_ok=True)
    key = INSPECT / (safe(ds) + ".json")
    png = INSPECT / (safe(ds) + ".png")
    if key.exists() and png.exists() and time.time() - key.stat().st_mtime < 3600:
        out = json.loads(key.read_text())
    else:
        out = run_py(["tools/inspect_dataset.py", ds, "--plot", str(png)], 900)
        if out.get("error"):
            raise Refused(out["error"])
        key.write_text(json.dumps(out))
    out = dict(out)
    out["image_png_base64"] = img64(png)
    return out


def recommend(ds, goal=""):
    d = describe(ds)
    d.pop("image_png_base64", None)
    r, data = d["robot"], d["data"]
    g = gpu()
    goal = (goal or "").lower()
    # model names are not wishes: "can I train X-VLA" must not read as "I want language"
    goal = re.sub(r"\b(x-?vla|smol-?vla|open-?vla|gr00t|groot|pi0?\.?5|pi0|lawam|fastwam|long-?wam)\b", " ", goal)
    n_tasks = len(data.get("tasks") or [])
    wants_language = n_tasks > 1 or any(w in goal for w in ("language", "instruction", "several tasks", "multiple tasks", "generalis", "generaliz", "any object", "vla"))
    wants_wam = any(w in goal for w in ("wam", "world model", "world action", "video model"))
    big_cams = max([max(c.get("width") or 0, c.get("height") or 0) for c in r["cameras"]] or [0])
    rows = []
    for pid, p in CATALOG.items():
        need = p.get("measured_gb") or p.get("estimated_gb") or 0
        fits = need + 1.5 <= g["free_gb"]
        here = "gb10" if g["name"] == "unified memory" else "laptop"
        speed = p.get(f"measured_steps_per_s_{here}") or p.get("measured_steps_per_s")
        speed_from = here if p.get(f"measured_steps_per_s_{here}") else ("laptop" if p.get("measured_steps_per_s") else None)
        steps = p.get("default_steps", 20000)
        rows.append({
            "policy": pid, "what": p["what"], "kind": p["kind"], "size": p["size"],
            "uses_language": p.get("language", False),
            "gpu_memory_gb": need, "memory_was": "measured here" if p.get("measured_gb") else "estimated, not run here",
            "fits_now": fits, "can_start_from_agent": p.get("trainable", False),
            "suggested_steps": steps, "batch_size": p.get("batch_size", 8),
            "estimated_minutes": round(steps / speed / 60) if speed else None,
            "speed_measured_on": {"gb10": "the GB10, beside the loaded 27B model", "laptop": "the RTX PRO 5000 laptop"}.get(speed_from),
        })
    pick, why = None, []
    if wants_wam:
        why.append("You asked for a world action model. The WAMs here (LaWAM, FastWAM, Long-WAM) need more GPU memory than this "
                   "machine has free, or were not tested here; see their rows. A VLA is the closest thing that runs now.")
    if wants_language:
        pick = "smolvla"
        why.append(f"{'The dataset has ' + str(n_tasks) + ' different task descriptions' if n_tasks > 1 else 'You want the robot to follow instructions'}: "
                   "a VLA reads the instruction, ACT ignores it. SmolVLA is the VLA that fits a 24 GB GPU and starts from a "
                   "pretrained base, which matters with few episodes.")
    else:
        pick = "act"
        why.append(f"One task ('{(data.get('tasks') or ['?'])[0]}') and {data['episodes']} episodes: ACT learns a fixed task "
                   "from few demonstrations, trains fastest and is light to run on the robot's computer. "
                   "Try SmolVLA next if ACT is not robust to changes in the scene.")
    best = next(x for x in rows if x["policy"] == pick)
    if not best["fits_now"]:
        why.append(f"Note: {pick} needs about {best['gpu_memory_gb']} GB and {g['free_gb']} GB is free right now; stop other GPU work first.")
    if big_cams > 400:
        why.append(f"The cameras are recorded at up to {big_cams} px; training uses a copy scaled to 320 px on the long side, which "
                   "made training about 15x faster here with the same held-out loss after 300 steps.")
    if data["episodes"] < 30:
        why.append(f"{data['episodes']} episodes is little data; expect a policy that works in the recorded setup only. 50+ episodes with "
                   "varied object positions give a policy that copes with changes.")
    arms = r["arms"]
    return {"dataset": d["dataset"], "robot": f"{r['robot_type']}: {arms} arm(s), {r['action_dim']} joints, "
            f"{len(r['cameras'])} camera(s), {int(r['fps'])} fps", "recommended": pick, "why": why,
            "gpu": g, "options": sorted(rows, key=lambda x: (x["policy"] != pick, not x["can_start_from_agent"], x["gpu_memory_gb"]))}


# --------------------------------------------------------------------------- jobs
_job = {"proc": None, "run": None, "kind": None, "started": None}
_lock = threading.Lock()


def running():
    p = _job["proc"]
    return p is not None and p.poll() is None


def run_dir(run):
    if not run or not NAME.match(run):
        raise Refused("unknown run name")
    d = RUNS / run
    if not (d / "job.json").exists():
        raise Refused(f"no run called {run}; see list_runs")
    return d


def latest_run():
    runs = sorted((p for p in RUNS.glob("*/job.json")), key=lambda p: p.stat().st_mtime)
    return runs[-1].parent.name if runs else None


def start(run, kind, script, stdin=False, env=None):
    with _lock:
        if running():
            raise Refused(f"the GPU is busy with {_job['kind']} '{_job['run']}'; wait, or stop_job first")
        d = RUNS / run
        (d / "run.sh").write_text(script)
        log = open(d / "train.log", "w")
        _job.update(proc=subprocess.Popen(["bash", str(d / "run.sh")], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                          stdin=subprocess.PIPE if stdin else None, start_new_session=True,
                                          env={**os.environ, "HF_HUB_DISABLE_TELEMETRY": "1", **(env or {})}),
                    run=run, kind=kind, started=time.time())


def stop():
    if not running():
        return {"stopped": False, "note": "nothing was running"}
    if (_job["kind"] or "").startswith("robot:"):
        os.killpg(_job["proc"].pid, signal.SIGINT)      # LeRobot ends cleanly: saves the dataset, torque off
        for _ in range(40):
            if not running():
                break
            time.sleep(0.5)
    if running():
        os.killpg(_job["proc"].pid, signal.SIGTERM)
    for _ in range(30):
        if not running():
            break
        time.sleep(0.5)
    if running():
        os.killpg(_job["proc"].pid, signal.SIGKILL)
    return {"stopped": True, "run": _job["run"]}


def train(ds, policy="act", steps=None, batch_size=None, max_side=320, name=None):
    ds = check_dataset(ds)
    p = CATALOG.get(policy)
    if not p:
        raise Refused(f"unknown policy '{policy}'; choose from {', '.join(CATALOG)}")
    if not p.get("trainable"):
        raise Refused(f"{policy} is in the catalogue but not enabled for training from the agent on this machine: {p.get('why_not', '')}")
    steps = int(steps or p.get("default_steps", 20000))
    if not 50 <= steps <= 300000:
        raise Refused("steps must be between 50 and 300000")
    bs = int(batch_size or p.get("batch_size", 8))
    if not 1 <= bs <= 256:
        raise Refused("batch_size must be between 1 and 256")
    max_side = int(max_side or 0)
    d = describe(ds)
    d.pop("image_png_base64", None)
    run = name or f"{policy}_{safe(ds)}_{time.strftime('%m%d_%H%M%S')}"
    if not NAME.match(run):
        raise Refused("run names may use letters, digits, '.', '_' and '-' only")
    rd = RUNS / run
    if (rd / "job.json").exists():
        raise Refused(f"a run called {run} exists already")
    rd.mkdir(parents=True)
    big = max([max(c.get("width") or 0, c.get("height") or 0) for c in d["robot"]["cameras"]] or [0])
    lines = ["set -o pipefail"]
    if max_side and big > max_side:
        prepared = DATASETS / f"{safe(ds)}_{max_side}"
        if not (prepared / "meta" / "info.json").exists():
            lines.append(f"echo 'PREPARE: scaling camera videos to {max_side} px'")
            lines.append(f"{q(PY)} tools/prepare_dataset.py {q(ds)} {q(prepared)} --max_side {max_side} || exit 3")
        repo, root = f"local/{prepared.name}", str(prepared)
    elif Path(ds).is_dir():
        repo, root, prepared = f"local/{Path(ds).name}", ds, None
    else:
        repo, root, prepared = ds, None, None
    pol = [f"--policy.path={p['path']}"] if p.get("path") else [f"--policy.type={p['type']}"]
    rename = camera_map(d["robot"]["cameras"], p.get("camera_slots"))
    if rename:
        pol.append("--rename_map=" + json.dumps(rename))
    args = [f"--dataset.repo_id={repo}", *( [f"--dataset.root={root}"] if root else [] ),
            "--dataset.eval_split=0.1", "--dataset.video_backend=pyav", *pol,
            "--policy.push_to_hub=false", "--policy.device=cuda", f"--batch_size={bs}", f"--steps={steps}",
            f"--log_freq={max(10, steps // 200)}", f"--eval_steps={max(50, steps // 10)}", f"--save_freq={max(100, steps // 4)}",
            "--env_eval_freq=0", f"--num_workers={WORKERS}", "--trackio.enable=false", "--trackio.push_to_hub=false",
            f"--output_dir={rd / 'out'}", f"--job_name={run}", *p.get("extra_args", [])]
    lines.append("echo 'TRAIN: starting lerobot-train'")
    lines.append(" ".join([q(TRAIN_BIN), *map(q, args)]))
    lines.append("echo EXIT_CODE=$? ")
    job = {"run": run, "dataset": ds, "trained_on": repo, "policy": policy, "steps": steps, "batch_size": bs,
           "camera_names_for_policy": rename or None,
           "max_side": max_side if prepared else None, "robot": d["robot"], "tasks": d["data"]["tasks"],
           "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    (rd / "job.json").write_text(json.dumps(job, indent=1))
    start(run, "training", "\n".join(lines) + "\n")
    sp = p.get("measured_steps_per_s")
    return {"started": run, "policy": policy, "steps": steps, "batch_size": bs, "dataset": ds,
            "training_copy": f"camera videos scaled to {max_side} px" if prepared else "original dataset",
            "held_out": "the last 10% of episodes of each task are kept out of training and used for evaluation",
            "estimated_minutes": round(steps / sp / 60) if sp else None,
            "next": "training_status shows progress; evaluate_policy when it has finished"}


def camera_map(cams, slots):
    """Pretrained VLAs expect fixed camera names (camera1, camera2, ...). Map the dataset's cameras onto
    them: the scene camera (top/front/main) first, then wrist cameras, then the rest."""
    if not slots:
        return {}
    keys = [c["key"] for c in cams]
    rank = lambda k: (0 if re.search(r"top|front|scene|main|head|high", k) else 1 if "wrist" in k else 2, keys.index(k))
    ordered = sorted(keys, key=rank)
    if len(ordered) > len(slots):
        raise Refused(f"this policy takes at most {len(slots)} cameras and the dataset has {len(ordered)}")
    return {k: s for k, s in zip(ordered, slots)}


def q(x):
    s = str(x)
    return "'" + s.replace("'", "'\\''") + "'"


STEP = re.compile(r"step:\S+ smpl:\S+ ep:\S+ epch:(\S+) loss:(\S+).*?step_s:(\S+)(?:.*?mem_gb:(\S+))?")
EVAL = re.compile(r"step (\d+): eval_loss=(\S+)")
BAR = re.compile(r"(\d+)/(\d+) \[")


def training(run=None):
    run = run or latest_run()
    if not run:
        return {"runs": 0, "note": "nothing trained yet"}
    d = run_dir(run)
    job = json.loads((d / "job.json").read_text())
    text = (d / "train.log").read_text(errors="replace").replace("\r", "\n") if (d / "train.log").exists() else ""
    losses, evals, speed, mem = [], [], None, None
    log_freq = max(10, job["steps"] // 200)
    for m in STEP.finditer(text):
        losses.append(float(m.group(2)))
        speed = float(m.group(3))
        mem = m.group(4) and float(m.group(4))
    for m in EVAL.finditer(text):
        evals.append({"step": int(m.group(1)), "held_out_loss": float(m.group(2))})
    bars = BAR.findall(text)
    done = int(bars[-1][0]) if bars else len(losses) * log_freq
    exit_m = re.search(r"EXIT_CODE=(\d+)", text)
    is_running = running() and _job["run"] == run
    state = "running" if is_running else ("finished" if exit_m and exit_m.group(1) == "0" else
                                          "failed" if exit_m else "stopped" if text else "not started")
    phase = "preparing the dataset" if "PREPARE:" in text and "TRAIN:" not in text else "training"
    out = {"run": run, "state": state, "phase": phase if is_running else None, "policy": job["policy"],
           "dataset": job["dataset"], "step": done, "of": job["steps"], "percent": round(100 * done / job["steps"], 1),
           "latest_loss": losses[-1] if losses else None, "first_loss": losses[0] if losses else None,
           "held_out_loss": evals, "seconds_per_step": speed, "gpu_memory_gb": mem}
    if is_running and speed and done:
        out["minutes_left"] = round((job["steps"] - done) * speed / 60, 1)
    if state == "failed":
        errs = [l for l in text.splitlines() if re.search(r"Error|error:|Traceback|CUDA out of memory", l)]
        out["error"] = (errs[-1] if errs else text.strip().splitlines()[-1])[-400:]
        out["help"] = help_notes(out["error"], 1)
    if state == "finished":
        out["next"] = "evaluate_policy replays the held-out episodes through it"
    out["loss_curve"] = losses
    return out


def evaluate(run=None, max_frames=900):
    run = run or latest_run()
    d = run_dir(run)
    ck = d / "out" / "checkpoints" / "last" / "pretrained_model"
    if not ck.exists():
        raise Refused(f"run {run} has no finished checkpoint yet")
    if running():
        raise Refused(f"the GPU is busy with {_job['kind']} '{_job['run']}'")
    png = d / "eval.png"
    out = run_py(["tools/offline_eval.py", str(ck), "--max_frames", str(int(max_frames)), "--plot", str(png),
                  "--save_actions", str(d / "policy_actions.npz")], 1800)
    (d / "sim_check.json").unlink(missing_ok=True)          # new actions: an old simulation check no longer applies
    (d / "eval.json").write_text(json.dumps(out, indent=1))
    out["run"] = run
    out["image_png_base64"] = img64(png)
    return out


def runs():
    out = []
    for jf in sorted(RUNS.glob("*/job.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        j = json.loads(jf.read_text())
        t = training(j["run"])
        e = jf.parent / "eval.json"
        ev = json.loads(e.read_text()) if e.exists() else None
        out.append({"run": j["run"], "policy": j["policy"], "dataset": j["dataset"], "state": t["state"],
                    "steps": f"{t['step']}/{j['steps']}", "held_out_loss": (t["held_out_loss"] or [{}])[-1].get("held_out_loss"),
                    "eval_error_percent_of_range": ev and ev.get("mean_percent_of_range"),
                    "eval_vs_standing_still": ev and ev.get("error_vs_standing_still"), "created": j["created"]})
    return {"runs": out}


def deploy(run=None):
    run = run or latest_run()
    d = run_dir(run)
    j = json.loads((d / "job.json").read_text())
    ck = d / "out" / "checkpoints" / "last" / "pretrained_model"
    if not ck.exists():
        raise Refused(f"run {run} has no finished checkpoint yet")
    rt = j["robot"].get("robot_type") or "?"
    cams = [c["name"] for c in j["robot"]["cameras"]]
    task = (j.get("tasks") or ["the task"])[0]
    cam_arg = "{ " + ", ".join(f"{c}: {{type: opencv, index_or_path: <{c} camera>, width: 640, height: 480, fps: 30}}" for c in cams) + " }"
    key = robot_key(rt)
    two = ROBOT_DB["dataset_aliases"].get(rt) or (rt if rt in ROBOT_DB["bimanual"] else None)
    if key and ROBOTS[key].get("port_kind") == "two_arm":
        rob = (f"--robot.type={ROBOTS[key]['follower']} --robot.id=<calibration id, without _left/_right> "
               "--robot.left_arm_config.port=<left port> --robot.left_arm_config.motor_family=<dm|rs> "
               "--robot.right_arm_config.port=<right port> --robot.right_arm_config.motor_family=<dm|rs> "
               "(add --robot.<side>_arm_config.can_adapter=socketcan for an rs arm)")
    elif key:
        rob = " ".join(robot_cli(key, "<follower port>", "<your calibration id>"))
    else:
        rob = f"--robot.type={two or rt} --robot.port=<arm port> --robot.id=<your calibration id>"
    tc = ck / "train_config.json"
    rename = (json.loads(tc.read_text()).get("rename_map") if tc.exists() else None) or j.get("camera_names_for_policy")
    cmd = (f"lerobot-rollout --strategy.type=base --policy.path={ck} {rob} "
           f"--robot.cameras=\"{cam_arg}\" --task=\"{task}\" --duration=30 --return_to_initial_position=true --display_data=false"
           + (f" --rename_map='{json.dumps(rename)}'" if rename else ""))
    return {"run": run, "checkpoint": str(ck), "robot_type": rt, "lerobot_robot": (ROBOTS[key]["follower"] if key else two or rt),
            "fill_in": "Ask for the robot setup (setup_robot) to get the real port and calibration id on this machine.",
            "cameras_the_policy_expects": cams,
            "command": cmd,
            "before_you_run": ["Use the SAME camera names, positions and resolution as in the recordings; the policy only knows those views.",
                               "Use the same calibration id as when recording, or the joints will be offset.",
                               "Keep a hand on the power switch for the first episode and start with the arm in its usual start pose.",
                               "Copy the checkpoint folder to the robot's computer if the arm is attached elsewhere."],
            "note": "LeRobot 0.7.1 runs policies with lerobot-rollout (lerobot-record no longer takes a policy). You can run this yourself, or ask the agent to run it (robot_run with action run_policy): it shows the command and starts only after you confirm with a one-time code."}


def help_notes(query, top=3):
    text = (ROOT / "docs" / "robot-help.md").read_text()
    secs = re.split(r"\n(?=## )", text)
    words = set(re.findall(r"[a-z0-9]{3,}", (query or "").lower()))
    scored = []
    for s in secs[1:]:
        head = s.splitlines()[0][3:]
        kw = re.search(r"\nkeywords: (.*)", s)
        bag = set(re.findall(r"[a-z0-9]{3,}", (head + " " + (kw.group(1) if kw else "")).lower()))
        body = set(re.findall(r"[a-z0-9]{3,}", s.lower()))
        score = 3 * len(words & bag) + len(words & body)
        if score:
            scored.append((score, head, re.sub(r"\nkeywords: .*", "", s).split("\n", 1)[1].strip()))
    scored.sort(key=lambda x: -x[0])
    return [{"problem": h, "what_to_do": b} for _, h, b in scored[:top]] or [{"problem": "no matching note",
            "what_to_do": "describe the symptom (what the arm does, what the log says)"}]


# --------------------------------------------------------------------------- real robot: detect + setup plan
# The agent looks at what is plugged in and writes the steps; every step that moves the arm is a
# command for the user to run. The agent never moves a robot.
ROBOT_DB = json.loads((ROOT / "server" / "robots.json").read_text())
ROBOTS = ROBOT_DB["robots"]
HW_LAST = RUNS / "hardware_last.json"
ROBOT_KEY = re.compile(r"^[\w.-]{1,60}$")
DEV = re.compile(r"^(/dev/[\w./:+-]{1,200}|can\d{1,2}|vcan\d{1,2})$")


def robot_key(name):
    """A robot key from robots.json from the user's words or a dataset robot_type, or None.
    Raises Refused when the words fit several robots (e.g. 'reBot' without DM or RS)."""
    if not name:
        return None
    norm = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())
    n = norm(name)
    names = {k: {norm(k)} | {norm(a) for a in r["aliases"]} for k, r in ROBOTS.items()}
    exact = [k for k, ns in names.items() if n in ns]
    if exact:
        return exact[0]
    inside = [k for k, ns in names.items() if any(len(a) > 3 and a in n for a in ns)]
    if len(inside) == 1:
        return inside[0]
    part = [k for k, ns in names.items() if len(n) > 3 and any(n in a for a in ns)]
    if len(set(inside + part)) > 1:
        raise Refused(f"'{name}' fits several robots: " + ", ".join(f"{k} ({ROBOTS[k]['name']})" for k in sorted(set(inside + part))) + ". Which one?")
    return (inside + part)[0] if inside + part else None


def hardware(probe=False, robot=None):
    args = [str(ROOT / "tools" / "detect_hardware.py")]
    if probe:
        pics = RUNS / "hardware_pictures"
        args += ["--probe", "--pictures", str(pics)]
        k = robot_key(robot)
        if k and ROBOTS[k]["port_kind"] == "serial" and k not in ("rebot_dm",):
            args += ["--robot", ROBOTS[k]["follower"]]
    hw = run_py(args, timeout=120)
    # What changed since the last look: unplugging one arm tells which port is which.
    try:
        before = json.loads(HW_LAST.read_text())
    except (OSError, ValueError):
        before = None
    if before:
        old = {p.get("stable_path") or p["port"] for p in before.get("serial_ports", [])}
        new = {p.get("stable_path") or p["port"] for p in hw["serial_ports"]}
        oldc = {c.get("stable_path") or c["device"] for c in before.get("cameras", [])}
        newc = {c.get("stable_path") or c["device"] for c in hw["cameras"]}
        hw["changes_since_last_look"] = {"ports_unplugged": sorted(old - new), "ports_plugged_in": sorted(new - old),
                                         "cameras_unplugged": sorted(oldc - newc), "cameras_plugged_in": sorted(newc - oldc),
                                         "last_look": time.strftime("%H:%M:%S", time.localtime(HW_LAST.stat().st_mtime))}
    HW_LAST.parent.mkdir(parents=True, exist_ok=True)
    tmp = HW_LAST.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps({k: hw[k] for k in ("serial_ports", "cameras", "can_links")}))
    tmp.replace(HW_LAST)
    motor = [p for p in hw["serial_ports"] if p["kind"] == "motor_serial"]
    can = hw["can_adapters"] or hw["can_links"]
    guesses = sorted({f for p in motor for f in p["fits_robots"]} | ({f for a in hw["can_adapters"] for f in a["fits_robots"]} if can else set()))
    hw["summary"] = {
        "motor_ports": len(motor), "can_adapters": len(hw["can_adapters"]), "can_links": [f"{c['interface']} ({'up' if c['up'] else 'down'})" for c in hw["can_links"]],
        "cameras": [f"{c['device']} {c['name']}" + (" (built-in)" if c["built_in"] else "") for c in hw["cameras"]],
        "robots_this_could_be": [f"{k}: {ROBOTS[k]['name']}" for k in guesses if k in ROBOTS],
        "calibration_files": len(hw["calibration"]["files"]),
    }
    if not motor and not can:
        hw["summary"]["note"] = "No robot adapter found. Plug the arm's USB cable in (and its power), then ask again."
    pic = hw.pop("pictures", None)
    if pic:
        hw["image_png_base64"] = img64(pic)
    return hw


def _port(p):
    return p.get("stable_path") or p["port"]


def _cam_arg(cams):
    return "{ " + ", ".join(f"{n}: {{type: opencv, index_or_path: {d}, width: {w}, height: {h}, fps: {f}}}" for n, d, w, h, f in cams) + " }"


def robot_cli(key, port, rid, cams=None, prefix="robot", side=None):
    r = ROBOTS[key]
    a = [f"--{prefix}.type={r['follower']}", f"--{prefix}.port={port}", f"--{prefix}.id={rid}"] + r["robot_args"]
    if r.get("needs_side") and side:
        a.append(f"--{prefix}.side={side}")     # follower only: without it LeRobot keeps every joint within a few degrees
    if cams:
        a.append(f'--{prefix}.cameras="{_cam_arg(cams)}"')
    return a


# --------------------------------------------------------------------------- two reBot arms
# LeRobot 0.7.1: bi_rebot_b601_follower = two B601 followers, each with its own motor family (dm on the
# Damiao USB bridge, rs on a CAN link), driven by bi_rebot_102_leader (two reBot Arm 102 leaders on USB).
# Calibration files are per arm: <id>_left / <id>_right under rebot_b601_follower and rebot_102_leader.
def _family(port):
    return "rs" if port and not port.startswith("/dev/") else "dm"


def setup_bimanual(arms=None, robot_id=None, leader_id=None, cameras=None, task=None, episodes=20, dataset_name=None):
    arms = arms or {}
    for side, a in arms.items():
        if side not in ("left", "right") or not isinstance(a, dict):
            raise Refused("arms must look like {left: {port, motor, leader_port}, right: {...}}")
        for k in ("port", "leader_port"):
            if a.get(k) and not DEV.match(a[k]):
                raise Refused(f"{side} {k}: not a device path or CAN interface: {a[k]!r}")
        if a.get("motor") not in (None, "dm", "rs"):
            raise Refused(f"{side} motor must be dm (Damiao, USB bridge) or rs (RobStride, CAN)")
    for v in (robot_id, leader_id, dataset_name):
        if v and not NAME.match(v):
            raise Refused(f"names may use letters, digits, - _ . only: {v!r}")
    hw = hardware()
    hw.pop("image_png_base64", None)
    key = "rebot_bi"
    r = ROBOTS[key]
    steps, blocked = [], False
    links = hw["can_links"]
    motor = [p for p in hw["serial_ports"] if p["kind"] == "motor_serial"]
    damiao = [_port(p) for p in motor if "rebot_dm" in p["fits_robots"]]
    leaders = [_port(p) for p in motor if "rebot_dm" not in p["fits_robots"]]
    found = [c["interface"] for c in links] + damiao

    # followers: which arm is on which port
    fol = {s: (arms.get(s) or {}).get("port") for s in ("left", "right")}
    if not all(fol.values()):
        free = [p for p in found if p not in fol.values()]
        missing = [s for s in ("left", "right") if not fol[s]]
        if len(free) < len(missing):
            steps.append({"title": "Plug in both follower arms", "status": "todo", "command": None,
                          "why": f"found {len(found)} follower connection(s): " + (", ".join(found) or "none") +
                                 ". A RobStride (RS) arm shows up as a CAN link, a Damiao (DM) arm as a USB serial port.",
                          "how": "Connect each arm's adapter and power, bring CAN links up, then ask again."})
        else:
            steps.append({"title": "Tell me which follower is the left arm", "status": "todo", "command": None,
                          "why": "found " + ", ".join(free) + "; left and right cannot be told apart from the ports",
                          "how": "Say e.g. 'left is can4, right is /dev/ttyACM0' (left/right as seen from behind the robot)."})
        blocked = True
    for s in ("left", "right"):
        p = fol[s]
        if p and not p.startswith("/dev/"):
            link = next((c for c in links if c["interface"] == p), None)
            if not link:
                steps.append({"title": f"CAN link {p} for the {s} arm", "status": "todo", "command": None,
                              "why": f"{p} does not exist on this machine", "how": "Plug in its CAN adapter."})
                blocked = True
            elif not link["up"]:
                steps.append({"title": f"Bring the {s} arm's CAN link {p} up", "status": "todo",
                              "command": f"sudo ip link set {p} up type can bitrate 1000000",
                              "why": f"{p} is down. This needs sudo, so you run it (again after every replug)."})
                blocked = True
    motors = {s: ((arms.get(s) or {}).get("motor") or _family(fol[s])) for s in ("left", "right")}

    # leaders
    led = {s: (arms.get(s) or {}).get("leader_port") for s in ("left", "right")}
    if not all(led.values()):
        free = [p for p in leaders if p not in led.values()]
        missing = [s for s in ("left", "right") if not led[s]]
        if len(missing) == 1 and len(free) == 1:
            led[missing[0]] = free[0]
        elif len(free) < len(missing):
            steps.append({"title": "Plug in both leader arms", "status": "todo", "command": None,
                          "why": f"found {len(free)} leader board(s): " + (", ".join(free) or "none"),
                          "how": "Each reBot Arm 102 leader has its own USB cable."})
            blocked = True
        else:
            steps.append({"title": "Tell the two leaders apart", "status": "todo", "command": None,
                          "why": "two leader boards: " + ", ".join(free) + " (their USB serial strings can be identical)",
                          "how": "Unplug the LEFT leader's USB cable and ask me to look at the hardware again: the port that "
                                 "disappears (changes_since_last_look.ports_unplugged) is the left leader. Plug it back in."})
            blocked = True
    for p in motor:
        if _port(p) in list(fol.values()) + list(led.values()) or p["port"] in list(fol.values()) + list(led.values()):
            if not p["can_open"]:
                steps.insert(0, {"title": "Give yourself access to the arm ports", "status": "todo",
                                 "command": "sudo usermod -aG dialout $USER", "why": f"{p['port']} cannot be opened by this user",
                                 "how": "Run it, then log out and back in."})
                blocked = True
            if p["in_use_by"]:
                steps.insert(0, {"title": f"Free {p['port']}", "status": "todo", "command": None,
                                 "why": "another program has the port open: " + "; ".join(f"pid {h['pid']} {h['command'][:80]}" for h in p["in_use_by"]),
                                 "how": "Stop that program first (for example a teleop dashboard container)."})
                blocked = True

    # calibration: <id>_left / <id>_right
    cal = hw["calibration"]["files"]
    rid, lid = robot_id or "my_rebot_bi", leader_id or "my_rebot_bi_leader"
    have = {(f["class"], f["id"]) for f in cal}
    fol_ok = all(("rebot_b601_follower", f"{rid}_{s}") in have for s in ("left", "right"))
    led_ok = all(("rebot_102_leader", f"{lid}_{s}") in have for s in ("left", "right"))
    rob_cli = [f"--robot.type={r['follower']}", f"--robot.id={rid}"]
    tel_cli = [f"--teleop.type={r['leader']}", f"--teleop.id={lid}"]
    for s in ("left", "right"):
        rob_cli += [f"--robot.{s}_arm_config.port={fol[s] or '<' + s + ' follower port>'}", f"--robot.{s}_arm_config.motor_family={motors[s]}"]
        if motors[s] == "rs":
            rob_cli.append(f"--robot.{s}_arm_config.can_adapter=socketcan")
        tel_cli.append(f"--teleop.{s}_arm_config.port={led[s] or '<' + s + ' leader port>'}")
    steps.append({"title": "Calibrate both follower arms", "status": "done" if fol_ok else "todo",
                  "command": "lerobot-calibrate " + " ".join(rob_cli),
                  "why": f"calibrations '{rid}_left' and '{rid}_right' exist" if fol_ok else
                         f"one calibration per arm, saved as {rid}_left and {rid}_right; it walks you through each arm in turn",
                  "how": "Follow the prompts for the left arm, then the right."})
    steps.append({"title": "Calibrate both leader arms", "status": "done" if led_ok else "todo",
                  "command": "lerobot-calibrate " + " ".join(tel_cli),
                  "why": f"calibrations '{lid}_left' and '{lid}_right' exist" if led_ok else f"saved as {lid}_left and {lid}_right"})

    # cameras (top-level: shared by both arms)
    cams = []
    if cameras:
        for n, d in cameras.items():
            if not (NAME.match(n) and DEV.match(d)):
                raise Refused(f"camera {n!r}: {d!r} is not a camera device")
            cams.append((n, d, 640, 480, 30))
    else:
        ext = [c for c in hw["cameras"] if not c["built_in"]]
        for n, c in zip(["front", "left_wrist", "right_wrist"], ext):
            cams.append((n, c.get("stable_path") or c["device"], 640, 480, 30))
            if c["in_use_by"]:
                steps.append({"title": f"Free the camera {c['device']}", "status": "todo", "command": None,
                              "why": "another program has it open: " + "; ".join(f"pid {h['pid']} {h['command'][:80]}" for h in c["in_use_by"])})
    steps.append({"title": "Check the cameras", "status": "check" if cams else "todo", "command": None,
                  "why": ("named " + ", ".join(f"{n} = {d}" for n, d, *_ in cams) + ". Keep the names the same from recording to running a policy.")
                  if cams else "no external camera found; two-arm tasks need at least a scene camera"})
    name = dataset_name or f"rebot_bi_{re.sub(r'[^a-z0-9]+', '_', (task or 'task').lower()).strip('_')[:40]}"
    root = Path.home() / "lerobot-data" / name
    steps.append({"title": "First move: drive both followers with both leaders", "status": "todo",
                  "command": "lerobot-teleoperate " + " ".join(rob_cli + tel_cli) + " --display_data=false",
                  "why": "proves both pairs before recording",
                  "how": "Put BOTH leaders in the same pose as their followers first. Ask me to run it, or run it yourself."})
    steps.append({"title": "Record two-arm demonstrations", "status": "todo", "command": None,
                  "why": f"{int(episodes)} demonstrations into {root}, never uploaded", "how": "Ask me to record."})
    safety = ["Both arms move at once: clear the reach of BOTH and keep a hand near both power switches.",
              "When the program stops, a reBot arm may move to its zero pose before torque goes off: keep the space clear.",
              "Check that the LEFT leader drives the LEFT follower in the first move; if they are crossed, stop and swap the leader ports."]
    todo = [s for s in steps if s["status"] == "todo"]
    return {"robot": key, "robot_name": r["name"], "two_arm": True,
            "follower_port": "+".join(p or "?" for p in fol.values()) if all(fol.values()) else None,
            "leader_port": "+".join(p or "?" for p in led.values()) if all(led.values()) else None,
            "arms": {s: {"port": fol[s], "motor": motors[s], "leader_port": led[s]} for s in ("left", "right")},
            "follower_id": rid, "leader_id": lid, "cameras": {n: d for n, d, *_ in cams}, "dataset_folder": str(root),
            "robot_cli": rob_cli, "teleop_cli": tel_cli,
            "blocked": blocked, "next_step": todo[0]["title"] if todo else None,
            "steps": [{k: v for k, v in s.items() if v is not None} for s in steps], "safety": safety, "hardware": hw["summary"]}


def setup_robot(robot=None, follower_port=None, leader_port=None, robot_id=None, leader_id=None, cameras=None,
                task=None, episodes=20, dataset_name=None, new_arm=False, side=None, arms=None):
    if arms or (robot and robot_key(robot) == "rebot_bi"):
        return setup_bimanual(arms, robot_id, leader_id, cameras, task, episodes, dataset_name)
    if side not in (None, "left", "right"):
        raise Refused("side must be left or right")
    for v in (follower_port, leader_port):
        if v and not DEV.match(v):
            raise Refused(f"not a device path or CAN interface: {v!r}")
    for v in (robot_id, leader_id, dataset_name):
        if v and not NAME.match(v):
            raise Refused(f"names may use letters, digits, - _ . only: {v!r}")
    hw = hardware()
    hw.pop("image_png_base64", None)
    motor = [p for p in hw["serial_ports"] if p["kind"] == "motor_serial"]
    key = robot_key(robot)
    if robot and not key:
        bi = [k for k in ROBOT_DB["bimanual"] if robot.lower().replace(" ", "") in k]
        raise Refused(f"I do not have a setup for '{robot}'. Known: " + ", ".join(f"{k} ({r['name']})" for k, r in ROBOTS.items())
                      + ". Two-arm robots: " + "; ".join(f"{k} = {v}" for k, v in ROBOT_DB["bimanual"].items()) + (f" ({bi})" if bi else ""))
    if not key:
        fits = sorted({f for p in motor for f in p["fits_robots"] if f in ROBOTS})
        if fits and set(fits) <= {"so101", "so100"}:
            key, assumed = "so101", "A Feetech board fits the SO-100 and the SO-101; I assumed SO-101. Say if it is an SO-100."
        elif len(fits) == 1:
            key = fits[0]
        elif fits and set(fits) <= {"omx", "koch"}:
            # Dynamixel: an OMX follower's motors have ids 11-16, a Koch's 1-6. Ping them (reads only, nothing moves).
            free = [p for p in motor if p["can_open"] and not p["in_use_by"]]
            pr = run_py([str(ROOT / "tools" / "detect_hardware.py"), "--probe", "--robot", "omx_follower",
                         "--ports", *[p["port"] for p in free]], timeout=60) if free else {"serial_ports": []}
            roles = [(p.get("probe") or {}).get("role") for p in pr["serial_ports"]]
            if "follower" in roles or "leader" in roles:
                key, assumed = "omx", ("Found by pinging the motors (nothing moved): the ids 11-16 (follower) or 1-6 with the OMX leader's "
                                       "motors answered, so this is a ROBOTIS OMX.")
            elif any(p.get("product", "").startswith("OpenRB") for p in motor):
                key, assumed = "omx", "The boards are ROBOTIS OpenRB-150, which come with the OMX; I assumed OMX. Say if it is a Koch."
            else:
                key, assumed = "koch", "Dynamixel adapters and no OMX motor ids answered; I assumed a Koch arm. Say if it is something else."
        else:
            return {"need": "which robot this is",
                    "why": ("the adapter fits several robots: " + ", ".join(fits)) if fits else
                           ("only a CAN adapter was found; CAN robots: rebot_rs, openarm, yam" if hw["can_adapters"] or hw["can_links"] else "no robot adapter was found"),
                    "hardware": hw["summary"], "robots": {k: r["name"] for k, r in ROBOTS.items()}}
    r = ROBOTS[key]
    steps, safety = [], []
    blocked = False
    assumed = locals().get("assumed")

    # ports
    if r["port_kind"] == "can":
        links = hw["can_links"]
        link = next((c for c in links if c["interface"] == follower_port), links[0] if links else None)
        follower = follower_port or (link["interface"] if link else "can0")
        bring_up = f"sudo ip link set {follower} up type can bitrate {r.get('can_bitrate', 1000000)}" + (" dbitrate 5000000 fd on" if r.get("can_fd") else "")
        if not link:
            steps.append({"title": "Plug in the CAN adapter", "status": "todo", "command": None,
                          "why": "no CAN interface was found on this machine"})
            blocked = True
        elif not link["up"]:
            steps.append({"title": f"Bring the CAN link {follower} up", "status": "todo", "command": bring_up,
                          "why": f"{follower} is down. This needs sudo, so you run it.",
                          "note": "OpenArm uses CAN FD; a classic PCAN-USB cannot do FD, add --robot.use_can_fd=false then." if r.get("can_fd") else None})
        else:
            steps.append({"title": f"CAN link {follower}", "status": "done", "command": None,
                          "why": f"{follower} is up at {link.get('bitrate')} bit/s"})
        leader = leader_port
        if r["leader"] and not leader and r.get("leader_port_kind") == "can":
            others = [c for c in links if c["interface"] != follower]
            leader = others[0]["interface"] if len(others) == 1 else None
            if not leader:
                steps.append({"title": "Find the leader arm's CAN interface", "status": "todo", "command": None,
                              "why": ("no second CAN interface found; the leader has its own CAN adapter" if not others else
                                      f"several CAN interfaces: {', '.join(c['interface'] for c in others)}; say which is the leader"),
                              "how": "Plug in the leader's CAN adapter, or tell me its interface (e.g. can1)."})
                blocked = True
            elif not next(c for c in links if c["interface"] == leader)["up"]:
                steps.append({"title": f"Bring the leader's CAN link {leader} up", "status": "todo",
                              "command": bring_up.replace(f" {follower} ", f" {leader} "), "why": f"{leader} is down. This needs sudo, so you run it."})
                blocked = True
        elif r["leader"] and not leader:
            leader = _port(motor[0]) if len(motor) == 1 else None
            if not leader:
                steps.append({"title": "Plug in the leader arm", "status": "todo", "command": None,
                              "why": "no leader board found" if not motor else f"several boards found ({', '.join(_port(p) for p in motor)}): say which is the leader",
                              "how": "The leader is the arm you move by hand; it has its own USB cable."})
                blocked = True
    else:
        cands = [p for p in motor if key in p["fits_robots"]] or motor
        given = {follower_port, leader_port} - {None}
        rest = [p for p in cands if _port(p) not in given and p["port"] not in given]
        follower, leader = follower_port, leader_port
        own = [p for p in motor if key in p["fits_robots"]]
        other = [p for p in motor if key not in p["fits_robots"]]
        if key == "rebot_dm" and not follower and not leader and len(own) == 1 and len(other) == 1:
            follower, leader = _port(own[0]), _port(other[0])     # Damiao bridge = follower, servo board = leader
            rest = []
        if r.get("ids_tell_arms_apart") and not follower and not leader and len(rest) == 2 \
                and all(p["can_open"] and not p["in_use_by"] for p in rest):
            # Follower and leader motors have different ids: ping the follower's ids on both boards (reads only).
            pr = run_py([str(ROOT / "tools" / "detect_hardware.py"), "--probe", "--robot", r["follower"],
                         "--ports", *[p["port"] for p in rest]], timeout=60)
            ans = {p["port"]: (p.get("probe") or {}).get("answering", "") for p in pr["serial_ports"]}
            role = {p["port"]: (p.get("probe") or {}).get("role") for p in pr["serial_ports"]}
            full = [p for p in rest if role.get(p["port"]) == "follower" and ans.get(p["port"], "").split(" of ")[0] not in ("", "0")]
            if len(full) == 1:
                follower = _port(full[0])
                leader = _port(next(p for p in rest if p is not full[0]))
                steps.append({"title": "Tell the two arms apart", "status": "done", "command": None,
                              "why": f"found by pinging the motors (reads only, nothing moved): {r['ids_tell_arms_apart']}. "
                                     f"The follower's motors answered on {follower} ({ans[full[0]['port']]}); {leader} has none of them, so it is the leader."})
                rest = []
            elif not full:
                steps.append({"title": "Switch on the follower's power", "status": "todo", "command": None,
                              "why": f"two boards are plugged in, but no follower motor answered on either ({r['ids_tell_arms_apart']}). "
                                     "The follower's motors need their own power supply; USB alone powers only the leader.",
                              "how": "Plug in and switch on the follower's power adapter, then ask again."})
                blocked = True
                rest = []
        roles = _roles()
        if not follower and not leader and len(rest) == 2 and sorted(roles.get(_port(p), "") for p in rest) == ["follower", "leader"]:
            follower = next(_port(p) for p in rest if roles[_port(p)] == "follower")
            leader = next(_port(p) for p in rest if roles[_port(p)] == "leader")
            steps.append({"title": "Tell the two arms apart", "status": "done", "command": None,
                          "why": f"found when you moved the leader by hand (find_leader): follower {follower}, leader {leader}"})
            rest = []
        if not follower and r["leader"] and not leader and len(rest) == 2:
            steps.append({"title": "Tell the two arms apart", "status": "todo", "command": None,
                          "why": f"two {r['name']} boards are plugged in: {_port(rest[0])} and {_port(rest[1])}",
                          "how": "Easiest: ask me to find the leader (find_leader). You move ONLY the leader arm by hand while I watch "
                                 "which board's motors move (reads only, nothing moves by itself). Or unplug the LEADER's USB cable "
                                 "and tell me which port disappeared."})
            blocked = True
        elif not follower and len(rest) == 1 and (leader or not r["leader"]):
            follower = _port(rest[0])
        elif not follower and len(rest) == 1:
            steps.append({"title": "Plug in both arms", "status": "todo", "command": None,
                          "why": f"one board found ({_port(rest[0])}); the follower and the leader arm each have their own USB cable",
                          "how": "If you only have the follower, say so and I will plan without a leader."})
            blocked = True
        elif not follower and not rest:
            steps.append({"title": "Plug in the arm", "status": "todo", "command": None,
                          "why": "no motor board was found", "how": "Connect the arm's USB cable and its power supply, then ask again."})
            blocked = True
        if follower and r["leader"] and not leader:
            others = [p for p in rest if _port(p) != follower]
            leader = _port(others[0]) if len(others) == 1 else None
        for p in motor:
            if _port(p) in (follower, leader) or p["port"] in (follower, leader):
                if not p["can_open"]:
                    steps.insert(0, {"title": "Give yourself access to the arm's port", "status": "todo",
                                     "command": "sudo usermod -aG dialout $USER", "why": f"{p['port']} cannot be opened by this user",
                                     "how": "Run it, then log out and back in."})
                    blocked = True
                if p["in_use_by"]:
                    steps.insert(0, {"title": f"Free {p['port']}", "status": "todo", "command": None,
                                     "why": "another program has the port open: " + "; ".join(f"pid {h['pid']} {h['command'][:80]}" for h in p["in_use_by"]),
                                     "how": "Stop that program first (two programs on one motor bus send conflicting commands)."})
                    blocked = True
        steps.append({"title": "Switch on the arm's power supply", "status": "check", "command": None,
                      "why": "USB alone does not power the motors.",
                      "how": "To check that the motors answer, ask me to look at the hardware with a motor check (reads only, nothing moves)."})

    # ids and calibration
    cal = hw["calibration"]["files"]
    def bus_serial(port):
        m = re.search(r"_([0-9A-Za-z]{6,})-if\d+$", port or "")
        return m.group(1)[-8:].lower() if m else None
    other_cals = []
    def cal_for(cls, rid, port, role):
        files = [f for f in cal if f["class"] == cls]
        if rid:
            return next((f for f in files if f["id"] == rid), None), rid
        ser = bus_serial(port)
        if ser:
            # A calibration belongs to one physical arm. Name it after this arm's own USB board, so a new
            # arm never inherits another arm's calibration (that drove a new SO-101 into its stops).
            rid = f"{key}_{role}_{ser}"
            f = next((f for f in files if f["id"] == rid), None)
            if not f:
                other_cals.extend((role, x["id"]) for x in files)
            return f, rid
        if r["port_kind"] == "serial":
            return None, None            # this arm's board is not known yet: never guess a file from another arm
        if files:
            f = sorted(files, key=lambda f: f["saved"])[-1]
            return f, f["id"]
        return None, None
    fcal, rid = cal_for(r["calib"][0], robot_id, follower, "follower")
    rid = rid or f"my_{key}_follower"
    lid = None
    if r["leader"]:
        lcal, lid = cal_for(r["calib"][1], leader_id, leader, "leader")
        lid = lid or f"my_{key}_leader"
    fport = follower or "<follower port>"
    lport = leader or "<leader port>"

    if r["motor_setup"]:
        steps.append({"title": "Give each motor its id (new arm only)", "status": "todo" if new_arm else "skip unless new",
                      "command": f"lerobot-setup-motors --robot.type={r['follower']} --robot.port={fport}"
                                 + (f"  then  lerobot-setup-motors --teleop.type={r['leader']} --teleop.port={lport}" if r["leader"] else ""),
                      "why": "A newly assembled arm's motors all have the same id. It asks you to plug in one motor at a time."})
    if r.get("factory_calibrated"):
        steps.append({"title": "Calibration (factory, nothing to do)", "status": "done", "command": None,
                      "why": (f"the {r['name']} is calibrated at the factory. LeRobot writes the factory values itself (offset 0, range 0 to 4095 "
                              f"per motor) the first time it connects and saves them as '{rid}'" + (f" and '{lid}'" if r["leader"] else "") +
                              ("; that file already exists." if fcal else "; no file yet, that is fine.")),
                      "how": "Do not run lerobot-calibrate for this arm. If a joint moves the wrong way or the follower takes another shape "
                             "than the leader, a motor horn is fitted in the wrong position: ask for help on that symptom."})
    else:
      steps.append({"title": "Calibrate the follower arm", "status": "done" if fcal else "todo",
                  "command": "lerobot-calibrate " + " ".join(robot_cli(key, fport, rid, side=side)),
                  "why": (f"calibration '{rid}' exists for this arm's own board (saved {fcal['saved']}); redo it only if the arm was rebuilt or joints look offset" if fcal else
                          "maps each motor's raw position to joint angles; the arm is moved BY HAND, torque is off. "
                          + (f"Saved calibrations of other arms ({', '.join(sorted({i for ro, i in other_cals if ro == 'follower'})[:6])}) are NOT used: a calibration from another arm "
                             "makes the joints read wrong and the arm drives into its stops. If this IS one of those arms, tell me its id." if any(ro == 'follower' for ro, _ in other_cals) else "")),
                  "how": "Here in the chat: ask me to calibrate the follower (calibrate_arm); I start it and tell you each step, you move the arm "
                         "by hand. Or run the command in a terminal: middle of the range, Enter, every joint through its full range, Enter."})
    if r["leader"] and not r.get("factory_calibrated"):
        steps.append({"title": "Calibrate the leader arm", "status": "done" if lcal else "todo",
                      "command": f"lerobot-calibrate --teleop.type={r['leader']} --teleop.port={lport} --teleop.id={lid}" + "".join(" " + a for a in r["teleop_args"]),
                      "why": f"calibration '{lid}' exists (saved {lcal['saved']})" if lcal else "same as the follower, for the arm you move by hand",
                      "how": "Here in the chat: ask me to calibrate the leader (calibrate_arm), or run the command in a terminal."})

    # cameras
    cams = []
    if cameras:
        for n, d in cameras.items():
            if not (NAME.match(n) and DEV.match(d)):
                raise Refused(f"camera {n!r}: {d!r} is not a camera device")
            cams.append((n, d, 640, 480, 30))
    else:
        ext = [c for c in hw["cameras"] if not c["built_in"]]
        for n, c in zip(["front", "wrist", "side"], ext):
            cams.append((n, c.get("stable_path") or c["device"], 640, 480, 30))
            if c["in_use_by"]:
                steps.append({"title": f"Free the camera {c['device']}", "status": "todo", "command": None,
                              "why": "another program has it open: " + "; ".join(f"pid {h['pid']} {h['command'][:80]}" for h in c["in_use_by"]),
                              "how": "Stop that program before recording, or the camera gives no frames."})
    steps.append({"title": "Check the cameras", "status": "check" if cams else "todo", "command": None,
                  "why": ("named " + ", ".join(f"{n} = {d}" for n, d, *_ in cams) + ". Names are your choice, but keep them the same from recording to running a policy.")
                  if cams else "no external camera found; a policy learns much better with a scene camera (and a wrist camera)",
                  "how": "Ask me to show the cameras (takes one picture from each, the built-in webcam is skipped). Tell me if front and wrist are swapped."})

    if r.get("needs_side") and not side:
        steps.insert(0, {"title": "Say which side this arm is", "status": "todo", "command": None,
                         "why": f"LeRobot keeps every joint of the {r['name']} within a few degrees unless it knows the side (left or right)",
                         "how": "Tell me 'left arm' or 'right arm'."})
        blocked = True
    robot_args = robot_cli(key, fport, rid, cams, side=side)
    teleop_args = [f"--teleop.type={r['leader']}", f"--teleop.port={lport}", f"--teleop.id={lid}"] + r["teleop_args"] if r["leader"] else []
    cap = [f"--robot.max_relative_target={r['max_relative_target']}"] if r.get("max_relative_target") else []
    if r["leader"]:
        steps.append({"title": "First move: drive the follower with the leader", "status": "todo",
                      "command": "lerobot-teleoperate " + " ".join(robot_cli(key, fport, rid, side=side) + cap + teleop_args) + " --display_data=false",
                      "why": "proves the ports, calibration and power before any recording",
                      "how": (r.get("start_pose_note") or "Put the leader in the same pose as the follower BEFORE you start: the follower moves to the leader's pose at once.") + " Move slowly at first. Ctrl+C stops."})
    else:
        steps.append({"title": "First move", "status": "todo", "command": None,
                      "why": f"LeRobot 0.7.1 has no single-arm leader for the {r['name']}. Use its own controller or the two-arm setup ({', '.join(k for k in ROBOT_DB['bimanual'] if key in k)}).",
                      "how": None})
    name = dataset_name or f"{key}_{re.sub(r'[^a-z0-9]+', '_', (task or 'task').lower()).strip('_')[:40]}"
    root = Path.home() / "lerobot-data" / name
    if r["leader"]:
        steps.append({"title": "Record demonstrations", "status": "todo",
                      "command": "lerobot-record " + " ".join(robot_args + teleop_args) +
                                 f' --dataset.repo_id=local/{name} --dataset.root={root} --dataset.single_task="{task or "<describe the task in one sentence>"}"'
                                 f" --dataset.num_episodes={int(episodes)} --dataset.episode_time_s=30 --dataset.reset_time_s=15 --dataset.push_to_hub=false --display_data=false",
                      "why": f"{int(episodes)} demonstrations of one task is enough for a first test (the marker test used 20); LeRobot and ROBOTIS suggest at least 50 for a policy that works reliably. Saved on this machine only, never uploaded.",
                      "how": "Right arrow (or n) ends an episode early, Left arrow (or r) records it again, Esc (or q) stops. Vary the object's position a little between episodes."})
    steps.append({"title": "Check and train", "status": "todo", "command": None,
                  "why": "the agent does this part",
                  "how": f"Ask me: 'describe the robot in {root}' to check the recordings, then 'train a policy on it'."})
    steps.append({"title": "Run the trained policy on the arm", "status": "todo", "command": None,
                  "why": "the real test: count successes out of 10 tries", "how": "Ask me for the deploy command when training is done."})
    safety = ["The agent moves the arm only through robot_run, after you type the one-time code it shows; you can also run every command above yourself. Watch the arm either way.",
              "Clear the arm's reach and keep a hand near the power switch the first time it moves.",
              "When a LeRobot program stops, it switches the motors' torque off and the arm goes limp: hold it or let it rest on the table first."]
    if cap:
        safety.append(f"--robot.max_relative_target={r['max_relative_target']} limits how far a joint may jump in one step; remove it once you trust the setup.")
    todo = [s for s in steps if s["status"] in ("todo",)]
    return {"robot": key, "robot_name": r["name"], **({"assumed": assumed} if assumed else {}), "follower_port": follower, "leader_port": leader if r["leader"] else None,
            "follower_id": rid, "leader_id": lid, "side": side, "cameras": {n: d for n, d, *_ in cams}, "dataset_folder": str(root),
            "blocked": blocked, "next_step": todo[0]["title"] if todo else None,
            "steps": [{k: v for k, v in s.items() if v is not None} for s in steps], "safety": safety,
            "hardware": hw["summary"]}


# --------------------------------------------------------------------------- robot jobs
# The agent moves the real arm only through robot_run, and only in two calls: the first returns the
# exact command, what will move and a one-time code; the arm starts only when the same request comes
# back with that code (the skill asks the user first). One job at a time, a time limit on every job,
# stop_job ends it gracefully (SIGINT: LeRobot finishes the dataset and switches torque off).
ROBOT_JOBS = RUNS / "robot"
# --------------------------------------------------------------------------- simulation check
SIM_MODELS = json.loads((ROOT / "server" / "sim_models.json").read_text())


def sim_check(run=None, dataset=None, episode=None, robot=None, side=None):
    """Replay a policy's actions (or a recorded episode) in simulation and check it is safe to run on the arm."""
    if run or not dataset:
        run = run or latest_run()
        if not run:
            raise Refused("no trained policy yet; or give a dataset to check a recording")
        d = run_dir(run)
        j = json.loads((d / "job.json").read_text())
        acts = d / "policy_actions.npz"
        if not acts.exists():
            raise Refused(f"run {run} has no saved policy actions yet: evaluate it first (evaluate_policy), then check it here")
        dataset = j["dataset"]
        robot = robot or j["robot"].get("robot_type")
    if not safe(dataset):
        raise Refused(f"not a dataset id or a dataset folder in your home: {dataset}")
    key = robot_key(robot) if robot else None
    if not key:
        raise Refused(f"say which robot this is for (robot): {robot or 'unknown'}")
    two_arm = (describe(dataset).get("robot") or {}).get("arms", 1) > 1
    if two_arm and ROBOTS[key].get("sim_arm_model"):
        return _sim_check_two_arm(run, dataset, episode, key)
    if key not in SIM_MODELS:
        raise Refused(f"no simulation model for {ROBOTS[key]['name']} yet (models: {', '.join(k for k in SIM_MODELS if not k.startswith('_'))})")
    if side and side not in ("left", "right"):
        raise Refused("side must be left or right")
    if two_arm:
        raise Refused(f"two-arm datasets are checked in simulation only for two reBot arms so far, not {ROBOTS[key]['name']}")
    stamp = time.strftime("%m%d_%H%M%S")
    png = (run_dir(run) if run else RUNS / "inspect") / f"sim_{stamp}.png"
    png.parent.mkdir(parents=True, exist_ok=True)
    args = ["tools/sim_check.py", "--robot", key, "--dataset", str(dataset), "--plot", str(png)]
    if run:
        args += ["--actions", str(run_dir(run) / "policy_actions.npz")]
    elif episode is not None:
        args += ["--episode", str(int(episode))]
    if side:
        args += ["--side", side]
    out = run_py(args, 900)
    if run and "verdict" in out:
        (run_dir(run) / "sim_check.json").write_text(json.dumps({**out, "checked": time.time(), "side": side}, indent=1))
        out["run"] = run
    if png.exists():
        out["image_png_base64"] = img64(png)
    return out


def _sim_check_two_arm(run, dataset, episode, key):
    """Check each arm of a two-arm motion on its own arm model; the worse verdict counts."""
    model = ROBOTS[key]["sim_arm_model"]
    stamp = time.strftime("%m%d_%H%M%S")
    folder = run_dir(run) if run else RUNS / "inspect"
    folder.mkdir(parents=True, exist_ok=True)
    per, checks, pics = {}, [], []
    for arm in ("left", "right"):
        png = folder / f"sim_{stamp}_{arm}.png"
        args = ["tools/sim_check.py", "--robot", model, "--dataset", str(dataset), "--plot", str(png), "--arm", arm]
        if run:
            args += ["--actions", str(run_dir(run) / "policy_actions.npz")]
        elif episode is not None:
            args += ["--episode", str(int(episode))]
        out = run_py(args, 900)
        if "error" in out:
            raise Refused(f"{arm} arm: {out['error']}")
        per[arm] = out
        checks += [{**c, "check": f"{arm} arm: {c['check']}"} for c in out.get("checks", [])]
        if png.exists():
            pics.append(png)
    order = {"PASS": 0, "WARN": 1, "FAIL": 2}
    verdict = max((per[a].get("verdict", "FAIL") for a in per), key=lambda v: order.get(v, 2))
    res = {"verdict": verdict, "robot": ROBOTS[key]["name"], "checked_as": f"each arm on the {model} model", "checks": checks,
           "per_arm": {a: {k: v for k, v in o.items() if k != "checks"} for a, o in per.items()}}
    if run:
        (run_dir(run) / "sim_check.json").write_text(json.dumps({**res, "checked": time.time(), "side": None}, indent=1))
        res["run"] = run
    if pics:
        res["image_png_base64"] = img64(pics[0])
        res["pictures"] = [str(p) for p in pics]
    return res


ROBOT_ACTIONS = ("teleoperate", "record", "run_policy")
_pending = {}          # code -> (request hash, expiry)
_wrong = {}            # request hash -> wrong codes tried


def _screen_env():
    """Environment that reaches the desktop of the user running this server (the Perplexity app's screen)."""
    uid = os.getuid()
    env = {**os.environ, "DBUS_SESSION_BUS_ADDRESS": os.environ.get("DBUS_SESSION_BUS_ADDRESS") or f"unix:path=/run/user/{uid}/bus",
           "XDG_RUNTIME_DIR": os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{uid}"}
    if not env.get("DISPLAY"):
        env["DISPLAY"] = os.environ.get("ET_DISPLAY") or next(
            (":" + p.name[1:] for p in sorted(Path("/tmp/.X11-unix").glob("X*"), reverse=True)), ":0")
    if not env.get("WAYLAND_DISPLAY") and Path(f"/run/user/{uid}/wayland-0").exists():
        env["WAYLAND_DISPLAY"] = "wayland-0"
    return env


def _show_code(code, title, moves):
    """Show the confirm code on this computer's screen only, so the chat model never sees it before the user types it.
    Returns False when no screen could be reached (then the code goes into the chat, as before)."""
    if os.environ.get("ET_CODE_IN_CHAT") == "1":
        return False
    env = _screen_env()
    body = f"{moves}\n\nTo start, type in the chat:   go {code}\n\nThe code works once, for 5 minutes. Say 'no' to cancel."
    shown = False
    try:
        shown = subprocess.run(["notify-send", "-u", "critical", "-a", "Embodied Perplexity Agent", "-t", "300000",
                                f"Arm will move: {title}", body], env=env, capture_output=True, timeout=10).returncode == 0
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        subprocess.Popen(["zenity", "--info", "--title", "Embodied Perplexity Agent: confirm code", "--width", "420", "--timeout", "300",
                          "--text", f"<b>{_html.escape(title, quote=False)}</b>\n\n{_html.escape(body, quote=False)}\n\n<span size='xx-large'><b>go {code}</b></span>"],
                         env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        shown = True
    except OSError:
        pass
    return shown


def _blockers(plan, need_leader):
    out = []
    for s in plan["steps"]:
        t = s["title"]
        if s["status"] != "todo":
            continue
        if t.startswith(("Free ", "Give yourself", "Plug in", "Tell the two", "Tell me which", "CAN link", "Bring the", "Find the leader", "Say which side", "Calibrate the follower")) \
                or t.startswith("Calibrate both follower") \
                or (need_leader and t.startswith(("Calibrate the leader", "Calibrate both leader"))):
            out.append({k: s[k] for k in ("title", "why", "how", "command") if s.get(k)})
    return out


def _policy_inputs(run):
    d = run_dir(run)
    j = json.loads((d / "job.json").read_text())
    ck = d / "out" / "checkpoints" / "last" / "pretrained_model"
    if not ck.exists():
        raise Refused(f"run {run} has no finished checkpoint yet; see training_status")
    return j, ck


def robot_run(action, confirm_code=None, robot=None, follower_port=None, leader_port=None, robot_id=None, leader_id=None,
              cameras=None, task=None, episodes=None, episode_seconds=None, reset_seconds=None, seconds=None,
              dataset_name=None, run=None, side=None, arms=None):
    if action not in ROBOT_ACTIONS:
        raise Refused(f"action must be one of {', '.join(ROBOT_ACTIONS)}")
    job = None
    if action == "run_policy":
        run = run or latest_run()
        if not run:
            raise Refused("no trained policy yet: train one first")
        job, ck = _policy_inputs(run)
        robot = robot or job["robot"].get("robot_type")
        task = task or (job.get("tasks") or [None])[0]
    need_leader = action in ("teleoperate", "record")
    plan = setup_robot(robot, follower_port, leader_port, robot_id, leader_id, cameras, task, episodes or 20, dataset_name, False, side, arms)
    if "need" in plan:
        return {"started": False, "need": plan["need"], "why": plan["why"], "robots": plan["robots"], "hardware": plan["hardware"]}
    key = plan["robot"]
    r = ROBOTS[key]
    if need_leader and not r["leader"]:
        raise Refused(f"LeRobot 0.7.1 has no single-arm leader for the {r['name']}, so the agent cannot {action} it with a leader arm")
    do_first = _blockers(plan, need_leader)
    if not plan["follower_port"]:
        do_first.append({"title": "Find the follower port", "why": "no follower port could be worked out; see setup_robot"})
    if need_leader and not plan["leader_port"]:
        do_first.append({"title": "Find the leader port", "why": "no leader port could be worked out; see setup_robot"})
    if action == "run_policy":
        scf = run_dir(run) / "sim_check.json"
        sc = json.loads(scf.read_text()) if scf.exists() else None
        if not sc:
            do_first.append({"title": "Check the policy in simulation", "why": f"run {run} has not been checked in simulation",
                             "how": "Ask to evaluate the policy (evaluate_policy) and then to check it in simulation (sim_check)."})
        elif sc.get("verdict") == "FAIL":
            bad = "; ".join(f"{c['check']}: {c['detail']}" for c in sc["checks"] if c["result"] == "fail")
            do_first.append({"title": "The simulation check FAILED for this policy", "why": bad,
                             "how": "Do not run it on the arm. Record more or better demonstrations and train again, or ask robot_help."})
    if do_first:
        return {"started": False, "robot": key, "do_first": do_first,
                "note": "These need you (by hand or with sudo). Tell me when they are done and I will check again."}

    cams = [(n, d, 640, 480, 30) for n, d in plan["cameras"].items()]
    if action != "teleoperate" and not cams:
        return {"started": False, "robot": key, "do_first": [{"title": "Plug in a camera",
                "why": "recording and policies need at least one external camera (a scene camera, ideally also a wrist camera)"}]}
    if job is not None:
        want = [c["name"] for c in job["robot"]["cameras"]]
        if sorted(want) != sorted(plan["cameras"]):
            return {"started": False, "robot": key, "do_first": [{"title": "Name the cameras like the recordings",
                    "why": f"the policy was trained with cameras {want}; plugged in and named now: {plan['cameras'] or 'none'}",
                    "how": "Ask to see the cameras, then call again with cameras = {name: device} using the names the policy expects."}]}
    cap = [f"--robot.max_relative_target={r['max_relative_target']}"] if r.get("max_relative_target") else []
    if task and (len(task) > 200 or re.search(r"[\x00-\x1f`$\\]", task)):
        raise Refused("the task must be one plain sentence (no line breaks, backticks, $ or backslashes), at most 200 characters")
    if plan.get("two_arm"):
        cap = []
        rob = list(plan["robot_cli"])
    else:
        rob = robot_cli(key, plan["follower_port"], plan["follower_id"], side=side) + cap
    if cams and action != "teleoperate":
        rob.append("--robot.cameras=" + _cam_arg(cams))
    tele = ([] if not need_leader else list(plan["teleop_cli"]) if plan.get("two_arm") else
            [f"--teleop.type={r['leader']}", f"--teleop.port={plan['leader_port']}", f"--teleop.id={plan['leader_id']}"] + r["teleop_args"])
    stamp = time.strftime("%m%d_%H%M%S")

    if action == "teleoperate":
        secs = int(seconds or 60)
        if not 5 <= secs <= 600:
            raise Refused("seconds must be between 5 and 600")
        cmd = ["lerobot-teleoperate", *rob, *tele, "--display_data=false", f"--teleop_time_s={secs}"]
        moves = f"The follower arm copies the leader arm for {secs} s. Its first move goes straight to the leader's pose."
        name = f"teleop_{key}_{stamp}"
        out = {}
    elif action == "record":
        if not task:
            raise Refused("say the task in one sentence (it is stored with every episode and used by VLAs)")
        n = int(episodes or 20)
        es, rs = int(episode_seconds or 30), int(reset_seconds or 15)
        if not (1 <= n <= 100 and 5 <= es <= 300 and 0 <= rs <= 120):
            raise Refused("episodes 1-100, episode_seconds 5-300, reset_seconds 0-120")
        root = Path(plan["dataset_folder"])
        resume = (root / "meta" / "info.json").exists()
        if root.exists() and not resume:
            raise Refused(f"{root} exists but is not a dataset; choose another dataset_name")
        cmd = ["lerobot-record", *rob, *tele, f"--dataset.repo_id=local/{root.name}", f"--dataset.root={root}",
               f"--dataset.single_task={task}", f"--dataset.num_episodes={n}", f"--dataset.episode_time_s={es}",
               f"--dataset.reset_time_s={rs}", "--dataset.push_to_hub=false", "--display_data=false", "--play_sounds=false"] \
              + (["--resume=true"] if resume else [])
        moves = (f"You drive the follower with the leader for {n} episodes of {es} s, with {rs} s between them to put the "
                 f"scene back. Saved to {root}" + (" (adding to the episodes already there)" if resume else "") + ", never uploaded.")
        name = f"record_{root.name}_{stamp}"
        out = {"dataset_folder": str(root), "episodes": n, "episode_seconds": es, "reset_seconds": rs}
    else:
        secs = int(seconds or 30)
        if not 5 <= secs <= 300:
            raise Refused("seconds must be between 5 and 300")
        tc = run_dir(run) / "out" / "checkpoints" / "last" / "pretrained_model" / "train_config.json"
        rename = (json.loads(tc.read_text()).get("rename_map") if tc.exists() else None) or job.get("camera_names_for_policy")
        cmd = ["lerobot-rollout", "--strategy.type=base", f"--policy.path={ck}", *rob, f"--task={task}",
               f"--duration={secs}", "--display_data=false", "--play_sounds=false", "--return_to_initial_position=true"] \
              + ([f"--rename_map={json.dumps(rename)}"] if rename else [])
        moves = (f"The trained policy ({run}, {job['policy']}) drives the arm BY ITSELF for {secs} s on the task "
                 f"'{task}', then the arm returns to where it started.")
        name = f"policy_{key}_{stamp}"
        out = {"run": run, "policy": job["policy"]}

    shown = " ".join(q(c) for c in cmd)
    h = hashlib.sha256(json.dumps([action, key, plan["follower_port"], plan["leader_port"], sorted(plan["cameras"].items()),
                                   task, episodes, episode_seconds, reset_seconds, seconds, dataset_name, run, side, plan.get("arms")]).encode()).hexdigest()
    now = time.time()
    for c in [c for c, (_, exp) in _pending.items() if exp < now]:
        _pending.pop(c, None)
    safety = ["Clear the arm's reach: no people, cables or loose objects in its way.",
              "Keep a hand near the arm's power switch. stop_job (or 'stop') ends the job at once.",
              "When the job ends, torque goes off and the arm goes limp unless it returns to its start pose: let it rest on the table."]
    if action != "run_policy":
        safety.insert(0, "Put the leader arm in the SAME pose as the follower before starting.")
    else:
        safety.insert(0, "A policy can make unexpected moves. Watch the first seconds closely.")
    if cap:
        safety.append(f"{cap[0]} limits how far a joint may jump in one step.")
    open_codes = [c for c, (hh, _) in _pending.items() if hh == h]
    if confirm_code and open_codes and confirm_code not in open_codes:
        _wrong[h] = _wrong.get(h, 0) + 1
        if _wrong[h] >= 3:
            for c in open_codes:
                _pending.pop(c, None)
            _wrong.pop(h, None)
            raise Refused("three wrong confirm codes: this request is cancelled. Ask for it again to get a new code.")
        return {"started": False, "needs_confirmation": True, "wrong_code": True,
                "ask_user": "That code is not the one on the screen. Ask the user to read the code from the notification "
                            "on this computer's screen and type it ('go ' and the 4 digits). Never guess or invent a code."}
    if not confirm_code or _pending.get(confirm_code, ("", 0))[0] != h:
        code = f"{int.from_bytes(os.urandom(2), 'big') % 9000 + 1000}"
        _pending[code] = (h, now + 300)
        on_screen = _show_code(code, f"{action.replace('_', ' ')} on the {r['name']}", moves)
        res = {"started": False, "needs_confirmation": True, "action": action, "robot": r["name"],
               "follower_port": plan["follower_port"], "leader_port": plan["leader_port"] if need_leader else None,
               "cameras": plan["cameras"], "what_will_move": moves, "command": shown, "safety": safety, **out}
        if on_screen:
            res["code_shown_on_screen"] = True
            res["ask_user"] = ("The arm will move. A 4-digit confirm code is now shown on this computer's screen (a notification "
                               "and a small window). You do NOT know the code: tell the user what will move, the safety points, and "
                               "ask them to type 'go' followed by the code from the screen, or 'no'. Never guess or invent a code, "
                               "and never call robot_run with a code the user did not type.")
        else:
            res["confirm_code"] = code
            res["ask_user"] = f"The arm will move. Reply 'go {code}' to start, or 'no'. The code works once, for 5 minutes, for exactly this request."
        return res
    _wrong.pop(h, None)
    _pending.pop(confirm_code, None)
    d = ROBOT_JOBS / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "session.json").write_text(json.dumps({"name": name, "action": action, "robot": key, "command": shown, **out,
                                                "task": task, "created": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1))
    lines = [f"export PATH={q(str(PY.parent))}:$PATH", f"echo 'ROBOT: {action} starting'", shown, "echo EXIT_CODE=$?"]
    start(f"robot/{name}", f"robot:{action}", "\n".join(lines) + "\n")
    return {"started": name, "action": action, "robot": r["name"], "what_will_move": moves, **out,
            "next": "robot_status shows what is happening; stop_job stops it"}


def robot_status(name=None):
    if name:
        if not NAME.match(name) or not (ROBOT_JOBS / name / "session.json").exists():
            raise Refused(f"no robot job called {name}")
        d = ROBOT_JOBS / name
    else:
        ss = sorted(ROBOT_JOBS.glob("*/session.json"), key=lambda p: p.stat().st_mtime)
        if not ss:
            return {"note": "no robot job has run yet"}
        d = ss[-1].parent
    s = json.loads((d / "session.json").read_text())
    if s["action"] == "calibrate":
        return _cal_report(d.name)
    log = (d / "train.log").read_text(errors="replace") if (d / "train.log").exists() else ""
    live = running() and _job["run"] == f"robot/{d.name}"
    m = re.search(r"EXIT_CODE=(\d+)", log)
    state = "running" if live else ("finished" if m and m.group(1) == "0" else "failed" if m else "stopped")
    out = {"name": d.name, "action": s["action"], "robot": s["robot"], "state": state,
           "minutes": round((time.time() - _job["started"]) / 60, 1) if live else None}
    if s["action"] == "record":
        eps = re.findall(r"Recording episode (\d+)", log)
        out["episode_now"] = int(eps[-1]) + 1 if eps and live else None
        out["episodes_planned"] = s.get("episodes")
        info = Path(s["dataset_folder"]) / "meta" / "info.json"
        if info.exists():
            out["episodes_saved"] = json.loads(info.read_text()).get("total_episodes")
        out["resetting"] = bool(live and log.rfind("Reset the environment") > log.rfind("Recording episode"))
        out["dataset_folder"] = s["dataset_folder"]
        if state != "running":
            out["next"] = f"describe_robot with {s['dataset_folder']} checks the recordings, then train_policy"
    if state in ("failed", "stopped") or (state == "running" and "Traceback" in log):
        tail = [l for l in log.splitlines() if l.strip()][-12:]
        err = next((l for l in reversed(tail) if re.search(r"Error|error|Exception|denied|No such|not found|Timeout", l)), None)
        out["error"] = err
        out["log_tail"] = tail
        if err:
            out["help"] = help_notes(err)[:2]
        if "CALIBRATION MISMATCH" in log:
            # LeRobot refused a calibration file that does not match this arm (nothing was written to the motors).
            args = re.findall(r"'(--(?:robot|teleop)\.(?:type|port|id|side)=[^']*)'", s.get("command", ""))
            rob = [a for a in args if a.startswith("--robot.")]
            tel = [a for a in args if a.startswith("--teleop.")]
            which = "teleop" if re.search(r"CALIBRATION MISMATCH[^\n]*(leader|teleop)", log, re.I) else "robot"
            out["do_first"] = [{"title": "Calibrate this arm", "status": "todo",
                                "why": "the saved calibration does not match this arm (it belongs to another arm or the arm was rebuilt). "
                                       "Running with it makes the joints read wrong and the arm drives into its stops. Nothing was written to the motors.",
                                "how": "Run this in a terminal and follow its prompts (move the arm by hand), then ask again.",
                                "command": "lerobot-calibrate " + " ".join(tel if which == "teleop" and tel else rob)}]
        elif re.search(r"Failed to (sync read|disable torque).*(timed out|I/O error)", log) and log.count("Teleop loop") < 300:
            out["warning"] = ("the motors stopped answering soon after the start. If the arm moved hard against its stops first, its calibration "
                              "may be wrong for this arm: switch off its power, check it by hand, and recalibrate before trying again.")
    return out


# --------------------------------------------------------------------------- arms told apart by hand, calibration in the chat
ARM_ROLES = RUNS / "arm_roles.json"
_cal = {}


def _roles():
    try:
        return json.loads(ARM_ROLES.read_text())
    except Exception:
        return {}


def find_leader(robot=None, seconds=10):
    """The user moves ONLY the leader arm by hand; the board whose motors move is the leader. Reads only."""
    if running():
        raise Refused(f"busy with {_job['kind']} '{_job['run']}': wait, or stop_job first")
    plan = setup_robot(robot)
    if "need" in plan:
        return {"found": False, "need": plan["need"], "why": plan["why"]}
    key = plan["robot"]
    r = ROBOTS[key]
    if r["port_kind"] != "serial" or not r["leader"]:
        raise Refused(f"find_leader works for a follower and a leader arm on USB serial boards; the {r['name']} is told apart another way (see setup_robot)")
    ports = [p for p in hardware(False)["serial_ports"] if p["kind"] == "motor_serial" and key in p["fits_robots"]]
    if len(ports) != 2:
        return {"found": False, "why": f"{len(ports)} {r['name']} boards are plugged in; find_leader needs exactly two (the follower and the leader)"}
    busy = [p["port"] for p in ports if p["in_use_by"] or not p["can_open"]]
    if busy:
        return {"found": False, "why": f"cannot open {', '.join(busy)} (another program has it open, or no permission)"}
    secs = int(min(max(seconds or 10, 4), 20))
    pr = run_py([str(ROOT / "tools" / "detect_hardware.py"), "--watch", str(secs), "--robot", r["follower"],
                 "--ports", *[p["port"] for p in ports]], timeout=secs + 90)
    w = pr.get("watch") or {}
    tot = {p["port"]: (w.get(p["port"]) or {}).get("total_moved", 0) for p in ports}
    moved = {_port(p): (w.get(p["port"]) or {}).get("moved_ticks") for p in ports}
    hi, lo = sorted(ports, key=lambda p: -tot[p["port"]])
    if tot[hi["port"]] < 150:
        return {"found": False, "moved_ticks": moved,
                "ask_user": "No arm moved enough while I watched. Ask the user to keep moving ONLY the leader arm (the one moved by hand) "
                            "slowly, several joints, and call find_leader again while they move it."}
    if tot[lo["port"]] > 0.25 * tot[hi["port"]]:
        return {"found": False, "moved_ticks": moved,
                "ask_user": "Both arms moved. Ask the user to leave the follower alone and move ONLY the leader arm, then call find_leader again."}
    roles = _roles()
    roles.update({_port(hi): "leader", _port(lo): "follower"})
    ARM_ROLES.parent.mkdir(parents=True, exist_ok=True)
    ARM_ROLES.write_text(json.dumps(roles, indent=1))
    return {"found": True, "leader_port": _port(hi), "follower_port": _port(lo), "moved_ticks": moved,
            "note": "Remembered for these two boards (by their USB serial numbers). Nothing was moved or written to the motors.",
            "next": "setup_robot again: it now knows which arm is which"}


def _log_text(d, tail=None):
    f = d / "train.log"
    if not f.exists():
        return ""
    with open(f, "rb") as fh:
        if tail:
            fh.seek(0, 2)
            fh.seek(max(0, fh.tell() - tail))
        return fh.read().decode(errors="replace")


def _cal_report(name):
    d = ROBOT_JOBS / name
    s = json.loads((d / "session.json").read_text())
    log = _log_text(d)
    live = running() and _job["run"] == f"robot/{name}"
    saved = re.search(r"Calibration saved to (\S+)", log)
    phase = ("done" if saved else "ranges" if "Recording positions" in log else
             "middle" if "Move the joints to the middle" in log else "starting")
    if not live and phase != "done":
        phase = "stopped" if "KeyboardInterrupt" in log or "EXIT_CODE" not in log else "failed"
    out = {"name": name, "arm": s["arm"], "robot": s["robot"], "calibration_id": s["id"], "port": s["port"], "phase": phase}
    who = "follower arm" if s["arm"] == "follower" else "leader arm (the one you move by hand)"
    if phase == "middle":
        out["tell_user"] = (f"Calibrating the {who}. Its torque is off, so it moves freely by hand. Put EVERY joint in the middle of its "
                            "range (halfway between its two end stops; LeRobot's picture: huggingface.co/docs/lerobot/so101#calibration), "
                            "hold it there and say 'ready'.")
        out["next"] = "when the user says ready: calibrate_arm with step next"
    elif phase == "ranges":
        rows = {}
        for m in re.finditer(r"(?m)^(\w+)\s+\|\s+(-?\d+)\s+\|\s+(-?\d+)\s+\|\s+(-?\d+)\s*$", _log_text(d, 6000)):
            if m.group(1) != "NAME":
                rows[m.group(1)] = int(m.group(4)) - int(m.group(2))
        out["range_so_far_ticks"] = rows
        out["too_small"] = [j for j, v in rows.items() if v < CAL_MIN_TICKS]
        out["tell_user"] = (f"Now move each joint of the {who} slowly from one end stop to the other, one joint at a time"
                            + (f" ({', '.join(rows)})" if rows else "") + ". The wrist roll is not needed: it turns fully. Say 'done' when every joint went end to end."
                            + (f" Not far enough yet: {', '.join(out['too_small'])}." if out["too_small"] else ""))
        out["next"] = "when the user says done: calibrate_arm with step next (it refuses while a joint has hardly moved)"
    elif phase == "done":
        out["saved_to"] = saved.group(1)
        if s.get("backups"):
            out["old_calibration_kept_as"] = [b for _, b in s["backups"]]
        out["tell_user"] = f"The {who} is calibrated and saved as '{s['id']}'. It belongs to this arm's own board."
        out["next"] = "setup_robot to see the next step (calibrate the other arm, then the first move)"
    elif phase in ("failed", "stopped"):
        for orig, b in s.get("backups") or []:
            if not Path(orig).exists() and Path(b).exists():
                Path(b).rename(orig)          # the old calibration is back
        tail = [l for l in log.splitlines() if l.strip() and "|" not in l][-8:]
        out["log_tail"] = tail
        out["tell_user"] = "The calibration did not finish; nothing new was saved. Ask again to start over."
    return out


CAL_MIN_TICKS = 700      # about 60 degrees on a 4096-tick encoder: less means the joint was hardly moved


def calibrate_arm(arm="follower", step="start", robot=None, follower_port=None, leader_port=None, force=False, side=None):
    """Runs lerobot-calibrate as a job and answers its Enter prompts when the user says so. The arm's torque is off the
    whole time: nothing moves by itself; the user moves it by hand."""
    if arm not in ("follower", "leader"):
        raise Refused("arm must be follower or leader")
    cur = _cal.get("name") if running() and _job["run"] == f"robot/{_cal.get('name')}" else None
    if step in ("status", "next"):
        if not cur:
            if _cal.get("name") and (ROBOT_JOBS / _cal["name"] / "session.json").exists():
                return _cal_report(_cal["name"])
            raise Refused("no calibration is running: call calibrate_arm with step start")
        rep = _cal_report(cur)
        if step == "status":
            return rep
        if rep["phase"] == "ranges" and rep.get("too_small") and not force:
            return {**rep, "sent": False,
                    "ask_user": f"These joints have hardly moved yet: {', '.join(rep['too_small'])}. Ask the user to move each of them "
                                "from one end stop to the other, then call step next again."}
        if rep["phase"] not in ("middle", "ranges"):
            return rep
        want = "Recording positions" if rep["phase"] == "middle" else "Calibration saved to"
        _job["proc"].stdin.write(b"\n")
        _job["proc"].stdin.flush()
        for _ in range(40):
            time.sleep(0.5)
            if want in _log_text(ROBOT_JOBS / cur) or not running():
                break
        return _cal_report(cur)
    if step != "start":
        raise Refused("step must be start, next or status")
    if running():
        raise Refused(f"busy with {_job['kind']} '{_job['run']}': wait, or stop_job first")
    plan = setup_robot(robot, follower_port, leader_port, side=side)
    if "need" in plan:
        return {"started": False, "need": plan["need"], "why": plan["why"]}
    key = plan["robot"]
    r = ROBOTS[key]
    if r.get("factory_calibrated"):
        return {"started": False, "note": f"the {r['name']} is calibrated at the factory: there is nothing to calibrate"}
    if r["port_kind"] != "serial" or plan.get("two_arm"):
        raise Refused(f"calibration in the chat works for arms on a USB serial board (SO-100/101, Koch); for the {r['name']} run the command from setup_robot")
    if arm == "leader" and not r["leader"]:
        raise Refused(f"the {r['name']} has no leader arm in LeRobot 0.7.1")
    port = plan["follower_port"] if arm == "follower" else plan["leader_port"]
    rid = plan["follower_id"] if arm == "follower" else plan["leader_id"]
    if not port or not str(port).startswith("/dev/") or not rid:
        return {"started": False, "do_first": [s for s in plan["steps"] if s["status"] == "todo"][:2],
                "note": "I must know which board is the " + arm + " first."}
    if arm == "follower":
        args = robot_cli(key, port, rid, side=side)
    else:
        args = [f"--teleop.type={r['leader']}", f"--teleop.port={port}", f"--teleop.id={rid}"] + r["teleop_args"]
    cmd = ["lerobot-calibrate", *args]
    shown = " ".join(q(c) for c in cmd)
    name = f"calibrate_{arm}_{key}_{time.strftime('%m%d_%H%M%S')}"
    # An old file of this id is set aside (LeRobot would otherwise ask on a terminal); it comes back if this one is not finished.
    cal_base = Path(os.environ.get("HF_LEROBOT_CALIBRATION", Path.home() / ".cache/huggingface/lerobot/calibration")).expanduser()
    kind = "robots" if arm == "follower" else "teleoperators"
    backups = []
    for f in cal_base.glob(f"{kind}/*/{rid}.json"):
        b = f.with_name(f"{rid}.json.before_{name}")
        f.rename(b)
        backups.append([str(f), str(b)])
    d = ROBOT_JOBS / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "session.json").write_text(json.dumps({"name": name, "action": "calibrate", "arm": arm, "robot": key, "id": rid, "port": port, "backups": backups,
                                                "command": shown, "created": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1))
    lines = [f"export PATH={q(str(PY.parent))}:$PATH", f"echo 'ROBOT: calibrate {arm} starting'", shown, "echo EXIT_CODE=$?"]
    start(f"robot/{name}", "robot:calibrate", "\n".join(lines) + "\n", stdin=True, env={"PYTHONUNBUFFERED": "1"})
    _cal.clear()
    _cal["name"] = name
    answered = False
    for _ in range(80):
        time.sleep(0.5)
        log = _log_text(d)
        if not answered and "Press ENTER to use provided calibration file" in log:
            _job["proc"].stdin.write(b"c\n")        # a file of this id exists: the user asked for a new calibration
            _job["proc"].stdin.flush()
            answered = True
        if "Move the joints to the middle" in log or not running():
            break
    rep = _cal_report(name)
    rep["command"] = shown
    rep["note"] = ("The " + arm + "'s torque is now off: it is limp and moves freely by hand. Nothing moves by itself during calibration. "
                   "stop_job cancels it (nothing is saved).")
    return rep


# --------------------------------------------------------------------------- http
class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _ok(self):
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
        if self.headers.get("Origin"):
            return False
        if TOKEN:
            return self.headers.get("X-Trainer-Token") == TOKEN
        return host in LOCAL_NAMES

    def _send(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        if n > 100000:
            raise Refused("request too large")
        return json.loads(self.rfile.read(n) or b"{}")

    def _do(self, fn):
        if not self._ok():
            return self._send(403, {"error": "refused: requests must come from this machine (or carry the token)"})
        try:
            self._send(200, fn())
        except Refused as e:
            self._send(200, {"error": str(e)})
        except Exception as e:  # report, keep serving
            self._send(200, {"error": f"{type(e).__name__}: {e}"})

    def do_GET(self):
        u = urlparse(self.path)
        a = {k: v[0] for k, v in parse_qs(u.query).items()}
        routes = {
            "/status": lambda: {"gpu": gpu(), "job": {"running": running(), "kind": _job["kind"], "run": _job["run"],
                                                         "minutes": round((time.time() - _job["started"]) / 60, 1) if running() else None}},
            "/policies": lambda: {"policies": CATALOG},
            "/training": lambda: training(a.get("run")),
            "/runs": runs,
            "/deploy": lambda: deploy(a.get("run")),
            "/help": lambda: {"notes": help_notes(a.get("q", ""))},
            "/robot_status": lambda: robot_status(a.get("name")),
            "/robots": lambda: {"robots": {k: {"name": r["name"], "follower": r["follower"], "leader": r["leader"], "connects_by": r["port_kind"]} for k, r in ROBOTS.items()},
                                "two_arm": ROBOT_DB["bimanual"]},
        }
        if u.path not in routes:
            return self._send(404, {"error": "not found"})
        self._do(routes[u.path])

    def do_POST(self):
        u = urlparse(self.path)

        def go():
            b = self._body()
            if u.path == "/robot":
                return describe(b.get("dataset"))
            if u.path == "/recommend":
                return recommend(b.get("dataset"), b.get("goal", ""))
            if u.path == "/train":
                return train(b.get("dataset"), b.get("policy", "act"), b.get("steps"), b.get("batch_size"),
                             b.get("max_side", 320), b.get("name"))
            if u.path == "/evaluate":
                return evaluate(b.get("run"), b.get("max_frames", 900))
            if u.path == "/stop":
                return stop()
            if u.path == "/sim_check":
                return sim_check(b.get("run"), b.get("dataset"), b.get("episode"), b.get("robot"), b.get("side"))
            if u.path == "/hardware":
                hw = hardware(bool(b.get("probe")), b.get("robot"))
                by = {}
                for f in hw["calibration"]["files"]:
                    by.setdefault(f"{f['kind']}/{f['class']}", []).append(f"{f['id']} ({f['saved'][:10]})")
                hw["calibration"] = {"folder": hw["calibration"]["folder"], "saved_by_robot": by}
                return hw
            if u.path == "/setup":
                return setup_robot(b.get("robot"), b.get("follower_port"), b.get("leader_port"), b.get("robot_id"), b.get("leader_id"),
                                   b.get("cameras"), b.get("task"), b.get("episodes") or 20, b.get("dataset_name"), bool(b.get("new_arm")), b.get("side"), b.get("arms"))
            if u.path == "/find_leader":
                return find_leader(b.get("robot"), b.get("seconds"))
            if u.path == "/calibrate":
                return calibrate_arm(b.get("arm") or "follower", b.get("step") or "start", b.get("robot"), b.get("follower_port"),
                                     b.get("leader_port"), bool(b.get("force")), b.get("side"))
            if u.path == "/robot_run":
                return robot_run(b.get("action"), b.get("confirm_code"), b.get("robot"), b.get("follower_port"), b.get("leader_port"),
                                 b.get("robot_id"), b.get("leader_id"), b.get("cameras"), b.get("task"), b.get("episodes"),
                                 b.get("episode_seconds"), b.get("reset_seconds"), b.get("seconds"), b.get("dataset_name"), b.get("run"), b.get("side"), b.get("arms"))
            raise Refused("not found")
        self._do(go)


def main():
    if HOST not in ("127.0.0.1", "localhost") and len(TOKEN) < 16:
        raise SystemExit("TRAINER_HOST is not local: set TRAINER_TOKEN to a random string of 16+ characters first")
    RUNS.mkdir(parents=True, exist_ok=True)
    srv = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"Embodied Perplexity Agent server on http://{HOST}:{PORT}  (runs in {RUNS})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()

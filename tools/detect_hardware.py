#!/usr/bin/env python3
"""What robot hardware is plugged into this machine, for the Embodied Perplexity Agent.

Reads only. Lists USB motor adapters (Feetech, Dynamixel, Damiao), CAN adapters and CAN links,
cameras, LeRobot calibration files, and which program holds each port.

    --probe      also ask the motors on each free motor port for their ids and raw positions
                 (reads registers only: torque is not changed, nothing moves) and take one picture
                 from each free camera into --pictures
    --robot T    the LeRobot robot type to probe with (default: guessed from the adapter)

Prints one JSON object.
"""
import argparse
import glob
import json
import os
import subprocess
import time
from pathlib import Path

# USB id -> (kind, what it usually is, robot keys it fits). A guess from the adapter, said as one.
KNOWN_USB = {
    "1a86:55d3": ("motor_serial", "Feetech servo bus board (QinHeng CH343 chip)", ["so101", "so100", "lekiwi"]),
    "1a86:7523": ("motor_serial", "Feetech servo bus board or a generic USB-serial (QinHeng CH340 chip)", ["so101", "so100"]),
    "0403:6014": ("motor_serial", "FTDI FT232H, as in the ROBOTIS U2D2 Dynamixel adapter", ["koch", "omx"]),
    "0403:6001": ("motor_serial", "FTDI FT232R USB-serial (often a Dynamixel adapter)", ["koch", "omx"]),
    "2f5d:2202": ("motor_serial", "ROBOTIS OpenRB-150 Dynamixel board (one per OMX arm; the follower's shows up only with its 12 V power on)", ["omx", "koch"]),
    "0c72:000c": ("can_adapter", "PEAK PCAN-USB CAN adapter", ["rebot_rs", "openarm", "yam"]),
    "0c72:0012": ("can_adapter", "PEAK PCAN-USB FD CAN adapter", ["rebot_rs", "openarm", "yam"]),
    "1d50:606f": ("can_adapter", "candleLight / gs_usb CAN adapter", ["rebot_rs", "openarm", "yam"]),
}
DAMIAO_WORDS = ("damiao", "hdsc")          # Damiao USB-CAN bridge (reBot DM arms) shows up as a CDC serial port
FEETECH_KEYS = {"so101": "so101_follower", "so100": "so100_follower", "lekiwi": "so101_follower"}
DXL_KEYS = {"koch": "koch_follower", "omx": "omx_follower"}


def usb_info(sysdev):
    """Walk up from a /sys device to the USB device that has the vendor and product ids."""
    p = Path(sysdev).resolve()
    for _ in range(8):
        if (p / "idVendor").exists():
            rd = lambda n: (p / n).read_text().strip() if (p / n).exists() else ""
            vid, pid = rd("idVendor"), rd("idProduct")
            return {"usb_id": f"{vid}:{pid}", "maker": rd("manufacturer"), "product": rd("product"),
                    "serial_number": rd("serial"), "usb_path": p.name}
        p = p.parent
    return {}


def holders():
    """Device path -> programs that have it open (only processes this user can see)."""
    out = {}
    for fd in glob.glob("/proc/[0-9]*/fd/*"):
        try:
            tgt = os.readlink(fd)
        except OSError:
            continue
        if tgt.startswith("/dev/tty") or tgt.startswith("/dev/video"):
            pid = fd.split("/")[2]
            try:
                cmd = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace").strip()
            except OSError:
                cmd = "?"
            out.setdefault(tgt, {})[pid] = cmd[:160]
    return {k: [{"pid": int(p), "command": c} for p, c in v.items()] for k, v in out.items()}


def by_id():
    m = {}
    for link in glob.glob("/dev/serial/by-id/*"):
        m[str(Path(link).resolve())] = link
    return m


def serial_ports(busy):
    ids = by_id()
    ports = []
    for dev in sorted(glob.glob("/dev/ttyACM*") + glob.glob("/dev/ttyUSB*")):
        name = Path(dev).name
        info = usb_info(f"/sys/class/tty/{name}/device")
        kind, what, fits = KNOWN_USB.get(info.get("usb_id", ""), ("serial", "USB serial device", []))
        text = (info.get("maker", "") + " " + info.get("product", "")).lower()
        if kind == "serial" and info.get("usb_id", "").startswith("2f5d:"):
            kind, what, fits = "motor_serial", "ROBOTIS board (" + (info.get("product") or "Dynamixel controller") + ")", ["omx", "koch"]
        if kind == "serial" and any(w in text for w in DAMIAO_WORDS):
            kind, what, fits = "motor_serial", "Damiao USB-CAN bridge (reBot B601 DM arm)", ["rebot_dm"]
        ports.append({"port": dev, "stable_path": ids.get(dev), "kind": kind, "looks_like": what, "fits_robots": fits,
                      **info, "can_open": os.access(dev, os.R_OK | os.W_OK), "in_use_by": busy.get(dev, [])})
    return ports


def can_links():
    links = []
    for d in sorted(glob.glob("/sys/class/net/*")):
        if (Path(d) / "type").read_text().strip() != "280":       # ARPHRD_CAN
            continue
        name = Path(d).name
        state = (Path(d) / "operstate").read_text().strip()
        bitrate = None
        try:
            j = json.loads(subprocess.run(["ip", "-d", "-j", "link", "show", name], capture_output=True, text=True, timeout=5).stdout)
            info = j[0].get("linkinfo", {}).get("info_data", {})
            bitrate = info.get("bittiming", {}).get("bitrate")
            state = info.get("state", state)
            up = "UP" in j[0].get("flags", [])
        except Exception:
            up = state.lower() == "up"
        links.append({"interface": name, "up": up, "state": state, "bitrate": bitrate, **usb_info(f"{d}/device")})
    return links


def cameras(busy):
    cams = []
    for d in sorted(glob.glob("/sys/class/video4linux/video*"), key=lambda s: int(s.rsplit("video", 1)[1])):
        name = Path(d).name
        idx = (Path(d) / "index").read_text().strip() if (Path(d) / "index").exists() else "0"
        if idx != "0":          # extra nodes of the same camera (metadata), not a picture stream
            continue
        info = usb_info(f"{d}/device")
        label = (Path(d) / "name").read_text().strip()
        dev = f"/dev/{name}"
        stable = next((l for l in glob.glob("/dev/v4l/by-id/*") if Path(l).resolve() == Path(dev)), None)
        cams.append({"device": dev, "stable_path": stable, "name": label, **info,
                     "built_in": any(w in (label + info.get("product", "")).lower() for w in ("integrated", "built-in", "internal")),
                     "in_use_by": busy.get(dev, [])})
    return cams


def calibrations():
    base = Path(os.environ.get("HF_LEROBOT_CALIBRATION", Path.home() / ".cache/huggingface/lerobot/calibration")).expanduser()
    found = []
    for f in sorted(base.glob("*/*/*.json")):
        found.append({"kind": f.parent.parent.name, "class": f.parent.name, "id": f.stem, "file": str(f),
                      "saved": time.strftime("%Y-%m-%d %H:%M", time.localtime(f.stat().st_mtime))})
    return {"folder": str(base), "files": found}


# Leaders whose motors have other ids than the follower's: a board with no follower motor is pinged again as this leader.
LEADER_OF = {"omx_follower": "omx_leader"}


def probe_motors(port, robot_type, teleop=False):
    """Read-only: model number and raw position of each motor. Closes the port without touching torque."""
    try:
        import importlib
        if teleop:
            from lerobot.teleoperators import make_teleoperator_from_config
            from lerobot.teleoperators.config import TeleoperatorConfig
            importlib.import_module("lerobot.teleoperators." + robot_type)
            robot = make_teleoperator_from_config(TeleoperatorConfig.get_choice_class(robot_type)(port=port, id="agent_probe_do_not_use"))
        else:
            from lerobot.robots import make_robot_from_config
            from lerobot.robots.config import RobotConfig
            importlib.import_module("lerobot.robots." + {"so101_follower": "so_follower", "so100_follower": "so_follower"}.get(robot_type, robot_type))
            cfg = RobotConfig.get_choice_class(robot_type)(port=port, id="agent_probe_do_not_use")
            robot = make_robot_from_config(cfg)
        bus = robot.bus
    except Exception as e:
        return {"error": f"could not set up a {robot_type} bus: {type(e).__name__}: {e}"}
    res = {"robot_type_used": robot_type, "motors": {}}
    try:
        bus.connect(handshake=False)
    except Exception as e:
        return {**res, "error": f"could not open the port: {str(e).strip().splitlines()[0][:200]}"}
    try:
        for m in bus.motors:
            model = bus.ping(m, num_retry=1)
            pos = None
            if model is not None:
                try:
                    pos = bus.read("Present_Position", m, normalize=False, num_retry=1)
                except Exception:
                    pass
            res["motors"][m] = {"answers": model is not None, "model_number": model, "raw_position": pos}
    finally:
        try:
            bus._close()                     # not disconnect(): that would write torque off
        except Exception:
            pass
    n = sum(v["answers"] for v in res["motors"].values())
    res["answering"] = f"{n} of {len(res['motors'])}"
    if n == 0:
        res["hint"] = "no motor answered: is the arm's power supply plugged in and switched on? (USB alone does not power the motors)"
    elif n < len(res["motors"]):
        res["hint"] = "some motors do not answer: check the cable between them, or give them ids with lerobot-setup-motors (new arm)"
    return res


def snapshot(dev, out):
    try:
        import cv2
    except Exception as e:
        return {"error": f"OpenCV missing: {e}"}
    cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
    try:
        if not cap.isOpened():
            return {"error": "could not open (in use, or not a picture stream)"}
        ok, frame = False, None
        for _ in range(8):                   # first frames are often dark while exposure settles
            ok, frame = cap.read()
        if not ok:
            return {"error": "opened but gave no frame"}
        h, w = frame.shape[:2]
        cv2.imwrite(str(out), frame)
        return {"picture": str(out), "width": w, "height": h, "fps": round(cap.get(cv2.CAP_PROP_FPS) or 0)}
    finally:
        cap.release()


def contact_sheet(cams, out):
    shots = [c for c in cams if c.get("snapshot", {}).get("picture")]
    if not shots:
        return None
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.image as mpimg
    fig, axes = plt.subplots(1, len(shots), figsize=(4.2 * len(shots), 3.4), squeeze=False)
    for ax, c in zip(axes[0], shots):
        ax.imshow(mpimg.imread(c["snapshot"]["picture"]))
        ax.set_title(f"{c['device']}  {c['name'][:28]}", fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out, dpi=90)
    plt.close(fig)
    return str(out)


def watch_motion(ports, robot_type, seconds):
    """Read-only: open each board, read every motor's raw position for `seconds` while the user moves ONE arm by
    hand, and report how far each board's motors moved. Torque is never written; the ports are closed with _close()."""
    import time
    buses, res = {}, {}
    for port in ports:
        for teleop, rt in ((False, robot_type), (True, LEADER_OF.get(robot_type))):
            if not rt:
                continue
            pr = probe_motors(port, rt, teleop=teleop)
            ok = [m for m, v in pr.get("motors", {}).items() if v["answers"]]
            if ok:
                break
        res[port] = {"answering": pr.get("answering"), "error": pr.get("error"), "moved_ticks": {}}
        if not ok:
            continue
        try:
            import importlib
            if teleop:
                from lerobot.teleoperators import make_teleoperator_from_config
                from lerobot.teleoperators.config import TeleoperatorConfig
                dev = make_teleoperator_from_config(TeleoperatorConfig.get_choice_class(rt)(port=port, id="agent_probe_do_not_use"))
            else:
                from lerobot.robots import make_robot_from_config
                from lerobot.robots.config import RobotConfig
                dev = make_robot_from_config(RobotConfig.get_choice_class(rt)(port=port, id="agent_probe_do_not_use"))
            dev.bus.connect(handshake=False)
            buses[port] = (dev.bus, ok, dev)      # keep dev: dropping it can close its port
        except Exception as e:
            res[port]["error"] = f"{type(e).__name__}: {e}"[:200]
    lo, hi = {}, {}
    t_end = time.time() + seconds
    try:
        while time.time() < t_end:
            for port, (bus, ok, _) in buses.items():
                for m in ok:
                    try:
                        v = bus.read("Present_Position", m, normalize=False, num_retry=1)
                    except Exception:
                        continue
                    k = (port, m)
                    lo[k] = min(lo.get(k, v), v)
                    hi[k] = max(hi.get(k, v), v)
            time.sleep(0.05)
    finally:
        for bus, _, _ in buses.values():
            try:
                bus._close()
            except Exception:
                pass
    for (port, m), v in lo.items():
        d = hi[(port, m)] - v
        res[port]["moved_ticks"][m] = min(d, 4096 - d) if d > 2048 else d     # wrap-around of a 12-bit encoder
    for port, v in res.items():
        v["total_moved"] = sum(v["moved_ticks"].values())
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--robot", default=None)
    ap.add_argument("--pictures", default=None)
    ap.add_argument("--ports", nargs="*", default=None, help="with --probe: ping only these ports")
    ap.add_argument("--watch", type=float, default=None, help="with --ports and --robot: seconds to watch which board's motors move")
    a = ap.parse_args()
    if a.watch:
        print(json.dumps({"watch": watch_motion(a.ports or [], a.robot, min(max(a.watch, 2), 30))}))
        return
    busy = holders()
    rep = {"serial_ports": serial_ports(busy), "can_links": can_links(), "cameras": cameras(busy), "calibration": calibrations(),
           "can_adapters": []}
    seen = set()
    for d in glob.glob("/sys/bus/usb/devices/*"):
        info = usb_info(d)
        if info and KNOWN_USB.get(info["usb_id"], ("",))[0] == "can_adapter" and info["usb_path"] not in seen:
            seen.add(info["usb_path"])
            rep["can_adapters"].append({**info, "looks_like": KNOWN_USB[info["usb_id"]][1], "fits_robots": KNOWN_USB[info["usb_id"]][2]})
    if a.probe:
        for p in rep["serial_ports"]:
            if p["kind"] != "motor_serial" or "rebot_dm" in p["fits_robots"]:
                continue
            if a.ports is not None and p["port"] not in a.ports:
                continue
            if p["in_use_by"]:
                p["probe"] = {"skipped": "another program has this port open; not touched"}
            elif not p["can_open"]:
                p["probe"] = {"skipped": "no permission to open the port (add yourself to the dialout group)"}
            else:
                rt = a.robot or (FEETECH_KEYS.get(p["fits_robots"][0]) or DXL_KEYS.get(p["fits_robots"][0]))
                p["probe"] = probe_motors(p["port"], rt)
                if p["probe"].get("answering", "").startswith("0 of") and rt in LEADER_OF:
                    lp = probe_motors(p["port"], LEADER_OF[rt], teleop=True)
                    if not lp.get("answering", "0 of").startswith("0 of"):
                        p["probe"] = {**lp, "role": "leader",
                                      "note": f"this is the LEADER arm: its motors answered with the leader's ids, not the follower's ({rt}). It needs no power adapter."}
                    else:
                        p["probe"]["hint"] = "no follower or leader motor answered: for the follower, is its power adapter on? (the leader runs on USB alone)"
                elif rt in LEADER_OF and not p["probe"].get("error"):
                    p["probe"]["role"] = "follower"
        if a.pictures:
            pd = Path(a.pictures)
            pd.mkdir(parents=True, exist_ok=True)
            for c in rep["cameras"]:
                if c["built_in"]:
                    c["snapshot"] = {"skipped": "built-in webcam (faces the user): not photographed"}
                elif c["in_use_by"]:
                    c["snapshot"] = {"skipped": "another program is using this camera"}
                else:
                    c["snapshot"] = snapshot(c["device"], pd / f"{Path(c['device']).name}.jpg")
            rep["pictures"] = contact_sheet(rep["cameras"], pd / "cameras.png")
    print(json.dumps(rep))


if __name__ == "__main__":
    main()

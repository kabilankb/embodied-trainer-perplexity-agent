# Embodied Perplexity Agent

**Ask Perplexity to train a robot policy, for any robot you have demonstrations of.**

An MCP agent for [Perplexity Portable Computer](https://www.perplexity.ai/hub/products/portable-computer) running in local mode on a Dell Pro Max with GB10 (local Qwen 27B). It reads a robot's [LeRobot](https://github.com/huggingface/lerobot) dataset, works out the embodiment (one or two arms, joints, grippers, cameras), checks the recordings, recommends a policy that fits the machine, trains it with LeRobot, evaluates it on episodes it never saw and hands back the command to run it on the robot. When something goes wrong it explains what to check.

Plug a real arm in and it works out what is connected (motor boards, CAN links, cameras, saved calibrations) and gives the next steps, with exact LeRobot commands, from calibration to the first move and recording demonstrations. It can then move the arm for you, with the leader arm or with a trained policy, and record demonstrations, but only after you confirm each run with a one-time code (see Safety below).

> Work in progress (started 2026-12-29). Status and measured numbers below; first real arm: a ROBOTIS OMX pair on the GB10 (2026-12-30), set up and moved with the leader arm through the agent; recording, training and a policy run on a real arm are not done yet.

## What you can ask

| You say | What happens |
|---|---|
| "What robot is `kabilanKB/rebot_bimanual_stationery`, and is the data good?" | `describe_robot`: two 7-joint arms, two grippers, three cameras, 52 episodes, 39 minutes; checks for empty, short or idle episodes, jumps, dropped frames, an unused gripper; a picture of the recorded motion |
| "Which policy should I train on my marker dataset?" | `recommend_policy`: ACT or SmolVLA and why, GPU memory measured on this machine, minutes, what does not fit (Pi0.5, GR00T N1.7, LaWAM, FastWAM, Long-WAM) |
| "Train it." | `train_policy`: a training copy with smaller camera videos, the last 10% of episodes held out, LeRobot in the background, nothing uploaded |
| "How is it going?" | `training_status`: step, loss, held-out loss, speed, minutes left |
| "Is it any good?" | `evaluate_policy`: replays the held-out episodes through the policy, per-joint error against the human's actions and against an arm that stands still, with a picture |
| "How do I run it on the arm?" | `deploy_command`: the `lerobot-rollout` command with the camera names the policy expects, and a safety checklist; the agent can also run it with `robot_run` after you confirm |
| "My arm shakes when the policy runs" | `robot_help`: troubleshooting notes |
| "I plugged in my SO-101. What is connected?" | `detect_hardware`: motor boards and what they fit, CAN links up or down, cameras, saved calibrations, programs holding a port; with a motor check it pings the motors and reads their positions (nothing moves) and shows a picture from each external camera |
| "Set it up, I want to teach it to put the cup on the plate." | `setup_robot`: numbered steps with status and the exact command: port access, power, which port is the leader, motor ids, calibration (marked done when one is saved), cameras, first move with the leader arm, recording 20 demonstrations |
| "I unplugged the leader." | `detect_hardware` again: the port that disappeared is the leader |


**Sample prompts:** see [PROMPTS.md](PROMPTS.md). You never need to name the robot.

**Videos** (2026-12-30, GB10, real time), also on the [project page](https://kabilankb.github.io/embodied-trainer-perplexity-agent/#video):
- [Both in sync](docs/media/omx_teleop_synced.mp4) (96 s): the chat and the real arm side by side, the phone clip placed on the GB10's clock.
- [Short vertical video for social media](docs/media/embodied_perplexity_agent_social.mp4) (103 s, 1080x1920): the OMX (the agent finds the arm at 2.5x, the code on the screen at 1.5x, the real arm in real time), then a new SO-101 (the same chat at 2x with the code at real speed, then the real arm in real time beside the chat). The SO-101 teleoperation ran its full 60 s; the phone clip covers its first 20 s.
- [Perplexity chat, local mode](docs/media/perplexity_agent_chat.mp4) (96 s): the agent finds the OMX, shows what will move, the code appears on the screen, "go 8671" starts the teleoperation; 0.00 credits.
- [The real OMX pair](docs/media/omx_teleop_real.mp4) (20 s, sound removed): the follower copies the leader in a session started by the agent. That session ran about 48 s, then ended with a follower read timeout; earlier sessions ran their full 60 s.

## Any embodiment

The robot is read from the dataset, so nothing is configured per robot. Checked with the user's own datasets:

| Dataset | Robot | Arms x joints | Cameras | Episodes |
|---|---|---|---|---|
| kabilanKB/marker_dataset | SO-101 | 1 x 6 | top, wrist (1280x720) | 20 |
| kabilanKB/act_stove | SO-101 | 1 x 6 | top (640x480) | 15 |
| kabilanKB/rebot_pick_place | reBot B601 | 1 x 7 | front, side | 20 |
| kabilanKB/rebot_bimanual_stationery | reBot B601 bimanual | 2 x 7 | top, left wrist, right wrist | 52 |
| kabilanKB/yam_put_pot | YAM bimanual | 2 x 7 | top, left, right (320x240) | 20 |

Findings from the checks on these: `act_stove` episodes end with the arm idle for about 21 s in 14 of 15 episodes (the policy would learn to wait); `yam_put_pot` has a jump of more than a quarter of the left finger's range in one frame of episode 0.

## Set up a real robot

| Robot | Connects by | LeRobot types used |
|---|---|---|
| SO-101, SO-100 | Feetech servo board (USB) | `so101_follower` / `so101_leader` |
| Koch v1.1 | Dynamixel (U2D2) | `koch_follower` / `koch_leader` |
| ROBOTIS OMX (OMX-F / OMX-L) | Dynamixel, OpenRB-150 boards; factory calibrated | `omx_follower` / `omx_leader` |
| reBot B601, Damiao motors | Damiao USB-CAN bridge | `rebot_b601_follower --robot.motor_family=dm` / `rebot_102_leader` |
| reBot B601, RobStride motors | CAN (e.g. PCAN-USB) | `rebot_b601_follower --robot.motor_family=rs` / `rebot_102_leader` |
| OpenArm | CAN FD | `openarm_follower` / `openarm_leader` |
| YAM | CAN | `yam_follower` (LeRobot 0.7.1 has no single-arm leader) |

The robot is recognised from the adapter's USB id; for Dynamixel boards that fit both the Koch and the OMX it pings the motors (OMX follower ids 11-16, leader 1-6; reads only) and asks only if it still cannot tell. You never need to name the robot. Ports are given by their stable `/dev/serial/by-id` and `/dev/v4l/by-id` names, so they do not swap after a replug. A saved calibration is reused, and the built-in webcam (which faces you) is never photographed.

What was tested, on 2026-12-29: on the GB10, with a PCAN-USB adapter and a webcam attached but no arm, the agent found `can0` down, the webcam held by another program, and the saved reBot calibrations, and planned the reBot RS setup starting with the `ip link` command. Driven by Qwen 27B with the `robot-setup` skill, one request ("I plugged my reBot arm with RobStride motors in, I want to teach it to put the cup on the plate") produced two tool calls and the full nine-step plan in 73 s. The planning logic was also checked against simulated hardware (two boards, one board, no port access, a busy port, saved calibrations, CAN up and down). No arm was attached in those tests. **First real arm, 2026-12-30:** a ROBOTIS OMX pair on the GB10 was found without naming it, needed no calibration (factory calibrated), and ran three 60 s teleoperation sessions through `robot_run` at about 60 Hz, exit code 0.

## Simulation check before the arm moves

Before a trained policy drives the arm, `sim_check` replays what it would command, frame by frame, in simulation. `robot_run` with `run_policy` refuses to start until the run has a check that did not fail.

| Check | How | Depends on the URDF |
|---|---|---|
| Inside the demonstrated range | every policy target within the joint ranges the human demonstrated, 5% margin (15% = fail) | no |
| Sudden jumps | no joint moves more than 30 deg between two frames | no |
| Speed | warning above a safe joint speed for the robot | no |
| URDF joint limits | robot's URDF with pinocchio (10 deg tolerance; a warning) | yes |
| Self-collision, table | collision meshes and the base plane | yes, and only when the twin agrees |

**Twin agreement.** LeRobot's joint angles depend on how each arm was calibrated, and a URDF may not match that. So before trusting collisions and the table, the check replays the human's own recorded episodes on the URDF: they happened safely, so if they "touch" the table or the arm in simulation, the twin does not match this arm and those two checks are reported as **not trusted** instead of raising false alarms.

| Robot | Model |
|---|---|
| SO-101, SO-100 | LeRobot's URDF (`lerobot/robot-urdfs` on Hugging Face, downloaded once) |
| reBot B601 | your own twin's URDF (`rebot_sim` on the GB10) |
| OpenArm | LeRobot's URDF, one side; table not modelled |
| YAM | LeRobot's URDF; no collision shapes |
| Koch, OMX | none yet: the check refuses |

Measured on 2026-12-29: the ACT policy for `marker_dataset` (2 held-out episodes, 594 frames) got **WARN**: every target inside the demonstrated range, no jumps, the elbow briefly at 182 deg/s (the human's demonstrations peaked at 176). A deliberately broken copy of the same actions (shoulder_lift pushed 60 deg) got **FAIL** on range and jumps. For both `marker_dataset` (SO-101) and `rebot_pick_place` (reBot, recorded with the older Seeed driver) the twin did **not** agree with the recordings (95% and 99% of the human's frames would touch something), so collisions and the table were not checked for them. A twin alignment step (reading the arm in a known pose) would be needed to trust those two checks on these arms.

## Measured so far

Dell Pro Max 16 laptop (RTX PRO 5000, 24 GB) and Dell Pro Max with GB10 (with Qwen 27B loaded at the same time). Batch 8.

| | ACT (52M) | SmolVLA (450M, from `lerobot/smolvla_base`) |
|---|---|---|
| Laptop, 2 cameras at 1280x720 | 0.7 steps/s | |
| Laptop, the same videos scaled to 320x180 | 11.3 steps/s, 1.3 GB PyTorch peak | about 1.2 steps/s, 2.9 GB |
| GB10, 320x180, beside Qwen 27B | 13.6 steps/s; lowest free memory 17 GB | not yet |

Held-out loss after 300 ACT steps was 0.534 on the full-size videos and 0.504 on the scaled copy. Frame counts and timestamps of the scaled videos match the originals exactly.

**A full ACT run** on `kabilanKB/marker_dataset` (SO-101, "grab the marker and put it in the tea cup"; 18 episodes for training, 2 held out): 20,000 steps in about 43 minutes on the laptop, which was also running other GPU work. On the two held-out episodes the policy's actions are off by **8.2% of each joint's range** on average, 0.35 times the error of an arm that stands still; the worst joint is wrist_flex (10.4%), and the gripper is only slightly better than standing still. Held-out loss stopped improving after about 2,000 steps (0.30 → 0.29 at 20,000) while training loss kept falling: with 18 episodes, more demonstrations would help more than more steps. This is open-loop replay, not a success rate.

## How it works

```
Perplexity Portable Computer (local mode, Qwen 27B on the GB10)
  └─ MCP: mcp/trainer-mcp.mjs  ── HTTP 127.0.0.1:5581 ──  server/trainer_server.py
                                                              ├─ tools/inspect_dataset.py   robot + data checks
                                                              ├─ tools/prepare_dataset.py   scaled training copy (ffmpeg)
                                                              ├─ lerobot-train              ACT / SmolVLA
                                                              ├─ tools/offline_eval.py      held-out replay
                                                              ├─ tools/detect_hardware.py   ports, CAN, cameras, calibrations (reads only)
                                                              └─ tools/sim_check.py         policy replay on the URDF before the arm moves
```

The model decides which tool to call; ordinary code does the work. One GPU job at a time.

Off the device: Hugging Face downloads (dataset files, the SmolVLA base model). Training metrics and checkpoints stay local: LeRobot 0.7 sends metrics to a Hugging Face Space by default, so the agent always passes `--trackio.enable=false` and `--policy.push_to_hub=false`.

## One prompt, the whole loop

With a supported arm plugged in (SO-100/101, Koch, OMX, reBot, OpenArm), one request such as

> *Set up my SO-101, record 20 demos of putting the marker in the cup, train a policy and run it on the arm.*

is carried through by the `robot-pipeline` skill:

| Stage | Tool | Who acts |
|---|---|---|
| What is plugged in, ports, calibration, cameras | `detect_hardware`, `setup_robot` | agent; you calibrate by hand if needed |
| First move with the leader arm | `robot_run` teleoperate | you confirm with the code, then move the leader |
| Record demonstrations | `robot_run` record, `robot_status` | you confirm, then demonstrate |
| Check the recordings | `describe_robot` | agent |
| Pick and train ACT or SmolVLA | `recommend_policy`, `train_policy`, `training_status` | agent |
| Test on held-out episodes | `evaluate_policy` | agent |
| Run the policy on the arm | `robot_run` run_policy | you confirm and count the successes |

The agent stops only where a person is needed: calibration, `sudo`, the demonstrations, and a yes before every arm move. LeRobot 0.7.1 runs policies with `lerobot-rollout`; the agent uses it with `--return_to_initial_position=true`.

Tested without an arm attached: the confirm gate (no start without the code; a wrong, reused or mismatched code is refused), and that LeRobot 0.7.1 parses all three commands and loads the trained ACT checkpoint up to the point of opening the arm's port. On a real ROBOTIS OMX (2026-12-30, GB10): the agent found the robot by itself (OpenRB-150 boards, then motor ids: follower 11-16, leader 1-6), needed no calibration, and ran three 60 s teleoperation sessions at about 60 Hz, each started with the on-screen code and ending with exit code 0. **Recording, training and a policy run on a real arm are not done yet.**

### Two reBot arms

Two Seeed reBot B601 followers with two reBot Arm 102 leaders run as one robot (`rebot_bi`, LeRobot's `bi_rebot_b601_follower` and `bi_rebot_102_leader`). Each side keeps its own motor family, so a RobStride arm on CAN and a Damiao arm on USB work together. The agent asks which follower is left, finds which leader is left by asking you to unplug it once, plans one calibration command for both followers and one for both leaders, and then teleoperates, records (14 actions, shared cameras) and runs policies like a single arm, behind the same confirm code. The simulation check replays each arm on the reBot model and takes the worse verdict. Tested without the arms attached: LeRobot accepts the generated commands up to opening the ports, and the check ran on both arms of `kabilanKB/rebot_bimanual_stationery` (left PASS, right WARN: wrist roll at 124°/s). **Not yet run on the real arms.**

## Setup

Requirements: Linux with an NVIDIA GPU (tested: RTX PRO 5000 laptop, GB10), [uv](https://docs.astral.sh/uv/), Node.js 18+, ffmpeg. No sudo.

```bash
git clone https://github.com/kabilankb/embodied-trainer-perplexity-agent
cd embodied-trainer-perplexity-agent
./setup.sh --service       # or ./setup.sh, then leave server/start.sh running yourself
```

`setup.sh` installs LeRobot 0.7.1 into `.venv`, adds the `embodied-trainer` MCP server to Perplexity's config (with a backup of the old file), builds the plugin `dist/embodied-trainer-plugin.zip` and checks that the skill names every tool correctly. `--service` runs the trainer server as a systemd user service, with fewer data workers on a unified-memory machine such as the GB10. `./setup.sh --check` changes nothing and only reports what is missing.

Then:

1. Fully quit Perplexity (tray icon, Quit) and open it again, so it starts the MCP server.
2. Settings, Plugins: upload `dist/embodied-trainer-plugin.zip`. Its skills include `embodied-perplexity-agent`, which turns one request into describe the robot, recommend, train, check progress, evaluate, deploy command, and `robot-setup`, which turns "I plugged in my arm" into detect, plan and the next step.
3. New chat with the local model: *"What robot is kabilanKB/marker_dataset recorded on, and which policy should I train?"*

To add the server by hand instead (Settings, MCP servers, or `~/.pplx/users/<id>/config.toml`):

```toml
[mcp_servers.embodied-trainer]
command = "/usr/bin/node"
args = ["/path/to/embodied-trainer-perplexity-agent/mcp/trainer-mcp.mjs"]
```

Private datasets need `hf auth login` on the machine.

## Security

- A saved calibration belongs to one physical arm: the agent names it after the arm's own USB board serial and never reuses another arm's file (on 2026-12-30 a new SO-101 given another arm's calibration read its joints wrong and drove into its stops; this is now blocked, and LeRobot on the GB10 refuses a calibration that does not match the motors).

- The server listens on 127.0.0.1 and refuses requests with another Host header or any Origin header (a web page cannot reach it).
- To train on another machine on your network, start that server with `TRAINER_HOST=0.0.0.0 TRAINER_TOKEN=<16+ random characters>` and give the MCP `TRAINER_URL` and the same `TRAINER_TOKEN`. Without a token it will not listen beyond the machine.
- Dataset names must be a Hugging Face id or a dataset folder in your home folder. Nothing is uploaded.
- The arm moves only through `robot_run` (teleoperate, record, run a policy), always in two calls: the first starts nothing and returns the exact command, what will move, the safety lines and shows a one-time code on the computer's screen (a desktop notification and a small window), not in the chat, so the model cannot know it; the arm starts only when the same request comes back with the code you typed. Three wrong codes cancel the request. If no screen is reachable the code is given in the chat instead. A code works once, for 5 minutes, for exactly those arguments. Every arm job has a time limit, `stop_job` ends it (LeRobot saves the episodes and switches torque off; a policy run returns the arm to its start pose), and a job will not start on a port another program holds, or before calibration. Calibration and `sudo` steps stay with you.
- The motor check only reads registers (model number, position), never writes torque or goals, and skips any port another program has open.

## Limits

- Trains ACT and SmolVLA. Larger VLAs and the world action models are listed with estimated memory but not trained from the agent.
- Evaluation is open-loop replay of held-out episodes. It is not a success rate; that needs the real robot.
- Measured on the user's own datasets only so far.
- Real arms so far: a ROBOTIS OMX pair (setup and teleoperation through the agent). The SO-101, Koch, reBot, OpenArm and YAM paths are tested without the arm attached (plans, command parsing, the confirm gate).
- Perplexity does not show the MCP prompt list in this version; ask the agent "what can I say?" or see PROMPTS.md.

## License

Apache 2.0 for this repository. LeRobot (Apache 2.0) and the models it downloads keep their own licences.

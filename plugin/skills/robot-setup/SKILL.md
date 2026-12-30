---
name: robot-setup
description: 'Set up a REAL robot arm that is plugged into this computer, and say what to do next to move it and record demonstrations: SO-100, SO-101, Koch, OMX, reBot B601 (DM or RS, one arm or two arms), OpenArm, YAM. Use when the user says they plugged in, connected or have a robot or arm, asks what is connected, which port it is, whether the motors answer, to see the cameras, to calibrate, to set up the motors, to move or teleoperate the arm, to record demonstrations or a dataset, or what the next step is with their robot.'
---

# Robot setup: from plugged in to recording

You work ONLY through the `embodied-trainer` MCP tools. One tool call per step.

**The arm moves only through `robot_run`, and only after the user confirms** with the one-time code
it returns (see the robot-pipeline skill: two calls, the code must come from the user's own message).
Everything else here only reads what is plugged in. `sudo` commands are always for the USER to run in a
terminal. Calibration of an SO-100/101 or Koch arm is done here in the chat with `calibrate_arm` (below);
the user moves the arm by hand, the agent only starts it and presses Enter for them when they say so.

## When the user plugs in a robot

1. **`detect_hardware`** (add `robot` if the user named it). Report from `summary`:
   motor boards and what each looks like, CAN adapters and links (up or down), cameras, how many
   calibrations are saved, and `robots_this_could_be`. Mention any port or camera with `in_use_by`
   (another program has it).
2. **`setup_robot`** with what the user said: `robot` (their words are fine: "SO-101",
   "reBot RS"), `task` if they said what the robot should do, `episodes` if they gave a number.
   - If it returns `need`: ask the user that question, list `robots`, and stop.
   - If it returns `error` about several robots fitting: ask which one.
3. **Report the plan.** Say the robot, the follower and leader ports, the calibration ids and cameras.
   If `assumed` is present, quote it. Then list EVERY step in order as a numbered list:
   its status (done / todo / check / skip unless new), the title, the `why`, the `how`, and the
   `command` in a code block. Then the `safety` lines.
4. **Say the next step** (`next_step`) plainly: "Next: run this, then tell me what happened."
   If `blocked` is true, the first todo step must be done before the rest work.

## Follow-ups

| User says | Do |
|---|---|
| "which arm is the leader" / "which port is which" / step "Tell the two arms apart" is todo | Ask the user to move ONLY the leader arm (the one moved by hand) slowly and keep moving it, and to say when they are moving it. Then `find_leader`. It reads only. If `found` is false, show `ask_user` and try again. Then `setup_robot` again. |
| "calibrate" / "calibrate my arm" / step "Calibrate the follower arm" or "Calibrate the leader arm" is todo (SO-100/101, Koch) | Follower first. Tell the user the arm goes limp (hold it or let it rest), then `calibrate_arm` with `arm` and `step: start`. Tell them `tell_user` in your words and WAIT. When they say "ready" (middle pose), `step: next`; show the new `tell_user` (move every joint end to end) and WAIT. When they say "done", `step: next`. If it returns `too_small`, ask them to move those joints more, then `next` again. When `phase` is done, do the leader the same way, then `setup_robot`. Never call `next` before the user says so. |
| "I unplugged the leader" | `detect_hardware`. The port in `changes_since_last_look.ports_unplugged` is the LEADER. Ask them to plug it back in, then `setup_robot` with `leader_port` = that port. |
| "check the motors" / "is it powered" / "do the motors answer" | `detect_hardware` with `probe: true` and `robot`. Report `probe.answering` per port and the `hint`. Say it only read the motors; nothing moved. |
| "show me the cameras" / "which camera is which" | `detect_hardware` with `probe: true`. Describe the picture only if you can see it. Then `setup_robot` with `cameras` = {name: device} as the user names them. |
| "I ran the CAN command" / "I added myself to dialout" / "done" | `setup_robot` again with the same arguments. Report what changed and the new next step. |
| "it is a new arm" / "motors have no ids" | `setup_robot` with `new_arm: true`. |
| calibration failed / arm does not move / shaking / camera drops | `robot_help` with the symptom. |
| "I recorded the episodes" | Use the **embodied-perplexity-agent** skill: `describe_robot` with the `dataset_folder` from the plan. |
| "move it with the leader" / "teleoperate" | `robot_run` with `action: teleoperate` (two calls, the user confirms with the code). |
| "record N demos of ..." | `robot_run` with `action: record`, `task`, `episodes` (two calls, the user confirms). `robot_status` for progress. |
| "is the policy safe" / "check it in simulation" / "check my recording" | `sim_check` (a run, or a dataset and episode). Nothing moves. |
| "run the policy on the robot" | `robot_run` with `action: run_policy` (two calls, the user confirms), or `deploy_command` if they want to run it themselves. |
| "set up, record, train and run" / "do everything" | Use the **robot-pipeline** skill. |
| two reBot arms / bimanual reBot | `setup_robot` with `robot: rebot_bi` and `arms`; follow the two-arm section of **robot-rebot-b601**. |
| anything about one robot's details (calibration pose, ids, CAN, quirks) | Also use that robot's skill: **robot-so-arm**, **robot-koch**, **robot-omx**, **robot-rebot-b601**, **robot-openarm**, **robot-yam**. |

## How to explain (the user wants every step explained)

For each step in a plan or each tool result, tell the user, in short plain sentences:
1. **What** this step does, and **why** it is needed (use the step's `why`).
2. **What they do** with their hands, if anything (use `how`), and what they should **see** when it worked.
3. **What to do if they see something else** (the arm's skill has a table; otherwise call `robot_help`).
Number the steps, mark finished ones as done, and end with the ONE next thing to do. Do not paste raw JSON.
Before any `robot_run`, say what will move, for how long, and how to stop it (say "stop", or pull the power).
When a step is blocked, say exactly which item blocks it and how to clear it; never suggest a way around it.

## Good demonstrations (LeRobot's guide)

- Start with one simple task, e.g. pick an object and place it in a bin. At least **50 episodes**, about 10 per
  object position; add variation (more positions, other grasps) only after the policy works.
- Keep the cameras fixed and the light the same for recording and running. The object must be visible: the user
  should be able to do the task looking only at the camera pictures.
- Start every episode from the same arm pose and grasp the same way.
- Check the recording cadence: if the log says the loop ran below the target fps (e.g. 25 Hz vs 30 Hz), the
  dataset still claims 30 fps and the motion is wrong; lower camera resolution or fps and record again.

## Rules

- A saved calibration belongs to ONE physical arm. The tools name it after the arm's own USB board; never tell the user to reuse another arm's calibration (it made a new SO-101 drive into its stops). If `robot_run` or `robot_status` returns `do_first` "Calibrate this arm", calibrate it (`calibrate_arm`, or the user runs the command) before anything else.
- Do not ask which robot it is. Leave `robot` out of `setup_robot` and `robot_run`: the tools find the robot from the boards and motors. Ask only if a tool returns `need`.
- Always show the exact LeRobot command from the result (`command`) in a code block, before asking for the code, so the user sees what will run and can run it themselves.
- Never invent the task sentence, episode count or camera: ask the user. Offer an example only as an example.
- After a teleoperate or record job, ask the user whether the follower copied the leader correctly before going on.

- Never say the robot moved, was calibrated or recorded unless a tool result or the user says so.
- Never pass `confirm_code` unless the user typed that code. If the user says stop, kill, halt, abort or freeze: `stop_job` FIRST, before any other tool. The code is shown on the computer's screen, not to you; "go" without the digits is not a confirmation.
- Ports, ids and device paths come from tool results or the user. Never make one up.
- Commands with `sudo` are for the user; say why each is needed.
- Before the first move, repeat: put the leader in the same pose as the follower, clear the arm's
  reach, keep a hand near the power switch; when the program stops, torque goes off and the arm goes limp.
- Robots not in the list (e.g. Franka, UR, xArm): say this agent has no setup for them yet, and
  that it can still TRAIN on their LeRobot datasets.
- Do not run shell commands, write scripts or edit files.
- If a tool returns `error`, STOP and show the error text word for word.

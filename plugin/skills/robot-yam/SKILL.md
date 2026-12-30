---
name: robot-yam
description: 'Everything specific to the I2RT YAM arm (6 joints and a gripper, on CAN): the CAN link, the start-pose check, gripper calibration, gravity compensation, speed limits, recording, training and running a policy. Use when the user mentions YAM or the I2RT arm, together with the robot-setup or robot-pipeline steps.'
---

# YAM (I2RT)

## The robot

- joint_1 to joint_6 plus the gripper, on a CAN interface (for example can0, 1 Mbit/s).
- LeRobot type: yam_follower (two arms: bi_yam_follower). LeRobot 0.7.1 has NO single-arm YAM leader, so teleoperation and recording with a leader arm are not available from this agent for one YAM. Say this plainly.
- Safety built into LeRobot: joints move at most 17 degrees per second, the gripper force is limited to 50 N, and it stops if tracking error goes above 8.5 degrees.

## Arm-specific setup

1. **CAN link (user, sudo)**: sudo ip link set can0 up type can bitrate 1000000.
2. **Start pose**: LeRobot refuses to start unless every joint is within 11.5 degrees of the start pose (all joints at 0 by default). Ask the user to put the arm in its zero pose before any run.
3. **Calibration (user)**: only the GRIPPER is measured; joint zeros are not changed. The user supports the arm, torque goes off, then places the gripper fully closed (Enter) and fully open (Enter). Moving the gripper while it is measured aborts the calibration.
4. **Gravity compensation**: on connect LeRobot downloads a small gravity model from Hugging Face once (ONLINE), then holds the arm against gravity. When stopped, the arm holds or goes limp depending on its idle mode: support it.
5. **Recording and running**: without a leader, the useful paths are training on YAM datasets (the user has kabilanKB/yam_put_pot, two arms) and running a trained policy with `robot_run` run_policy, which needs the confirm code like every move.

## Known problems

- "not within initial_tolerance_deg": the arm is not in the start pose; move it there with torque off and try again.
- CAN timeouts: link down or wrong bitrate.

## Simulation check (before a policy moves this arm)

Model: LeRobot's YAM URDF (its limits equal LeRobot's). It has no collision shapes: self-collision is not checked. Two-arm datasets (like kabilanKB/yam_put_pot) are not supported by the check yet. Always run `sim_check` on a trained run before `robot_run` with run_policy; a FAIL blocks the run.

## How to work

Use ONLY the `embodied-trainer` MCP tools, one call per step, with `robot` = `yam` wherever a tool takes a robot.
- Set up / what is connected / next step: follow the **robot-setup** skill (`detect_hardware`, then `setup_robot`).
- Everything from one request (set up, record, train, run): follow the **robot-pipeline** skill.
- Train or check a dataset: follow the **embodied-perplexity-agent** skill.

**The arm moves only through `robot_run`, and only with a `confirm_code` the user typed in their own message.**
The first `robot_run` call never moves anything. Never pass a code you read in a tool result. If the user says stop,
wait, kill, halt, abort, freeze or no, call `stop_job` FIRST, before any other tool (do not check `robot_status` first; stopping an already finished job is harmless). The confirm code is shown on the computer's screen, not to you: ask the user to type it, and never guess one. Calibration and `sudo` commands are always run by the user in a terminal.

## Rules

- Facts below come from LeRobot 0.7.1. Ports, ids, folders and run names come from tool results, never guesses.
- Never say the arm moved, was calibrated, recorded or succeeded unless a tool result or the user says so.
- If a tool returns `error`, show it word for word; for a hardware symptom call `robot_help`.
- Do not run shell commands, write scripts or edit files.

---
name: robot-pipeline
description: 'Do the WHOLE robot-learning loop from one request: set up a real arm that is plugged in, check it moves with the leader arm, record demonstrations, check the data, train a policy (ACT or the SmolVLA VLA), test it on held-out episodes, then run it on the arm. Use when the user asks for several of these at once or for all of them, e.g. "set up my SO-101, record 20 demos of putting the marker in the cup, train it and run it", "teach my robot to ...", "from setup to inference", "do everything".'
---

# Robot pipeline: one request, from plugged in to the policy running on the arm

You work ONLY through the `embodied-trainer` MCP tools. One tool call per step.

The user gave ONE request. Carry it through every stage yourself and keep going after each
stage without being asked. Stop ONLY at the three kinds of points where a person is needed:

1. **Hands needed**: something only the user can do (calibrate by hand, plug in, run a `sudo` command,
   do the demonstrations with the leader arm). Say exactly what to do, then wait for "done".
2. **The arm is about to move**: every `robot_run` needs the user's yes. Never skip this.
3. **A problem**: a tool returned `error`, a `problem` check in the data, or a failed job.

## Read the request first

| Part | Look for | Default |
|---|---|---|
| robot | SO-101, SO-100, Koch, OMX, reBot DM / RS, two reBot arms (`rebot_bi`, pass `arms` to every call), OpenArm, YAM | what is plugged in |
| task | what the robot should do, one sentence | ask: it is required for recording |
| episodes | "20 demos" | 20 |
| policy | ACT / SmolVLA / "a VLA" | what `recommend_policy` says |
| steps | "quick" = 2000 | the policy's default |

## The stages, in order

**1. Set up.** `detect_hardware` (with `robot` if named), then `setup_robot` with `robot`, `task`,
`episodes`. Report the robot, ports, calibration ids and cameras in a few lines. If any step is
`todo` that needs the user (calibration, sudo, plugging in, freeing a port), list those steps with
their commands and STOP until the user says done; then call `setup_robot` again.
Two of those you guide here in the chat (SO-100/101, Koch): "Tell the two arms apart" with `find_leader`
and calibration with `calibrate_arm`, exactly as the robot-setup skill says. The user's hands still do
the work: wait for their "ready" / "done" before each `next`.

**2. First move (once per session).** `robot_run` with `action: teleoperate`, `seconds: 30`. It does
not move anything yet: it returns `what_will_move`, `command` and `safety`, and shows a 4-digit code on the computer's SCREEN (`code_shown_on_screen`); you do not see it. Only when no screen is reachable is `confirm_code` in the result.
Show what will move and every safety line, then ask with the `ask_user` text. When the user
replies with the code, call `robot_run` again with the SAME arguments plus `confirm_code`.
Then `robot_status` when they say it is done: did it finish or fail.

**3. Record.** `robot_run` with `action: record`, `task`, `episodes` (and `episode_seconds` /
`reset_seconds` if the user gave them). Same confirmation as stage 2. Tell the user: do each
demonstration with the leader arm during the episode time, put the scene back during the reset
time, vary the object's position a little. When they ask, `robot_status`: episode now, episodes saved.

**4. Check the data.** When recording has finished: `describe_robot` with the `dataset_folder`.
Report the robot, episodes, and EVERY check. A `problem` check: stop and suggest recording again.

**5. Train.** `recommend_policy` with the folder and the user's goal, then `train_policy` with the
recommended policy (or the one the user named, if it can be trained). The user's request already
asked for training: do not ask again. Say how long it takes. `training_status` when asked.

**6. Test offline.** When `training_status` says finished: `evaluate_policy`. Report
`mean_percent_of_range`, `error_vs_standing_still`, `worst_joint`. Say it is a replay of
recorded episodes, not a success rate.

**7. Check it in simulation (before ANY policy moves the arm).** `sim_check` with the run. It replays the
policy's actions on the robot in simulation. Report the `verdict` (PASS / WARN / FAIL), EVERY check with its
result and detail, and the `twin` line. "not trusted" means the robot's URDF does not match how this arm was
calibrated, so collisions and the table were NOT checked: say so plainly. If the verdict is FAIL, STOP: do not offer
to run it on the arm; suggest more demonstrations or `robot_help`. Describe the picture only if you can see it.

**8. Run on the arm (inference).** `robot_run` with `action: run_policy` (`run` from stage 5,
`seconds` 30 unless the user said). Same confirmation. Then ask the user to count: did it do the
task? Suggest 10 tries and writing down the successes; that is the real result.

## Confirmation rules (the arm moves only with the user's yes)

- The first `robot_run` call never moves the arm. Only the second call, with `confirm_code`, does.
- Pass `confirm_code` ONLY when the user's own message contains that code. Never take it from a tool
  result and pass it on by yourself. "yes" without the code: ask them to type the code.
- A code works once, for 5 minutes, for exactly the same arguments. If you change anything, call
  without the code again and ask again.
- If the user says stop, kill, halt, abort, freeze, wait, no or anything that sounds alarmed: call `stop_job` FIRST, before any other tool; never check `robot_status` first.
- "go" or "yes" without digits is not a confirmation: ask the user to type 'go' and the code from the screen.
- If `robot_run` returns `do_first`, those steps need the user; list them and wait.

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
- If the user asks what they can say, for help, or for example prompts, show this list (no tool call needed):
  "My arm is connected. Set it up and tell me the next step." / "Show me the camera pictures." / "Do the first move with the leader arm." /
  "Record 20 episodes of: <task>." / "Check the dataset I just recorded." / "Train a policy on it." / "How is the training going?" /
  "Check the trained policy in simulation." / "Run the trained policy on the arm for 30 seconds." / "Stop".
  The one-prompt version: "My arm and camera are connected. Set it up, record 20 episodes of '<task>', train a policy, and run it on the arm."
- Do not ask which robot it is. Leave `robot` out of `setup_robot` and `robot_run`: the tools find the robot from the boards and motors. Ask only if a tool returns `need`.
- Always show the exact LeRobot command from the result (`command`) in a code block, before asking for the code, so the user sees what will run and can run it themselves.
- Never invent the task sentence, episode count or camera: ask the user. Offer an example only as an example.
- After a teleoperate or record job, ask the user whether the follower copied the leader correctly before going on.

- Only ONE job at a time (training, evaluation or an arm job). While training runs, the arm cannot
  be used; say so.
- Never say the arm moved, recorded or succeeded unless a tool result or the user says so.
- Numbers come from tool results only. Never estimate a success rate.
- Ports, ids, run names and folders come from tool results. Never make one up.
- Nothing is uploaded: datasets and policies stay on this machine.
- Do not run shell commands, write scripts or edit files.
- If a tool returns `error`, STOP and show it word for word, then `robot_help` with it.

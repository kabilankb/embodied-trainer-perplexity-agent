# Robot learning troubleshooting notes

The help tool searches these notes. Each section: the symptom, then what to check, most likely first.

## Training is very slow
keywords: slow training speed step data_s video decode 720p 1080p resolution workers
- Look at `data_s` in the training log. If it is close to `step_s`, the GPU waits for video decoding.
- Large camera frames are the usual cause: 1280x720 frames made ACT run at 0.7 steps/s on an RTX PRO 5000; a copy scaled to 320 px ran at 11 steps/s with the same held-out loss. Train on a scaled copy (the agent does this by default).
- Videos with long keyframe intervals decode slowly at random positions; re-encode with a keyframe every 2 frames.
- Raise `--num_workers` up to the number of CPU cores, if memory allows.

## CUDA out of memory
keywords: out of memory oom cuda allocate gpu memory batch
- Lower `batch_size` (halve it), or train on a scaled copy of the videos.
- Check what else holds the GPU (`nvidia-smi`): a local LLM, a simulator or another training run.
- On a GB10 the GPU shares the 128 GB with the CPU: a loaded 27B model takes about 80 GB.
- Large VLAs and WAMs (Pi0.5, GR00T, FastWAM) need more than a 24 GB GPU for full fine-tuning.

## Feature mismatch between dataset and policy
keywords: feature mismatch missing features extra features rename_map camera names camera1
- Pretrained VLAs expect fixed camera names; SmolVLA's base expects `observation.images.camera1/2/3`.
- Pass `--rename_map` mapping your camera keys onto them (the agent does this: scene camera first, then wrist).
- At deployment, give the robot's cameras the SAME names as in the recorded dataset.

## Policy does not move the arm, or barely moves
keywords: does not move frozen still stuck idle no motion hesitates
- Check the evaluation: if the error is no better than "standing still" (ratio near 1.0), the policy did not learn the motion: train longer or record more episodes.
- Long idle stretches at the end of episodes teach the policy to wait; trim them or record shorter episodes.
- Camera index changed since recording: the policy sees a different view (or a black frame) and freezes. Check each camera's image.
- Wrong calibration id: the joint readings are offset, the arm thinks it is somewhere else.

## Policy goes to the wrong object or the wrong place
keywords: wrong object wrong place misses grasp position generalise generalize
- With 20 episodes a policy learns the recorded positions only. Record 50+ episodes with the object in varied positions.
- A scene camera that was moved even a few centimetres after recording shifts everything; put it back or record again.
- Lighting very different from the recordings confuses small policies; record in the light you will run in.
- For instruction following, a VLA (SmolVLA) is needed: ACT ignores the task text.

## Arm shakes or jerks while the policy runs
keywords: shake shaking jerk jitter oscillate vibrate sudden jump
- Check the dataset for sudden jumps (the dataset check reports them): teleop spikes get copied.
- Use action chunking with temporal ensembling (ACT) or a smaller `n_action_steps` so the policy re-plans more often.
- The robot's control rate must match the dataset fps (usually 30).
- Loose or overheating servos jitter regardless of the policy: check with teleoperation.

## Gripper does not close or open
keywords: gripper close open grasp finger claw
- The dataset check reports whether the gripper is used in most episodes; if not, the policy cannot learn grasping.
- Gripper calibration differs between leader and follower: recalibrate both.
- A gripper value range that is tiny in the dataset (e.g. 6.6-7.4) means the gripper barely moved during recording.

## Camera disconnects or drops frames during recording or rollout
keywords: camera failed disconnect drop frames usb timeout black image
- Too many cameras on one USB controller: move one to another port or lower its resolution.
- Use the same resolution and fps as in recording; ask the camera for 30 fps it can deliver.
- The dataset check reports gaps in the timestamps (dropped frames).

## Dataset format errors or version mismatch
keywords: codebase version v2.1 v3.0 convert format error info.json
- LeRobot 0.4+ reads format v3.0. Convert older datasets with LeRobot's conversion script (`lerobot.datasets.v30.convert_dataset_v21_to_v30`).
- A dataset with 0 episodes was created but never recorded into.

## Two arms (bimanual) or a different robot
keywords: bimanual two arms embodiment different robot yam rebot so101 so100 joints
- Nothing special is needed for ACT or SmolVLA: they read the joint count from the dataset (14 for two 7-joint arms).
- Keep the joint order the same at deployment as in recording (left then right).
- A policy trained on one robot does not transfer to another robot without new data.

## Training metrics uploaded to Hugging Face
keywords: trackio upload space hugging face push hub privacy wandb
- LeRobot 0.7 syncs training metrics to a Hugging Face Space by default. Pass `--trackio.enable=false` (the agent always does) to keep everything local.
- `--policy.push_to_hub=false` keeps checkpoints local.

## Loss goes down but the robot fails
keywords: loss low but fails overfit overfitting held out
- Compare the held-out loss with the training loss: if training loss keeps falling and held-out loss rises, it is overfitting. Use the checkpoint with the lowest held-out loss, or record more data.
- Open-loop evaluation error is not a success rate; small errors add up on the real arm. Always test on the robot.

## OMX: follower jumps, turns a joint the wrong way, or does not match the leader
keywords: omx omx_follower omx_leader jumps wrong direction wrong shape horn overload 0x20 hardware error mismatch reversed
Source: ROBOTIS OMX docs, "The Follower Jumps or Does Not Match the Leader".
- Stop first: Ctrl+C (or stop_job), then unplug the follower's 12 V adapter so no motor keeps pushing.
- Most often a motor horn (the round part the frame is screwed to) was fitted in the wrong position during assembly. A wrong horn on the LEADER makes the follower move wrong too, so check the leader first.
- Reference pose: every joint at 180 degrees (Dynamixel Goal Position 2048). In that pose the mark on each horn lines up with the mark on its motor case. A joint whose parts meet at another angle has its horn in the wrong position: take the frame off, turn the motor to 180 degrees, refit as in the reference pose.
- A jump at the very start is normal if the leader was not folded like the follower: the follower goes at once to the leader's pose. Fold the leader into the follower's start pose before starting.
- "Overload Error" (0x20) with a blinking red light also comes from a joint pushed against its mechanical stop: set `--robot.joint_limits` (see the OMX joint limits note).

## OMX: motor blinks red, "There is no status packet", or motors not found
keywords: omx red blink blinking no status packet not found motor missing ping ids 11 16 openrb
Source: ROBOTIS OMX docs, "A Motor Blinks Red or Is Not Found".
- Red blinking means the motor stopped itself on an error (for example too much load). It blinks until it is restarted: stop the program, unplug the follower's 12 V adapter and both USB cables, wait 10 s, plug in again.
- Ids count from the base to the gripper: leader 1 to 6, follower 11 to 16. If one motor and every motor after it are missing, a cable near that motor is loose or broken: push each cable in at both ends.
- No follower motor answers: check the 12 V power first (USB alone does not power the follower). If power is on, the two ports may be swapped (leader port used as follower).
- To look at each motor: stop the arms, install DYNAMIXEL Wizard 2.0, scan with Protocol 2.0, the arm's port, 1,000,000 bps, ids 0 to 20. A motor still missing after a restart needs repair (ROBOTIS A/S).

## OMX: only one OpenRB-150 board, or none, is found
keywords: omx openrb openrb-150 one board only port missing ttyacm serial by-id power 12v
Source: ROBOTIS OMX Hardware Setup.
- Each arm has its own OpenRB-150 board and USB-C cable; you need two USB ports (three with the camera).
- Only one board: most often the follower's 12 V adapter is off; the PC sees the follower's board only while its power is on. The follower needs 12 V 5 A, plug 5.5 mm outside / 2.5 mm inside. The leader runs on USB alone.
- None: push both USB-C cables in fully at the arm and at the PC, use the cables from the box, and avoid USB hubs.
- Works only on Ubuntu 22.04/24.04 installed on the PC itself (or a Jetson Orin); a virtual machine, WSL, Windows or macOS may not see the boards.
- ttyACM0/ttyACM1 can swap after a replug or reboot. Use the /dev/serial/by-id/usb-ROBOTIS_OpenRB-150_<serial>-if00 paths, or a udev rule that makes /dev/omx_follower and /dev/omx_leader (the user runs the sudo part).

## OMX: calibration
keywords: omx calibrate calibration lerobot-calibrate factory no calibration needed calibration file missing
Source: ROBOTIS OMX introduction ("No Calibration Required") and LeRobot's OMX page and omx_follower.py.
- The OMX is calibrated at the factory; motor ids and baud rate (1 Mbps) are set too. Do not run lerobot-calibrate or lerobot-setup-motors.
- On its first connect, LeRobot writes the factory values (homing offset 0, range 0 to 4095, extended position mode) and saves a calibration file under the robot id. A missing file is normal and never a reason to stop.
- A joint that moves wrong is a horn problem, not a calibration problem (see the jumps note).
- A replaced motor needs the same id as its joint and 1 Mbps, set with DYNAMIXEL Wizard 2.0. XL330 motors run on about 5 V (max 6 V): a 12 V supply breaks them.

## OMX: joint limits and a motor hot against its stop
keywords: omx joint limits joint_limits mechanical stop hot overload shoulder_lift wrist_flex extended position clip
Source: LeRobot OMX page and config_omx_follower.py (0.7.1).
- With factory calibration, nothing limits the follower to its mechanical range: the leader can reach a bit further on some joints (shoulder_lift when folded), and the follower motor keeps pushing, heats up and can stop with an overload error.
- Fix: `--robot.joint_limits="{shoulder_lift: [-64.0, 43.0], wrist_flex: [-54.0, 59.0]}"` (units -100 to 100, degrees with use_degrees). Those numbers are LeRobot's example; measure your own arm (torque off, move each joint by hand to both stops while reading positions).
- `--robot.max_relative_target=10` (the agent's default for the OMX) limits how far a joint may move in one step.

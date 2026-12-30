# Sample prompts

Type these in Perplexity (Local mode) with the Embodied Perplexity Agent plugin. You never need to name the robot:
the agent finds it from the boards and motors that are plugged in, and finds the ports and commands itself.

## Set up
- My arm is connected. Set it up and tell me the next step.
- What is connected to this computer?
- Find which arm is the leader. I am moving it now.
- Calibrate the follower. (then: "ready", "done"; then "Now calibrate the leader.")
- Show me the camera pictures.

## First move
- Do the first move with the leader arm.
- Stop

## Record
- Record 20 episodes of: put the red box on the blue box.
- How is the recording going?

## Check and train
- Check the dataset I just recorded.
- Train a policy on it.
- How is the training going?

## Run the trained policy
- Check the trained policy in simulation.
- Run the trained policy on the arm for 30 seconds.

## Everything in one prompt
- My arm and camera are connected. Set it up, record 20 episodes of "put the red box on the blue box", train a policy, and run it on the arm.

## When something goes wrong
- The follower is not copying the leader.
- A motor is blinking red.

## Confirming a move
Before the arm moves, a 4-digit code appears on this computer's screen (a notification and a small window).
Type `go` and that code in the chat, for example `go 4821`. Say "stop" at any time to stop the arm.

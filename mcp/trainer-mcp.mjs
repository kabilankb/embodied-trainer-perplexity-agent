#!/usr/bin/env node
// Embodied Perplexity Agent: MCP server (stdio) for Perplexity Portable Computer, Local mode.
//
// One request -> read the robot's LeRobot dataset, check it, pick a policy that fits this machine,
// train it with LeRobot, evaluate it on held-out episodes and hand over the command for the robot.
//
// Talks only to the trainer server (server/trainer_server.py). By default that is 127.0.0.1:5581 on
// this machine; TRAINER_URL + TRAINER_TOKEN point it at a GPU workstation on the same network.
import http from "node:http";

const URL_ = new URL(process.env.TRAINER_URL || "http://127.0.0.1:5581");
const TOKEN = process.env.TRAINER_TOKEN || "";

function api(method, path, body, timeoutMs){
  const data = body ? JSON.stringify(body) : null;
  return new Promise((resolve)=>{
    const req = http.request({ host: URL_.hostname, port: URL_.port || 80, method, path, agent: new http.Agent({}),
      headers: { "Content-Type":"application/json", ...(TOKEN ? { "X-Trainer-Token": TOKEN } : {}),
                 ...(data ? { "Content-Length": Buffer.byteLength(data) } : {}) } },
      (res)=>{ let b=""; res.on("data",d=>b+=d);
               res.on("end",()=>{ try{ resolve(JSON.parse(b)); }catch{ resolve({ error:"bad reply from the trainer server", raw:b.slice(0,400) }); } }); });
    req.setTimeout(timeoutMs || 30000, ()=>req.destroy(new Error("timeout")));
    req.on("error", (e)=>resolve({ error:"the trainer server is not running", detail:String(e.message||e), fix:"start it with server/start.sh" }));
    if (data) req.write(data);
    req.end();
  });
}

const keep = (o)=> Object.fromEntries(Object.entries(o).filter(([,v])=> v !== undefined && v !== null && v !== ""));
const DS = { type:"string", description:"LeRobot dataset: a Hugging Face id like 'user/name', or a local dataset folder" };

const TOOLS = [
  { name:"describe_robot", description:"START HERE. Read a LeRobot dataset and describe the robot it was recorded on (any embodiment: one or two arms, joint names, grippers, cameras, rate), the data (episodes, minutes, tasks) and problems in the recordings (empty or short episodes, sudden jumps, dropped frames, unused gripper). Returns a PICTURE of the recorded joint motions. Downloads only the small data files (ONLINE for Hugging Face ids).",
    inputSchema:{ type:"object", properties:{ dataset:DS }, required:["dataset"] } },
  { name:"recommend_policy", description:"Which policy to train for this robot and data, and why: ACT (fast, one task) or SmolVLA (VLA, follows instructions), with what each needs in GPU memory, whether it fits right now, and how long it takes here. Also lists the larger VLAs (Pi0.5, GR00T N1.7, X-VLA) and world action models (LaWAM, FastWAM, Long-WAM) and why they are not trained on this machine.",
    inputSchema:{ type:"object", properties:{ dataset:DS, goal:{ type:"string", description:"what the user wants, in their words, e.g. 'pick the marker reliably', 'follow different instructions', 'a world model'" } }, required:["dataset"] } },
  { name:"train_policy", description:"Train a policy on a dataset with LeRobot, in the background on the GPU. First makes a training copy with camera videos scaled down (much faster, original untouched), keeps the last 10% of episodes out for evaluation, and never uploads anything. ONE GPU job at a time. Returns the run name.",
    inputSchema:{ type:"object", properties:{ dataset:DS, policy:{ type:"string", enum:["act","smolvla"], description:"from recommend_policy (default act)" },
      steps:{ type:"integer", description:"training steps; default 20000 for ACT, 8000 for SmolVLA" }, batch_size:{ type:"integer", description:"default 8" },
      max_side:{ type:"integer", description:"scale camera videos to this many pixels on the long side (default 320; 0 = keep original)" } }, required:["dataset"] } },
  { name:"training_status", description:"Progress of the running or latest training run: step, loss, held-out loss, speed, GPU memory, minutes left; if it failed, the error and what to do.",
    inputSchema:{ type:"object", properties:{ run:{ type:"string", description:"run name; omit for the latest" } } } },
  { name:"evaluate_policy", description:"Check a trained policy on episodes it never saw: replays them frame by frame and compares the policy's actions with the recorded ones, per joint, and against an arm that stands still. Returns a PICTURE of policy vs recorded motion. Not a success rate (that needs the real robot). Needs the GPU, a few minutes.",
    inputSchema:{ type:"object", properties:{ run:{ type:"string", description:"run name; omit for the latest" } } } },
  { name:"list_runs", description:"All training runs on this machine with policy, dataset, state, held-out loss and evaluation result. Use to compare policies.", inputSchema:{ type:"object", properties:{} } },
  { name:"deploy_command", description:"The exact LeRobot command that runs a trained policy on the real robot, with the camera names it expects and a safety checklist. Port and calibration id come from setup_robot. To have the agent run it on the arm instead, use robot_run with action run_policy.",
    inputSchema:{ type:"object", properties:{ run:{ type:"string", description:"run name; omit for the latest" } } } },
  { name:"robot_help", description:"Troubleshooting help for robot learning problems: training slow or out of memory, feature mismatch, arm does not move, wrong object, shaking, gripper, cameras dropping, dataset format, bimanual robots.",
    inputSchema:{ type:"object", properties:{ problem:{ type:"string", description:"the symptom in the user's words" } }, required:["problem"] } },
  { name:"policy_catalog", description:"Every policy the agent knows (imitation, VLA, WAM): what it is, size, GPU memory, and what was measured on this machine.", inputSchema:{ type:"object", properties:{} } },
  { name:"detect_hardware", description:"START HERE for a REAL robot. Looks at what is plugged into this machine: motor boards (Feetech for SO-100/SO-101, Dynamixel for Koch/OMX, Damiao for reBot DM), CAN adapters and links (reBot RS, OpenArm, YAM), cameras, saved LeRobot calibrations, and which program holds each port. Also says what changed since the last look, so unplugging one arm tells which port is the leader. With probe=true it also pings the motors and reads their raw positions (reads only: torque is not changed, NOTHING MOVES) and returns a PICTURE from each external camera (the built-in webcam is never photographed).",
    inputSchema:{ type:"object", properties:{ probe:{ type:"boolean", description:"ping the motors and take a picture from each camera (default false)" },
      robot:{ type:"string", description:"the robot, if the user said which (so101, so100, koch, omx, rebot_dm, rebot_rs, openarm, yam)" } } } },
  { name:"setup_robot", description:"Numbered steps that take a REAL robot from plugged in to recording demonstrations, built from what is plugged in: access to the port, power, which port is the leader, motor ids, calibration (marked done when a calibration exists), cameras, a first move with the leader arm, and recording. Each step has its status (done / todo / check) and the exact LeRobot command. This tool never moves the robot: calibration and sudo steps are for the USER; moving and recording go through robot_run after the user confirms. Returns the next step and any step that blocks the rest.",
    inputSchema:{ type:"object", properties:{
      robot:{ type:"string", description:"the robot in the user's words or a key: so101, so100, koch, omx, rebot_dm, rebot_rs, rebot_bi (two reBot arms), openarm, yam. Omit to guess from the hardware." },
      side:{ type:"string", enum:["left","right"], description:"OpenArm only: which arm this is (required, or LeRobot limits every joint to a few degrees)" }, arms:{ type:"object", properties:{ left:{ type:"object", properties:{ port:{ type:"string" }, motor:{ type:"string", enum:["rs","dm"] }, leader_port:{ type:"string" } } }, right:{ type:"object", properties:{ port:{ type:"string" }, motor:{ type:"string", enum:["rs","dm"] }, leader_port:{ type:"string" } } } }, description:"two reBot arms only: {\"left\": {\"port\": \"can4\", \"motor\": \"rs\", \"leader_port\": \"/dev/ttyUSB0\"}, \"right\": {\"port\": \"/dev/ttyACM0\", \"motor\": \"dm\", \"leader_port\": \"/dev/ttyUSB1\"}}. motor: rs = RobStride on CAN, dm = Damiao on USB (guessed from the port if left out). Only the parts the user or detect_hardware gave." }, 
      follower_port:{ type:"string", description:"the follower arm's port (/dev/... or can0), only if known" },
      leader_port:{ type:"string", description:"the leader arm's port, e.g. the one that disappeared when the user unplugged the leader" },
      robot_id:{ type:"string", description:"calibration name of the follower (default: the existing one, else my_<robot>_follower)" },
      leader_id:{ type:"string", description:"calibration name of the leader" },
      cameras:{ type:"object", additionalProperties:{ type:"string" }, description:"camera name -> device, e.g. {\"front\": \"/dev/video2\", \"wrist\": \"/dev/video4\"}; omit to use the external cameras in order" },
      task:{ type:"string", description:"the task to record, in one sentence, e.g. 'pick up the marker and put it in the cup'" },
      episodes:{ type:"integer", description:"how many demonstrations to record (default 20)" },
      dataset_name:{ type:"string", description:"folder name for the recordings" },
      new_arm:{ type:"boolean", description:"true for a newly assembled arm whose motors have no ids yet" } } } },
  { name:"robot_run", description:"MOVES THE REAL ARM. action = teleoperate (the follower copies the leader arm, for 'seconds'), record (record 'episodes' demonstrations of 'task' with the leader arm into a local dataset), or run_policy (a trained policy from 'run' drives the arm by itself for 'seconds'). Works out ports, calibration and cameras like setup_robot. ALWAYS TWO CALLS: the first call (no confirm_code) starts NOTHING; it returns the command, what will move and safety lines, and shows a 4-digit confirm code on this computer's SCREEN (you do not see it; only if no screen is available is it in the result as confirm_code). Show what will move and ask the user to type 'go' and the code. Call again with the SAME arguments plus confirm_code ONLY with the digits the user typed in their own message; never guess, invent or reuse a code. Never ask for 'task' to be guessed: the user gives it. If it returns do_first, those steps need the user (calibration by hand, sudo, plugging in). One job at a time; stop_job stops the arm.",
    inputSchema:{ type:"object", properties:{
      action:{ type:"string", enum:["teleoperate","record","run_policy"] },
      confirm_code:{ type:"string", description:"the code from the first call, only after the user typed it in the chat" },
      robot:{ type:"string", description:"so101, so100, koch, omx, rebot_dm, rebot_rs, rebot_bi (two reBot arms), openarm, yam, or the user's words; omit to use what is plugged in (or the policy's robot)" },
      task:{ type:"string", description:"record / run_policy: the task in one sentence, e.g. 'put the marker in the cup'" },
      episodes:{ type:"integer", description:"record: number of demonstrations (default 20)" },
      episode_seconds:{ type:"integer", description:"record: seconds per demonstration (default 30)" },
      reset_seconds:{ type:"integer", description:"record: seconds between demonstrations to reset the scene (default 15)" },
      seconds:{ type:"integer", description:"teleoperate (default 60) or run_policy (default 30): how long the arm moves" },
      run:{ type:"string", description:"run_policy: the training run; omit for the latest" },
      dataset_name:{ type:"string", description:"record: folder name under ~/lerobot-data (default from robot and task); an existing one is added to" },
      cameras:{ type:"object", additionalProperties:{ type:"string" }, description:"{name: device}, e.g. {\"front\": \"/dev/video2\", \"wrist\": \"/dev/video4\"}; a policy needs the camera names it was trained with" },
      side:{ type:"string", enum:["left","right"], description:"OpenArm only: which arm this is (required, or LeRobot limits every joint to a few degrees)" }, arms:{ type:"object", properties:{ left:{ type:"object", properties:{ port:{ type:"string" }, motor:{ type:"string", enum:["rs","dm"] }, leader_port:{ type:"string" } } }, right:{ type:"object", properties:{ port:{ type:"string" }, motor:{ type:"string", enum:["rs","dm"] }, leader_port:{ type:"string" } } } }, description:"two reBot arms only: {\"left\": {\"port\": \"can4\", \"motor\": \"rs\", \"leader_port\": \"/dev/ttyUSB0\"}, \"right\": {\"port\": \"/dev/ttyACM0\", \"motor\": \"dm\", \"leader_port\": \"/dev/ttyUSB1\"}}. motor: rs = RobStride on CAN, dm = Damiao on USB (guessed from the port if left out). Only the parts the user or detect_hardware gave." }, follower_port:{ type:"string" }, leader_port:{ type:"string" }, robot_id:{ type:"string" }, leader_id:{ type:"string" } }, required:["action"] } },
  { name:"robot_status", description:"What the arm job (teleoperate, record, run_policy) is doing: running or finished, which episode is being recorded, episodes saved, and the error if it failed.",
    inputSchema:{ type:"object", properties:{ name:{ type:"string", description:"job name from robot_run; omit for the latest" } } } },
  { name:"sim_check", description:"SIMULATION SAFETY CHECK before the arm moves. Replays a trained policy's actions (saved by evaluate_policy) or a recorded episode on the robot in simulation, frame by frame: every target inside the joint ranges the human demonstrated, no sudden jumps, speed, and on the robot's URDF (pinocchio) joint limits, self-collision and the table. The URDF checks are only trusted when the human's own recordings pass them (twin agreement); otherwise they are reported as not trusted. Returns PASS / WARN / FAIL with a PICTURE. robot_run run_policy refuses to start until the run has a check that did not FAIL. Nothing moves.",
    inputSchema:{ type:"object", properties:{ run:{ type:"string", description:"training run to check (omit for the latest); evaluate_policy must have run first" },
      dataset:{ type:"string", description:"instead of a run: a dataset whose recorded episode to check" },
      episode:{ type:"integer", description:"with dataset: the episode (default the first)" },
      robot:{ type:"string", description:"only with dataset: the robot (so101, so100, rebot_dm, rebot_rs, openarm, yam)" },
      side:{ type:"string", enum:["left","right"], description:"OpenArm only" } } } },
  { name:"find_leader", description:"Tells the follower and the leader arm apart when both boards look the same (SO-100/101, Koch): READS ONLY, nothing moves. Before calling, ask the user to move ONLY the leader arm (the one moved by hand) slowly, several joints, and to keep moving it; call when they say they are moving it. It watches for 'seconds' which board's motors move and remembers the answer for those two boards.",
    inputSchema:{ type:"object", properties:{
      robot:{ type:"string", description:"omit to use what is plugged in" },
      seconds:{ type:"integer", description:"how long to watch (default 10)" } } } },
  { name:"calibrate_arm", description:"Calibrates one arm (SO-100/101, Koch) here in the chat with lerobot-calibrate; the user moves the arm BY HAND, its torque is off and nothing moves by itself. step start: begins (tell the user first that the arm goes limp: hold it or let it rest); it returns phase 'middle' and tell_user. step next: ONLY after the user says they did what tell_user asked ('ready' after the middle pose, 'done' after moving every joint end to end); never call next on your own. step status: where it is and each joint's range so far. Always show tell_user to the user in your words. One arm at a time: follower first, then the leader. stop_job cancels (nothing saved).",
    inputSchema:{ type:"object", properties:{
      arm:{ type:"string", enum:["follower","leader"] },
      step:{ type:"string", enum:["start","next","status"] },
      robot:{ type:"string", description:"omit to use what is plugged in" },
      follower_port:{ type:"string" }, leader_port:{ type:"string" },
      force:{ type:"boolean", description:"next: finish even though a joint hardly moved (only if the user insists)" } },
      required:["arm","step"] } },
  { name:"gpu_status", description:"GPU name and free memory, and whether a job is running.", inputSchema:{ type:"object", properties:{} } },
  { name:"stop_job", description:"CALL THIS FIRST AND AT ONCE when the user says stop, kill, halt, abort, freeze, enough, emergency or no while anything runs; do not check robot_status first. Stops the running job: training, evaluation, or an arm job (teleoperate, record, run_policy: the arm stops, a recording keeps the episodes already saved).", inputSchema:{ type:"object", properties:{} } },
];

function withImage(r){
  if (!r || r.error || !r.image_png_base64) return r;
  const img = r.image_png_base64; delete r.image_png_base64;
  return { __content: [ { type:"text", text: JSON.stringify(r, null, 1) }, { type:"image", data: img, mimeType:"image/png" } ] };
}

async function call(name, a){
  a = a || {};
  if (name==="describe_robot") return withImage(await api("POST","/robot", { dataset:a.dataset }, 900000));
  if (name==="recommend_policy") return api("POST","/recommend", keep({ dataset:a.dataset, goal:a.goal }), 900000);
  if (name==="train_policy") return api("POST","/train", keep({ dataset:a.dataset, policy:a.policy, steps:a.steps, batch_size:a.batch_size, max_side:a.max_side }), 900000);
  if (name==="training_status"){ const t = await api("GET","/training"+(a.run ? "?run="+encodeURIComponent(a.run) : "")); if (t.loss_curve) { const c=t.loss_curve; t.loss_points = c.length; delete t.loss_curve; } return t; }
  if (name==="evaluate_policy") return withImage(await api("POST","/evaluate", keep({ run:a.run }), 1900000));
  if (name==="list_runs") return api("GET","/runs");
  if (name==="deploy_command") return api("GET","/deploy"+(a.run ? "?run="+encodeURIComponent(a.run) : ""));
  if (name==="robot_help") return api("GET","/help?q="+encodeURIComponent(a.problem||""));
  if (name==="policy_catalog") return api("GET","/policies");
  if (name==="robot_run") return api("POST","/robot_run", keep({ action:a.action, confirm_code:a.confirm_code, robot:a.robot, task:a.task, episodes:a.episodes,
    episode_seconds:a.episode_seconds, reset_seconds:a.reset_seconds, seconds:a.seconds, run:a.run, dataset_name:a.dataset_name, cameras:a.cameras,
    follower_port:a.follower_port, leader_port:a.leader_port, robot_id:a.robot_id, leader_id:a.leader_id, side:a.side, arms:a.arms }), 300000);
  if (name==="robot_status") return api("GET","/robot_status"+(a.name ? "?name="+encodeURIComponent(a.name) : ""));
  if (name==="gpu_status") return api("GET","/status");
  if (name==="sim_check") return withImage(await api("POST","/sim_check", keep({ run:a.run, dataset:a.dataset, episode:a.episode, robot:a.robot, side:a.side }), 900000));
  if (name==="detect_hardware") return withImage(await api("POST","/hardware", keep({ probe:a.probe, robot:a.robot }), 180000));
  if (name==="setup_robot") return api("POST","/setup", keep({ robot:a.robot, side:a.side, arms:a.arms, follower_port:a.follower_port, leader_port:a.leader_port, robot_id:a.robot_id,
    leader_id:a.leader_id, cameras:a.cameras, task:a.task, episodes:a.episodes, dataset_name:a.dataset_name, new_arm:a.new_arm }), 180000);
  if (name==="stop_job") return api("POST","/stop",{});
  if (name==="find_leader") return api("POST","/find_leader", keep({ robot:a.robot, seconds:a.seconds }), 180000);
  if (name==="calibrate_arm") return api("POST","/calibrate", keep({ arm:a.arm, step:a.step, robot:a.robot, follower_port:a.follower_port, leader_port:a.leader_port, force:a.force }), 120000);
  return { error:"unknown tool "+name };
}

// Ready-made prompts (MCP prompts): the app can list them so the user picks one instead of typing.
const PROMPTS = [
  ["setup_my_arm", "Set up my arm", "My arm is connected. Set it up and tell me the next step."],
  ["whats_connected", "What is connected", "What is connected to this computer?"],
  ["show_cameras", "Show the cameras", "Show me the camera pictures."],
  ["find_leader", "Which arm is the leader", "Find which arm is the leader. I am moving it now."],
  ["calibrate", "Calibrate my arm", "Calibrate my arm here in the chat."],
  ["first_move", "First move with the leader", "Do the first move with the leader arm."],
  ["record", "Record demonstrations", "Record {episodes} episodes of: {task}", [["task","What the arm should do, in one sentence",true],["episodes","How many episodes (20 for a first try, 50 for a good policy)",false]]],
  ["recording_status", "How is the recording going", "How is the recording going?"],
  ["check_dataset", "Check the recording", "Check the dataset I just recorded."],
  ["train", "Train a policy", "Train a policy on it."],
  ["training_status", "How is training going", "How is the training going?"],
  ["sim_check", "Check the policy in simulation", "Check the trained policy in simulation."],
  ["run_policy", "Run the policy on the arm", "Run the trained policy on the arm for 30 seconds."],
  ["whole_loop", "Everything in one prompt", "My arm and camera are connected. Set it up, record {episodes} episodes of \"{task}\", train a policy, and run it on the arm.", [["task","What the arm should do, in one sentence",true],["episodes","How many episodes",false]]],
  ["help_follower", "Follower does not copy the leader", "The follower is not copying the leader. What should I do?"],
  ["stop", "Stop the arm", "Stop"],
];
const promptList = () => PROMPTS.map(([name, title, , args]) => ({ name, title, description: title, ...(args ? { arguments: args.map(([n, d, r]) => ({ name: n, description: d, required: r })) } : {}) }));
const promptGet = (name, a = {}) => {
  const p = PROMPTS.find(x => x[0] === name); if (!p) return null;
  const text = p[2].replace("{task}", a.task || "<your task>").replace("{episodes}", a.episodes || "20");
  return { description: p[1], messages: [{ role: "user", content: { type: "text", text } }] };
};

const send = o => process.stdout.write(JSON.stringify(o)+"\n");
let buf="";
process.stdin.on("data", async d => {
  buf += d.toString(); let i;
  while((i = buf.indexOf("\n")) >= 0){
    const line = buf.slice(0,i).trim(); buf = buf.slice(i+1);
    if(!line) continue;
    let m; try{ m = JSON.parse(line); }catch{ continue; }
    const { id, method, params } = m;
    if(method==="initialize") send({jsonrpc:"2.0",id,result:{protocolVersion:"2024-11-05",capabilities:{tools:{},prompts:{}},serverInfo:{name:"embodied-trainer",version:"0.4.0"}}});
    else if(method==="tools/list") send({jsonrpc:"2.0",id,result:{tools: TOOLS}});
    else if(method==="tools/call"){
      const r = await call(params&&params.name, params&&params.arguments);
      if (r && r.__content) send({jsonrpc:"2.0",id,result:{content:r.__content}});
      else send({jsonrpc:"2.0",id,result:{content:[{type:"text",text: JSON.stringify(r, null, 1)}], isError: !!(r && r.error)}}); }
    else if(method==="prompts/list") send({jsonrpc:"2.0",id,result:{prompts: promptList()}});
    else if(method==="prompts/get"){ const g = promptGet(params&&params.name, (params&&params.arguments)||{});
      if (g) send({jsonrpc:"2.0",id,result:g}); else send({jsonrpc:"2.0",id,error:{code:-32602,message:"unknown prompt"}}); }
    else if(method==="ping") send({jsonrpc:"2.0",id,result:{}});
    else if(method && method.startsWith("notifications/")){ }
    else if(id!==undefined) send({jsonrpc:"2.0",id,error:{code:-32601,message:"method not found: "+method}});
  }
});
process.stdin.on("end", ()=>process.exit(0));
process.stdin.resume();

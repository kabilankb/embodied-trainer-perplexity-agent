#!/usr/bin/env python3
"""Check the plugin against the MCP server (no GPU needed).

Each skill's front-matter name must match its folder, plugin.json must be valid, every name a
skill writes in backticks must be an MCP tool or a known result field, and every MCP tool must
appear in at least one skill.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MCP = (ROOT / "mcp/trainer-mcp.mjs").read_text()
tools = set(re.findall(r'\{ name:"([a-z_]+)"', MCP))
fail = 0
used = set()
fields = {"robot_type", "memory_was", "estimated_minutes", "before_you_run", "mean_percent_of_range",
          "error_vs_standing_still", "worst_joint", "percent_of_range", "if_arm_stood_still",
          "fits_now", "can_start_from_agent", "next_step", "dataset_folder", "in_use_by", "leader_port",
          "robots_this_could_be", "changes_since_last_look", "ports_unplugged", "new_arm",
          "confirm_code", "policy_actions", "what_will_move", "ask_user", "do_first", "episode_seconds", "reset_seconds", "run_policy",
          "code_shown_on_screen", "wrong_code", "tell_user", "too_small", "phase", "arm", "step", "found", "seconds", "force"}
# LeRobot types, config options and repo names a skill may mention in backticks
fields |= {"omx_follower", "omx_leader", "open_manipulator", "joint_directions"}

fields |= set(json.loads((ROOT / "server/robots.json").read_text())["robots"])   # robot keys, e.g. rebot_dm

pj = json.loads((ROOT / "plugin/plugin.json").read_text())
for k in ("name", "display_name", "version", "description", "license"):
    if not pj.get(k):
        print(f"FAIL  plugin.json: no {k}"); fail = 1

for d in sorted(p for p in (ROOT / "plugin/skills").iterdir() if p.is_dir()):
    text = (d / "SKILL.md").read_text()
    m = re.match(r"---\nname: ([\w-]+)\ndescription: (.+?)\n---\n", text, re.S)
    if not m or m.group(1) != d.name:
        print(f"FAIL  {d.name}: front-matter name does not match the folder"); fail = 1; continue
    named = set(re.findall(r"`([a-z]+_[a-z_]+)`", text))
    unknown = sorted(named - tools - fields)
    used |= named & tools
    if unknown:
        print(f"FAIL  {d.name}: names that are neither a tool nor a known field: {unknown}"); fail = 1
    else:
        print(f"PASS  skill {d.name}: {len(named & tools)} tools named, all real")
missing = sorted(tools - used)
if missing:
    print(f"FAIL  tools no skill mentions: {missing}"); fail = 1
else:
    print(f"PASS  all {len(tools)} MCP tools are covered by the skills")
sys.exit(fail)

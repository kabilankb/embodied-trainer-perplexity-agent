#!/usr/bin/env python3
"""Embodied Perplexity Agent in the terminal: the same tools and skills as the Perplexity plugin, without the app.

    python3 tools/chat.py                    chat
    python3 tools/chat.py "what robot is kabilanKB/marker_dataset?"     one request, then keep chatting

The model is the local one Perplexity serves (vLLM on 127.0.0.1:18080, so the Perplexity app must be open
for the model to be loaded), or any OpenAI-style server given by CHAT_URL / CHAT_MODEL. The tools are the
embodied-trainer MCP server (mcp/trainer-mcp.mjs, which needs server/start.sh running).

Safety, on top of the server's own confirm code:
  - robot_run with a confirm_code is only sent if that code appears in YOUR last message;
  - /stop stops any running job at once, without asking the model;
  - Ctrl+C while the model or a tool is working returns to the prompt; Ctrl+C or Ctrl+D at the prompt quits.
Standard library only. Nothing is uploaded.
"""
import json
import os
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
URL = os.environ.get("CHAT_URL", "http://127.0.0.1:18080/v1").rstrip("/")
MAX_ROUNDS = 16
G, D, B, R, X = "\033[32m", "\033[2m", "\033[1m", "\033[31m", "\033[0m"


class MCP:
    def __init__(self):
        node = os.environ.get("NODE", "node")
        self.p = subprocess.Popen([node, str(ROOT / "mcp" / "trainer-mcp.mjs")], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, text=True, bufsize=1, env={**os.environ})
        self.n = 0
        self.req("initialize", {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "chat.py", "version": "1"}})
        self.p.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")
        self.tools = self.req("tools/list", {})["tools"]

    def req(self, method, params):
        self.n += 1
        self.p.stdin.write(json.dumps({"jsonrpc": "2.0", "id": self.n, "method": method, "params": params}) + "\n")
        self.p.stdin.flush()
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise SystemExit("the MCP server stopped")
            m = json.loads(line)
            if m.get("id") == self.n:
                if "error" in m:
                    raise RuntimeError(m["error"].get("message"))
                return m["result"]

    def call(self, name, args):
        res = self.req("tools/call", {"name": name, "arguments": args})
        text, pics = [], 0
        for c in res.get("content", []):
            if c.get("type") == "text":
                text.append(c["text"])
            elif c.get("type") == "image":
                pics += 1
        out = "\n".join(text)
        if pics:
            out += f"\n[{pics} picture(s) returned; this terminal cannot show them to the model, so do not describe them. The saved file paths are in the result.]"
        return out


def post(path, body):
    req = urllib.request.Request(URL + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


def model_name():
    if os.environ.get("CHAT_MODEL"):
        return os.environ["CHAT_MODEL"]
    try:
        with urllib.request.urlopen(URL + "/models", timeout=10) as r:
            return json.loads(r.read())["data"][0]["id"]
    except Exception as e:
        raise SystemExit(f"no model at {URL} ({e}). Open the Perplexity app so it loads the local model, or set CHAT_URL.")


def system_prompt():
    skills = sorted((ROOT / "plugin" / "skills").glob("*/SKILL.md"))
    body = []
    for f in skills:
        t = f.read_text()
        body.append(f"=== SKILL {f.parent.name} ===\n" + re.sub(r"^---\n.*?\n---\n", "", t, flags=re.S))
    return ("You are the Embodied Perplexity Agent, running in a terminal on the user's machine. Use the tools; one tool "
            "call per step. Follow the skills below exactly; choose the skill that fits the request. Answer in plain "
            "text (the terminal shows no tables wider than 100 characters well; short tables are fine).\n\n" + "\n\n".join(body))


def tools_for_model(mcp):
    return [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                              "parameters": t.get("inputSchema") or {"type": "object", "properties": {}}}}
            for t in mcp.tools]


def turn(mcp, model, tools, msgs, user_text):
    msgs.append({"role": "user", "content": user_text})
    for _ in range(MAX_ROUNDS):
        r = post("/chat/completions", {"model": model, "messages": msgs, "tools": tools, "temperature": 0.2, "max_tokens": 4000})
        m = r["choices"][0]["message"]
        calls = m.get("tool_calls") or []
        msgs.append({"role": "assistant", "content": m.get("content") or "", **({"tool_calls": calls} if calls else {})})
        if m.get("content"):
            print(f"\n{B}agent>{X} {m['content'].strip()}\n")
        if not calls:
            return
        for c in calls:
            name = c["function"]["name"]
            try:
                args = json.loads(c["function"].get("arguments") or "{}")
            except ValueError:
                args = {}
            print(f"{D}  -> {name} {json.dumps(args)[:200]}{X}")
            code = str(args.get("confirm_code") or "")
            if name == "robot_run" and code and code not in user_text:
                out = json.dumps({"error": f"refused by the terminal: the confirm code {code} was not typed by the user in their last message. Ask the user to type it."})
            else:
                try:
                    out = mcp.call(name, args)
                except KeyboardInterrupt:
                    out = json.dumps({"error": "interrupted by the user"})
            short = out if len(out) < 400 else out[:400] + " ..."
            print(f"{D}  <- {short}{X}")
            msgs.append({"role": "tool", "tool_call_id": c["id"], "content": out[:60000]})
    print(f"{R}stopped after {MAX_ROUNDS} tool calls in one turn{X}")


def main():
    model = model_name()
    mcp = MCP()
    tools = tools_for_model(mcp)
    msgs = [{"role": "system", "content": system_prompt()}]
    print(f"{G}Embodied Perplexity Agent{X} in the terminal: model {model}, {len(tools)} tools. "
          f"/stop stops the arm or any job, /quit quits.")
    first = " ".join(sys.argv[1:]).strip()
    while True:
        try:
            text = first or input(f"{B}you>{X} ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        first = ""
        if not text:
            continue
        if text in ("/quit", "/exit"):
            break
        if text == "/stop":
            print(mcp.call("stop_job", {}))
            continue
        try:
            turn(mcp, model, tools, msgs, text)
        except KeyboardInterrupt:
            print(f"\n{R}interrupted{X} (a job that already started keeps running: /stop stops it)")
        except Exception as e:
            print(f"{R}error: {type(e).__name__}: {e}{X}")
    mcp.p.terminate()


if __name__ == "__main__":
    main()

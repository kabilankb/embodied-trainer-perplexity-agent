#!/usr/bin/env bash
# One-command setup for the Embodied Trainer Perplexity Agent.
#
#   ./setup.sh            install LeRobot in .venv, register the MCP server in Perplexity,
#                         build the plugin zip (dist/embodied-trainer-plugin.zip), check it
#   ./setup.sh --service  also run the trainer server as a systemd user service (starts at login)
#   ./setup.sh --check    only check what is installed; change nothing
#
# Needs: uv (https://docs.astral.sh/uv/), node 18+, ffmpeg, an NVIDIA GPU. No sudo.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"
export PATH="$HOME/.local/bin:$HOME/.local/node/bin:$PATH"
MODE="${1:-}"
ok()   { printf '  \033[32mok\033[0m    %s\n' "$*"; }
miss() { printf '  \033[31mmissing\033[0m %s\n' "$*"; }
step() { printf '\n== %s\n' "$*"; }

step "Tools"
NODE="$(command -v node || true)"
for t in node ffmpeg nvidia-smi; do
  if command -v "$t" >/dev/null; then ok "$t"; else miss "$t"; [ "$MODE" = --check ] || [ "$t" = nvidia-smi ] || exit 1; fi
done

step "LeRobot environment (.venv)"
if [ -x .venv/bin/python ] && .venv/bin/python -c "import lerobot" 2>/dev/null; then
  ok "lerobot $(.venv/bin/python -c 'import importlib.metadata as m; print(m.version("lerobot"))')"
elif [ "$MODE" = --check ]; then
  miss "lerobot in .venv"
else
  command -v uv >/dev/null || { miss "uv (needed to install LeRobot): https://docs.astral.sh/uv/"; exit 1; }
  uv venv --python 3.12 .venv
  uv pip install --python .venv/bin/python "lerobot[smolvla,dataset,training,feetech,dynamixel,damiao,robstride,rebot,openarms,yam]==0.7.1" matplotlib pandas pyarrow
  ok "installed"
fi
if [ -x .venv/bin/python ]; then
  .venv/bin/python - <<'PY' || true
import torch
print("  ok    torch", torch.__version__, "| CUDA:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NOT AVAILABLE")
PY
fi

step "Perplexity MCP server entry"
found=0
for cfg in "$HOME"/.pplx/users/*/config.toml; do
  [ -f "$cfg" ] || continue
  found=1
  if grep -q '^\[mcp_servers.embodied-trainer\]' "$cfg"; then
    ok "already in $cfg"
  elif [ "$MODE" = --check ]; then
    miss "not in $cfg"
  else
    cp "$cfg" "$cfg.bak-$(date +%Y%m%d-%H%M%S)"
    printf '\n[mcp_servers.embodied-trainer]\ncommand = "%s"\nargs = ["%s/mcp/trainer-mcp.mjs"]\n' "$NODE" "$HERE" >> "$cfg"
    ok "added to $cfg (backup saved next to it)"
  fi
done
[ "$found" = 1 ] || miss "no Perplexity config found (~/.pplx/users/*/config.toml): open Perplexity once, or add the server in Settings > MCP servers: command $NODE, argument $HERE/mcp/trainer-mcp.mjs"

step "Plugin (skill)"
if [ "$MODE" != --check ]; then
  mkdir -p dist
  rm -f dist/embodied-trainer-plugin.zip
  (cd plugin && zip -qr ../dist/embodied-trainer-plugin.zip plugin.json skills)
  ok "dist/embodied-trainer-plugin.zip"
fi
python3 tools/check_plugin.py

if [ "$MODE" = --service ]; then
  step "systemd user service"
  WORKERS="${TRAINER_WORKERS:-}"
  if [ -z "$WORKERS" ]; then
    # Unified-memory machines (DGX Spark / GB10) share RAM with the local model: use fewer data workers.
    if nvidia-smi --query-gpu=memory.total --format=csv,noheader 2>/dev/null | grep -q 'N/A'; then WORKERS=2; else WORKERS=6; fi
  fi
  mkdir -p "$HOME/.config/systemd/user"
  cat > "$HOME/.config/systemd/user/embodied-trainer.service" <<EOF
[Unit]
Description=Embodied Trainer agent server (127.0.0.1:5581)

[Service]
Environment=TRAINER_WORKERS=$WORKERS
ExecStart=$HERE/server/start.sh
Restart=on-failure

[Install]
WantedBy=default.target
EOF
  systemctl --user daemon-reload
  systemctl --user enable --now embodied-trainer.service
  ok "embodied-trainer.service enabled (TRAINER_WORKERS=$WORKERS)"
fi

step "Trainer server"
if curl -s -m 3 http://127.0.0.1:5581/status >/dev/null; then ok "running on 127.0.0.1:5581"
else miss "not running: start it with  server/start.sh  (or ./setup.sh --service)"; fi

cat <<EOF

Next:
  1. Fully quit Perplexity (tray icon > Quit) and open it again, so it loads the MCP server.
  2. Settings > Plugins > upload dist/embodied-trainer-plugin.zip
  3. New chat, local model, ask: "What robot is <user/dataset> recorded on, and which policy should I train?"
EOF

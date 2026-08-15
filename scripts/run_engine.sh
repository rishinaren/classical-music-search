#!/usr/bin/env bash
#
# Launch the RocketRide engine with this workspace's local_nodes/ on its path.
#
# FALLBACK PATH. Normally the IDE extension runs the engine for you: its
# "Local" connection mode passes rocketride.development.local.engineArgs
# through to the engine subprocess, so setting that to
#   --node_path=<this directory>
# gives you the custom nodes AND the canvas, tracing and error views. That is
# already configured in the user settings; see README.md.
#
# Use this script when there is no extension in the loop -- headless runs, CI,
# or debugging engine startup directly. Note it pins a fixed port, whereas the
# extension starts the engine with --port=0 and rewrites ROCKETRIDE_URI in .env
# to whatever port was actually assigned.
#
# Usage:
#   scripts/run_engine.sh            # foreground
#   scripts/run_engine.sh --port 5565
#   scripts/run_engine.sh --public          # bind 0.0.0.0, reachable on the LAN
#
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PORT=5565
# localhost binds only this machine. 0.0.0.0 makes the engine reachable from
# other hosts, which is what lets a RocketRide client elsewhere connect in
# onprem mode and see the same canvas, FLOW and TRACE views.
HOST=localhost

while [[ $# -gt 0 ]]; do
	case "$1" in
		--port) PORT="$2"; shift 2 ;;
		--host) HOST="$2"; shift 2 ;;
		--public) HOST=0.0.0.0; shift ;;
		*) echo "unknown argument: $1" >&2; exit 2 ;;
	esac
done

# --- locate the engine binary --------------------------------------------------
# The extension downloads a prebuilt engine to a per-user directory. We reuse
# that binary rather than building the C++ engine from source.
SUPPORT_DIR="$HOME/Library/Application Support/RocketRide"
ENGINE=""

if [[ -n "${ROCKETRIDE_ENGINE:-}" && -x "${ROCKETRIDE_ENGINE}" ]]; then
	ENGINE="${ROCKETRIDE_ENGINE}"
elif [[ -d "$SUPPORT_DIR" ]]; then
	# Newest first, so an upgraded engine wins automatically.
	ENGINE="$(find "$SUPPORT_DIR" -type f -name 'engine' -perm -u+x -print0 2>/dev/null \
		| xargs -0 ls -t 2>/dev/null | head -1 || true)"
fi

if [[ -z "$ENGINE" ]]; then
	cat >&2 <<'EOF'
No RocketRide engine binary found.

Install one first — either is fine:

  1. IDE extension (recommended)
     Open the RocketRide extension, choose "Deploy a server" -> "Local".
     It downloads a prebuilt engine to:
       ~/Library/Application Support/RocketRide
     Then re-run this script, which launches THAT binary with --node_path so
     the custom nodes are visible. Leave the extension connected in "onprem"
     mode pointing at this process, not in "Local" mode.

  2. Docker
     docker pull ghcr.io/rocketride-org/rocketride-engine:latest
     Note: the container needs local_nodes/ mounted, and PyTorch inside a
     Linux container on Apple Silicon gets no MPS, so CLAP falls back to CPU
     and ingest is several times slower.

Or point this script straight at a binary:
  ROCKETRIDE_ENGINE=/path/to/engine scripts/run_engine.sh
EOF
	exit 1
fi

# --- preflight -----------------------------------------------------------------
if ! command -v ffmpeg >/dev/null 2>&1; then
	echo "ffmpeg not found — clap_embed decodes every track with it. brew install ffmpeg" >&2
	exit 1
fi

for required in vocab/facets.json vocab/calibration.json corpus/seed.json; do
	if [[ ! -f "$PROJECT_DIR/$required" ]]; then
		echo "missing $required — see README.md for how to regenerate it" >&2
		exit 1
	fi
done

mkdir -p "$PROJECT_DIR/.scratch" "$PROJECT_DIR/.models"

echo "engine    : $ENGINE"
echo "node_path : $PROJECT_DIR"
echo "host      : $HOST"
echo "port      : $PORT"
echo
echo "Custom nodes it will load from local_nodes/:"
for node in "$PROJECT_DIR"/local_nodes/*/; do
	name="$(basename "$node")"
	[[ "$name" == _* || "$name" == .* ]] && continue
	echo "  - $name"
done
echo
echo "Connect the IDE extension in 'onprem' mode to http://localhost:$PORT"
echo "(onprem needs no API key). Then open pipelines/*.pipe on the canvas."
echo

# The extension spawns:
#   engine --autoterm ./ai/eaas.py --host=localhost --port=0 [extra args]
#
# ./ai/eaas.py is the app the engine hosts and is NOT optional -- without it
# the process never serves the API. It is resolved relative to the engine's own
# directory, so we cd there first, matching the extension's cwd:dirname(engine).
#
# --autoterm is deliberately OMITTED here. It makes the engine exit as soon as
# stdin closes, which is correct for a child of the IDE but kills a standalone
# launch immediately ("[17MB] stdin closed - immediate exit").
#
# --node_path takes the directory CONTAINING local_nodes/, not local_nodes/
# itself; the folder name is required and the nodes import as local_nodes.<name>.
cd "$(dirname "$ENGINE")"
exec "$ENGINE" ./ai/eaas.py --host="$HOST" --port="$PORT" --node_path="$PROJECT_DIR"

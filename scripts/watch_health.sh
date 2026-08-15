#!/usr/bin/env bash
# Run a health check every INTERVAL seconds while an ingest driver is alive,
# then one final check. Results append to INGEST_HEALTH.log, and the verbatim
# chat transcript is re-exported each cycle so TRANSCRIPT.txt stays current.
#
# Usage: scripts/watch_health.sh [interval_seconds]
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
INTERVAL="${1:-300}"

while pgrep -f "scripts/ingest.py" >/dev/null 2>&1; do
	.venv/bin/python scripts/health_check.py --quiet
	# keep the verbatim chat transcript current as the session continues
	.venv/bin/python scripts/export_transcript.py >/dev/null 2>&1
	sleep "$INTERVAL"
done

# One final check after the driver exits, so the log records the end state.
.venv/bin/python scripts/health_check.py --quiet
.venv/bin/python scripts/export_transcript.py >/dev/null 2>&1
echo "watcher finished at $(date)" >> /tmp/watch_health.log

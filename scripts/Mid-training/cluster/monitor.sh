#!/usr/bin/env bash
# Invoke once per task ID and log from the executor report.
set -euo pipefail
exec python3 "$HOME/.gemini/config/plugins/carbon/skills/carbon-astra/scripts/cluster_monitor.py" \
    --slurm-job "$1" --log-file "$2" --status-file "$2.status.json" --poll-seconds 60

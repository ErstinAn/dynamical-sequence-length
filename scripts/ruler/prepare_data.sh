#!/usr/bin/env bash
set -euo pipefail
: "${RULER_ROOT:?Run setup_ruler.sh first}"
export NLTK_DATA="$RULER_ROOT/nltk_data" TOKENIZERS_PARALLELISM=false
exec "$RULER_ROOT/venv-data/bin/python" -u "$(dirname "$0")/prepare_data.py" "$@"

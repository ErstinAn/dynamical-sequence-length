#!/usr/bin/env bash
# One-time setup in $RULER_ROOT: NVIDIA RULER at a pinned commit, a small venv for its data and
# scoring scripts, NLTK punkt, and the Paul Graham essay haystack (niah_multivalue).
# Usage: RULER_ROOT=/path/to/ruler_work scripts/ruler/setup_ruler.sh
set -euo pipefail
: "${RULER_ROOT:?Set RULER_ROOT to a persistent work folder}"
RULER_COMMIT="${RULER_COMMIT:-db43f92ff634bbce1c33d1fb15858aec4bba509a}"
PY="${SETUP_PYTHON:-python3}"   # Python >= 3.9 for the venv
mkdir -p "$RULER_ROOT"
[[ -d "$RULER_ROOT/RULER/.git" ]] || git clone https://github.com/NVIDIA/RULER.git "$RULER_ROOT/RULER"
git -C "$RULER_ROOT/RULER" checkout -q "$RULER_COMMIT"
[[ -x "$RULER_ROOT/venv-data/bin/python" ]] || "$PY" -m venv "$RULER_ROOT/venv-data"
"$RULER_ROOT/venv-data/bin/pip" install -q transformers tokenizers nltk wonderwords tenacity \
    html2text beautifulsoup4 pyyaml numpy tqdm pandas
NLTK_DATA="$RULER_ROOT/nltk_data" "$RULER_ROOT/venv-data/bin/python" -c \
    "import nltk; nltk.download('punkt', quiet=True); nltk.download('punkt_tab', quiet=True)"
ESSAY="$RULER_ROOT/RULER/scripts/data/synthetic/json/PaulGrahamEssays.json"
if [[ ! -s "$ESSAY" ]]; then
    (cd "$(dirname "$ESSAY")" && "$RULER_ROOT/venv-data/bin/python" download_paulgraham_essay.py)
fi
sha256sum "$ESSAY"
echo "RULER $(git -C "$RULER_ROOT/RULER" rev-parse HEAD) ready in $RULER_ROOT"

#!/usr/bin/env bash
# Only generation and the independent scoring check need this environment.
set -euo pipefail
: "${RULER_ROOT:?Set RULER_ROOT to a persistent work folder}"
mkdir -p "$RULER_ROOT"
root=$(realpath "$RULER_ROOT")
checkout=$root/RULER
commit=db43f92ff634bbce1c33d1fb15858aec4bba509a
[[ -d "$checkout/.git" ]] || git clone https://github.com/NVIDIA/RULER.git "$checkout"
git -C "$checkout" checkout --detach "$commit"
cd "$checkout/scripts/data/synthetic/json"
fetch() {
    if [[ ! -s $1 ]]; then
        curl --retry 3 --fail --silent --show-error --location "$2" -o "$1.part"
        mv "$1.part" "$1"
    fi
}
# git without git-lfs leaves a pointer in place of the CWE vocabulary.
if grep -q '^version https://git-lfs' english_words.json; then
    fetch english_words.download "https://media.githubusercontent.com/media/NVIDIA/RULER/$commit/scripts/data/synthetic/json/english_words.json"
    mv english_words.download english_words.json
fi
echo "affcd6d45fdf3cc843d585c99c97ad615094e760e6c4756b654bab6c73bc2eca  english_words.json" | sha256sum -c -
fetch squad.json https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json &
squad=$!
fetch hotpotqa.json https://huggingface.co/datasets/namlh2004/hotpotqa/resolve/7e54db4656209750ff487f6fdf8e39a66dba136b/hotpot_dev_distractor_v1.json &
hotpot=$!
py="$root/venv-data/bin/python"
[[ -x "$py" ]] || "${SETUP_PYTHON:-python3}" -m venv "$root/venv-data"
"$py" -m pip install --no-compile transformers==4.57.6 tokenizers==0.22.2 nltk==3.9.2 \
    wonderwords==2.2.0 tenacity html2text beautifulsoup4 pyyaml numpy==2.2.6 scipy==1.15.3 tqdm pandas
export NLTK_DATA="$root/nltk_data"
"$py" - <<'PY'
import nltk, os
for corpus in ["punkt","punkt_tab"]:
    nltk.download(corpus, download_dir=os.environ["NLTK_DATA"], raise_on_error=True)
PY
wait "$squad"
wait "$hotpot"
if [[ ! -s PaulGrahamEssays.json ]]; then
    # Use HTTPS mirrors of the same URLs. Keep the pinned checkout unchanged.
    tmp=$(mktemp -d "$root/essays.XXXXXXXX")
    sed -e 's|^http:|https:|' -e 's|github.com/gkamradt/LLMTest_NeedleInAHaystack/raw/|raw.githubusercontent.com/gkamradt/LLMTest_NeedleInAHaystack/|' \
        PaulGrahamEssays_URLs.txt > "$tmp/PaulGrahamEssays_URLs.txt"
    script=$PWD/download_paulgraham_essay.py
    (cd "$tmp" && "$py" "$script")
    mv "$tmp/PaulGrahamEssays.json" .
    rm "$tmp/PaulGrahamEssays_URLs.txt"
    rmdir "$tmp"
fi
"$py" - <<'PY'
import json
from pathlib import Path
def data(name):
    return json.loads(Path(name+".json").read_text())
assert len(data("PaulGrahamEssays")["text"]) > 300000
assert len(data("squad")["data"]) == 35
assert len(data("hotpotqa")) == 7405
PY
sha256sum PaulGrahamEssays.json squad.json hotpotqa.json
echo "RULER $commit ready in $root"

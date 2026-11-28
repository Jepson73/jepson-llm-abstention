#!/usr/bin/env bash
# Freeze v3 code + pre-registration BEFORE a pre-registered study starts (no results yet).
#   bash freeze_v3.sh study1            -> frozen/study1_code_<date>/  (read-only, SHA256SUMS)
#   bash freeze_v3.sh --verify DIR      -> re-check every checksum in DIR/SHA256SUMS
# Study run scripts refuse to start if the working code differs from their latest frozen release.
set -euo pipefail
cd ~/noetherv3

if [ "${1:-}" = "--verify" ]; then
  cd "$2" && sha256sum --quiet -c SHA256SUMS && echo "[freeze] all checksums OK in $2"
  exit 0
fi

NAME=${1:?usage: freeze_v3.sh <study name>}
[ -f "PREREG_$NAME.md" ] || { echo "[freeze] PREREG_$NAME.md missing"; exit 1; }
OUT=frozen/${NAME}_code_$(date +%Y%m%d_%H%M)
[ -e "$OUT" ] && { echo "[freeze] $OUT exists, refusing to overwrite"; exit 1; }
mkdir -p "$OUT/code" "$OUT/env"

cp -p PREREG_$NAME.md "$OUT/"
cp -p *.py *.sh README.md LINEAGE.sha256 "$OUT/code/"
cp -p requirements*.txt "$OUT/code/" 2>/dev/null || true
for d in "$NAME" tests; do
  [ -d "$d" ] && cp -rp "$d" "$OUT/code/" && rm -rf "$OUT/code/$d/__pycache__"
done
cp -p reserved/SHA256SUMS "$OUT/env/reserved_SHA256SUMS"

source .venv/bin/activate
pip freeze > "$OUT/env/pip_freeze.txt"
python --version > "$OUT/env/python_version.txt" 2>&1
nvidia-smi > "$OUT/env/nvidia_smi.txt" 2>&1 || true
HUB="${HF_HOME:-$HOME/.cache/huggingface}/hub"
for m in Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B Qwen/Qwen3-4B Qwen/Qwen3-8B utter-project/EuroLLM-1.7B-Instruct \
         microsoft/Phi-3.5-mini-instruct; do
  ref="$HUB/models--${m//\//--}/refs/main"
  echo "$m $( [ -f "$ref" ] && cat "$ref" || echo 'revision-not-found-in-cache')"
done > "$OUT/env/model_revisions.txt"
echo "frozen $(date -Iseconds) on $(hostname), before any $NAME result exists" > "$OUT/env/frozen_at.txt"

( cd "$OUT" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS )
chmod -R a-w "$OUT"
echo "[freeze] $OUT  ($(wc -l < "$OUT/SHA256SUMS") files, read-only)"
echo "[freeze] PREREG_$NAME.md sha256: $(sha256sum "$OUT/PREREG_$NAME.md" | cut -d' ' -f1)"

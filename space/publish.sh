#!/bin/sh
# Assemble and push the Hugging Face Space (user-run, never agent-run).
#
# Usage: just space-publish <hf-user>/<space-name>
# First push needs FORCE=1 (HF initializes the Space repo with a template
# commit): FORCE=1 just space-publish <hf-user>/<space-name>
# Requires one-time auth: uv run --locked hf auth login
set -eu

SPACE_ID="${1:?usage: space/publish.sh <hf-user>/<space-name>}"
ROOT=$(cd "$(dirname "$0")/.." && pwd)
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT

# Space repo = entry point + card + pinned deps + the signpy package snapshot.
cp "$ROOT/space/app.py" "$ROOT/space/requirements.txt" "$ROOT/space/README.md" "$WORK/"
cp -R "$ROOT/signpy" "$WORK/signpy"
find "$WORK/signpy" -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true
find "$WORK/signpy" -name "*.pyc" -delete

cd "$WORK"
git init -q
git add -A
git commit -qm "Deploy SignPy Space"
git branch -M main
git remote add space "https://huggingface.co/spaces/$SPACE_ID"

if [ "${FORCE:-0}" = "1" ]; then
    git push --force space main
else
    if ! git push space main 2>/dev/null; then
        echo "Push rejected (the Space repo already has history)." >&2
        echo "Re-run with: FORCE=1 just space-publish $SPACE_ID" >&2
        exit 1
    fi
fi
echo "Pushed to https://huggingface.co/spaces/$SPACE_ID"
echo "Watch the build in the Space's Logs tab."

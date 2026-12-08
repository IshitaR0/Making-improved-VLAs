#!/bin/bash
# Clone LeRobot at the pinned commit; optionally apply the cognition-token patch.
# Run on the LOGIN node (it needs internet). Usage:
#   scripts/env/setup_lerobot.sh <target_dir>               # unmodified baseline LeRobot
#   scripts/env/setup_lerobot.sh <target_dir> --cognition   # with the cognition-token patch
set -euo pipefail
BASE=9f45b7b37cc4b33f8ecdb503aa4d209370bd528d   # LeRobot 0.6.2, the commit all results were produced on
DIR=${1:?usage: setup_lerobot.sh <target_dir> [--cognition]}
REPO_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
[ -e "$DIR" ] && { echo "$DIR already exists: refusing to overwrite"; exit 1; }
git clone https://github.com/huggingface/lerobot.git "$DIR"
cd "$DIR" && git checkout -q "$BASE" && echo "checked out $(git rev-parse HEAD)"
if [ "${2:-}" = "--cognition" ]; then
  git apply --check "$REPO_DIR/cognition_token/cognition_token.patch"
  git apply "$REPO_DIR/cognition_token/cognition_token.patch"
  echo "cognition-token patch applied:"; git diff --stat
  grep -c cog_token src/lerobot/policies/smolvla/modeling_smolvla.py | sed 's/^/cog_token occurrences in modeling_smolvla.py (expect 5): /'
fi

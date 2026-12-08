# Source this at the top of every job script:  source "$REPO_DIR/scripts/env/job_preamble.sh"
# Required: BIG (scratch work dir). Optional: USE_COG=1 loads the patched LeRobot (LEROBOT_COG_DIR) via PYTHONPATH.
# Compute nodes here had no outbound internet, so everything runs offline: the venv is restored from the
# snapshot (never rebuilt), the Hugging Face cache is copied from scratch, and the dataset revision is pinned.
export BIG=${BIG:?set BIG to your scratch work directory}
export DATASET_REVISION=${DATASET_REVISION:-a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4}
SNAPSHOT=${SNAPSHOT:-$BIG/envs/testenv_snapshot}
HF_CACHE_SRC=${HF_CACHE_SRC:-$BIG/hf_cache_local_copy}
LEROBOT_COG_DIR=${LEROBOT_COG_DIR:-$HOME/lerobot_cog}
echo "host: $(hostname)"; nvidia-smi -L 2>&1 | head -2
module load python 2>/dev/null || true
export HF_HUB_OFFLINE=1
ok() { ( source /tmp/testenv_$USER/bin/activate && cd ~ && python3 -c "import torch, lerobot" ) >/dev/null 2>&1; }
if ! ok; then
  [ -d "$SNAPSHOT" ] && { echo "restoring venv from snapshot"; rm -rf /tmp/testenv_$USER; cp -a "$SNAPSHOT" /tmp/testenv_$USER; }
fi
if ! ok; then echo "VENV BROKEN: stopping"; exit 1; fi
source /tmp/testenv_$USER/bin/activate
if [ ! -f /tmp/hf_cache_$USER/.copied ]; then
  rm -rf /tmp/hf_cache_$USER; mkdir -p /tmp/hf_cache_$USER
  cp -a "$HF_CACHE_SRC"/. /tmp/hf_cache_$USER/ && touch /tmp/hf_cache_$USER/.copied
fi
export HF_HOME=/tmp/hf_cache_$USER HF_HUB_DOWNLOAD_TIMEOUT=120 HF_HUB_DISABLE_XET=1
if [ "${USE_COG:-0}" = 1 ]; then
  export PYTHONPATH=$LEROBOT_COG_DIR/src${PYTHONPATH:+:$PYTHONPATH}
fi
cd ~
LF=$(python3 -c "import lerobot; print(lerobot.__file__)"); echo "LEROBOT FROM $LF"
if [ "${USE_COG:-0}" = 1 ]; then
  case "$LF" in "$LEROBOT_COG_DIR"/*) ;; *) echo "WRONG LEROBOT COPY: stopping"; exit 1;; esac
else
  case "$LF" in "$LEROBOT_COG_DIR"/*) echo "WRONG LEROBOT COPY (patched one loaded for a baseline job): stopping"; exit 1;; esac
fi

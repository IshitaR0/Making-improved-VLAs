#!/bin/bash -l
# Smoke test for the cognition token: 50-step training, self-test, token-changed check, 300-step timing.
# Run before any long training. Submit from the repo root:
#   sbatch --export=ALL,BIG=$BIG,USE_COG=1 scripts/train/cog_smoke.sbatch
#SBATCH --job-name=cog_smoke
#SBATCH --account=courses            # cluster-specific: edit
#SBATCH --partition=rtx              # cluster-specific: edit
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:50:00
#SBATCH --output=logs/%x_%j.log

export USE_COG=1
REPO_DIR=${REPO_DIR:-$SLURM_SUBMIT_DIR}
source "$REPO_DIR/scripts/env/job_preamble.sh"
cd ~
echo "==== 1. smoke train (50 steps)"
OUT=/tmp/cog_smoke_$USER; rm -rf $OUT
lerobot-train --policy.type=smolvla --policy.use_cognition_token=true --policy.load_vlm_weights=true \
  --policy.push_to_hub=false --dataset.repo_id=lerobot/libero --dataset.video_backend=pyav \
  --dataset.revision=$DATASET_REVISION \
  --output_dir=$OUT --steps=50 --save_freq=25 --batch_size=8 --log_freq=10 --wandb.enable=false \
  > /tmp/cog_smoke_train_$USER.log 2>&1
tail -8 /tmp/cog_smoke_train_$USER.log | cut -c1-220
if [ ! -f $OUT/checkpoints/000050/pretrained_model/model.safetensors ]; then
  echo "SMOKE TRAIN FAILED: last log lines:"; tail -40 /tmp/cog_smoke_train_$USER.log | cut -c1-220; exit 1
fi
echo "==== 2. selftest"
python3 "$REPO_DIR/tests/selftest_cognition.py" $OUT/checkpoints/000050/pretrained_model 2>&1 | grep -v -E "^\s*$|WARNING|warn" | tail -25
echo "==== 3. token changed between checkpoints?"
OUTDIR=$OUT python3 - << 'PY'
import os
from safetensors.torch import load_file
d = os.environ["OUTDIR"] + "/checkpoints"
a = load_file(f"{d}/000025/pretrained_model/model.safetensors")["model.cog_token"]
b = load_file(f"{d}/000050/pretrained_model/model.safetensors")["model.cog_token"]
print("cog_token changed:", (a.float() - b.float()).abs().max().item())   # expect > 0
PY
echo "==== 4. timing run (300 steps, batch 32)"
T=/tmp/cog_timing_$USER; rm -rf $T
lerobot-train --policy.type=smolvla --policy.use_cognition_token=true --policy.load_vlm_weights=true \
  --policy.push_to_hub=false --dataset.repo_id=lerobot/libero --dataset.video_backend=pyav \
  --dataset.revision=$DATASET_REVISION \
  --output_dir=$T --steps=300 --batch_size=32 --log_freq=50 --save_freq=100000 --wandb.enable=false \
  > /tmp/cog_timing_$USER.log 2>&1
grep -E "step:|OutOfMemory|Error" /tmp/cog_timing_$USER.log | cut -c1-220 | tail -8
echo "==== done"

#!/bin/bash -l
# Train SmolVLA on LIBERO (baseline, or with the cognition token). Submit from the repo root (mkdir -p logs first):
#   baseline  : sbatch --export=ALL,BIG=$BIG scripts/train/train.sbatch
#   cognition : sbatch --export=ALL,BIG=$BIG,USE_COG=1 scripts/train/train.sbatch
# Settings used for all results: batch 32, 100,000 steps, seed 1000, save every 5,000 steps.
# NOTE: baseline run 7085 used an earlier version of this script (venv rebuilt with pip, default dataset
# revision, 1g.24gb slice); the cognition run 18410 ran on a 2g.48gb slice. Same training command otherwise.
#SBATCH --job-name=smolvla_train
#SBATCH --account=courses            # cluster-specific: edit
#SBATCH --partition=rtx              # cluster-specific: edit
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=30:00:00
#SBATCH --output=logs/%x_%j.log

REPO_DIR=${REPO_DIR:-$SLURM_SUBMIT_DIR}
source "$REPO_DIR/scripts/env/job_preamble.sh"
SEED=${SEED:-1000}; STEPS=${STEPS:-100000}; BS=${BATCH_SIZE:-32}
KIND=$([ "${USE_COG:-0}" = 1 ] && echo cog || echo baseline)
TAG=${TAG:-${KIND}_b${BS}_seed$SEED}
OUT=/tmp/train_${TAG}_$USER; SAVE=$BIG/outputs/train_$TAG
COG_ARG=""; [ "${USE_COG:-0}" = 1 ] && COG_ARG="--policy.use_cognition_token=true"
echo "tag=$TAG seed=$SEED steps=$STEPS batch=$BS cognition=${USE_COG:-0}"
mkdir -p $SAVE; rm -rf $OUT        # fresh run only: never put this line in a resume script

# copy live output (checkpoints + log) to scratch every 10 minutes: /tmp does not survive the job
( while true; do sleep 600; cp -au $OUT/. $SAVE/ 2>/dev/null; cp /tmp/train_${TAG}_$USER.log $SAVE/ 2>/dev/null; done ) &
SYNC_PID=$!

echo "TRAIN START $(date)"
lerobot-train --policy.type=smolvla $COG_ARG --policy.load_vlm_weights=true \
  --policy.push_to_hub=false --dataset.repo_id=lerobot/libero --dataset.video_backend=pyav \
  --dataset.revision=$DATASET_REVISION \
  --output_dir=$OUT --steps=$STEPS --batch_size=$BS --seed=$SEED \
  --save_freq=5000 --log_freq=200 --wandb.enable=false \
  > /tmp/train_${TAG}_$USER.log 2>&1
RC=$?
echo "TRAIN END $(date) exit=$RC"

kill $SYNC_PID
cp -a $OUT/. $SAVE/                                  # final copy runs even if training failed
cp /tmp/train_${TAG}_$USER.log $SAVE/train_$TAG.log
if [ "${USE_COG:-0}" = 1 ] && [ -d $OUT/checkpoints/$(printf %06d $STEPS) ]; then
  python3 "$REPO_DIR/tests/selftest_cognition.py" $OUT/checkpoints/$(printf %06d $STEPS)/pretrained_model 2>&1 \
    | grep -v -E "^\s*$|WARNING|warn" | tail -12
fi
echo "==== done"; exit $RC

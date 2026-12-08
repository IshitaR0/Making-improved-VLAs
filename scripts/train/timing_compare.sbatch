#!/bin/bash -l
# Same-slice timing of the cognition token: 300 steps at batch 32 with the flag off, then on.
# The flag-off run uses the patched copy with the feature disabled, which is identical to baseline LeRobot.
# Request the slice type you want to compare on, e.g. sbatch --gres=gpu:1g.24gb:1 ... (the baseline used 1g.24gb).
#   sbatch --export=ALL,BIG=$BIG,USE_COG=1 scripts/train/timing_compare.sbatch
#SBATCH --job-name=timing_cmp
#SBATCH --account=courses            # cluster-specific: edit
#SBATCH --partition=rtx              # cluster-specific: edit
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:40:00
#SBATCH --output=logs/%x_%j.log

export USE_COG=1
REPO_DIR=${REPO_DIR:-$SLURM_SUBMIT_DIR}
source "$REPO_DIR/scripts/env/job_preamble.sh"
for FLAG in false true; do
  T=/tmp/timing_cmp_${FLAG}_$USER; rm -rf $T
  echo "==== use_cognition_token=$FLAG"
  lerobot-train --policy.type=smolvla --policy.use_cognition_token=$FLAG --policy.load_vlm_weights=true \
    --policy.push_to_hub=false --dataset.repo_id=lerobot/libero --dataset.video_backend=pyav \
    --dataset.revision=$DATASET_REVISION \
    --output_dir=$T --steps=300 --batch_size=32 --log_freq=50 --save_freq=100000 --wandb.enable=false \
    > /tmp/timing_cmp_${FLAG}_$USER.log 2>&1
  grep "step:" /tmp/timing_cmp_${FLAG}_$USER.log | cut -c1-200 | tail -4
done
echo "==== done"

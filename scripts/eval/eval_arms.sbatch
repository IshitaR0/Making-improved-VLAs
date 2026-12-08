#!/bin/bash -l
# Evaluate one checkpoint on LIBERO under one or more evaluation "arms", over evaluation seeds and suites.
# Submit from the repo root (mkdir -p logs first). Required: BIG, CKPT, EVAL_ROOT. Examples:
#   baseline : sbatch --export=ALL,BIG=$BIG,CKPT=$BIG/final_baseline/pretrained_model,EVAL_ROOT=$BIG/eval/baseline scripts/eval/eval_arms.sbatch
#   cognition: sbatch --export=ALL,BIG=$BIG,USE_COG=1,CKPT=$BIG/final_cog/pretrained_model,EVAL_ROOT=$BIG/eval/cognition scripts/eval/eval_arms.sbatch
# Optional: ARMS="A_n1 B_ens_adaptive_k4", SEEDS="1000 1001", SUITES="libero_spatial ...".
# Arms:  n50  = default n_action_steps=50 (no ensemble)      n10 = n_action_steps=10
#        A_n1 = n_action_steps=1, newest chunk only (the reference for the ensemble)
#        B_ens_adaptive_k4 = adaptive action ensemble, K=4   C_ens_uniform_k4 = plain-average ensemble, K=4
# Protocol (LeRobot docs): 10 episodes per task, batch 10 (one task per batch), --env.init_states=true, same --seed
# across models so every model sees the same episodes. All arms run through v1_ensemble/lerobot_eval_v1.py; with
# SMOLVLA_ENS_K=-1 it delegates to the unchanged LeRobot code. Runs have a DONE marker, so resubmitting skips them.
# Output: $EVAL_ROOT/<arm>/seed<seed>/<suite>/{log.txt,out/,DONE}. Resources: peak memory is about 41 GB
# (32 GB caused an out-of-memory hang) and evaluation is CPU-bound (4 CPUs were about 1.7x slower than 8).
#SBATCH --job-name=smolvla_eval
#SBATCH --account=courses            # cluster-specific: edit
#SBATCH --partition=rtx              # cluster-specific: edit
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.log

REPO_DIR=${REPO_DIR:-$SLURM_SUBMIT_DIR}
source "$REPO_DIR/scripts/env/job_preamble.sh"
CKPT=${CKPT:?set CKPT to <checkpoint>/pretrained_model}; EVAL_ROOT=${EVAL_ROOT:?set EVAL_ROOT}
[ -f $CKPT/model.safetensors ] || { echo "CHECKPOINT MISSING: $CKPT"; exit 1; }
source "$REPO_DIR/scripts/env/patch_robosuite_egl.sh"

declare -A NAS=( [n50]=50 [n10]=10 [A_n1]=1 [B_ens_adaptive_k4]=50 [C_ens_uniform_k4]=50 )
declare -A KK=( [n50]=-1 [n10]=-1 [A_n1]=-1 [B_ens_adaptive_k4]=4 [C_ens_uniform_k4]=4 )
declare -A MODE=( [n50]=adaptive [n10]=adaptive [A_n1]=adaptive [B_ens_adaptive_k4]=adaptive [C_ens_uniform_k4]=uniform )
ARMS=${ARMS:-"A_n1 B_ens_adaptive_k4"}; SEEDS=${SEEDS:-"1000 1001"}
SUITES=${SUITES:-"libero_spatial libero_object libero_goal libero_10"}
FAILS=0
for S in $SEEDS; do for A in $ARMS; do for SUITE in $SUITES; do
  RUN=$EVAL_ROOT/$A/seed$S/$SUITE
  if [ -f $RUN/DONE ]; then echo "skip $RUN (done)"; continue; fi
  mkdir -p $RUN; rm -rf $RUN/out
  echo "==== arm=$A seed=$S suite=$SUITE start $(date)"
  SMOLVLA_ENS_K=${KK[$A]} SMOLVLA_ENS_MODE=${MODE[$A]} timeout 100m python3 "$REPO_DIR/v1_ensemble/lerobot_eval_v1.py" \
    --policy.path=$CKPT --env.type=libero --env.task=$SUITE \
    --eval.batch_size=10 --eval.n_episodes=10 --env.max_parallel_tasks=1 \
    --env.init_states=true --policy.n_action_steps=${NAS[$A]} --seed=$S --output_dir=$RUN/out \
    > $RUN/log.txt 2>&1 && touch $RUN/DONE
  echo "     end $(date)"
  if [ -f $RUN/DONE ]; then
    FAILS=0; grep "eval_ep_s" $RUN/log.txt | tail -1 | cut -c1-300
  else
    FAILS=$((FAILS+1)); echo "RUN FAILED ($RUN), last log lines:"; tail -25 $RUN/log.txt | cut -c1-220
    [ $FAILS -ge 2 ] && { echo "TWO FAILURES IN A ROW: stopping"; exit 1; }
  fi
done; done; done
echo "==== summary"; python3 "$REPO_DIR/scripts/analysis/collect_results.py" "$EVAL_ROOT"
echo "==== finished $(date)"

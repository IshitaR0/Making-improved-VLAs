# SmolVLA on LIBERO: action ensembling and a cognition token
Project Title: *Improving the accuracy of efficient VLA models.*
Contributors: Ishita Rathore, Sai Chinmayi Kalapatapu.

In  this project we reproduced **SmolVLA** (450M parameters, [Shukor et al. 2025](https://arxiv.org/abs/2506.01844)) on the **LIBERO** benchmark with the
[LeRobot](https://github.com/huggingface/lerobot) implementation, then tested improving its accuracy through incorporating ideas borrowed from **CogACT**
([Li et al. 2024](https://arxiv.org/abs/2411.19650)):

1. **V1: adaptive action ensemble** : At inference, blend the overlapping action chunks predicted at consecutive steps.
2. **Cognition token** : While training, one learnable token appended to the VLM input which the action expert solely reads the scene from

Everything ran on a shared HPC cluster with MIG GPU slices and no internet on compute nodes, which shaped the scripts (see `docs/ENVIRONMENT.md`).

## Main results

LIBERO success rate (%), 100 episodes per suite and seed, mean of evaluation seeds 1000 and 1001. **One trained model per variant**, so training-seed variation is not measured.

| Arm | Model | spatial | object | goal | libero_10 | Average |
|---|---|---|---|---|---|---|
| A: re-predict every step (`n_action_steps=1`) | Baseline | 85.5 | 81.5 | 80.5 | 60.0 | 76.88 |
| A | Cognition token | 71.5 | 66.5 | 69.0 | 39.5 | 61.63 |
| B: adaptive ensemble, K=4 | Baseline | 90.5 | 98.0 | 90.0 | 68.0 | 86.63 |
| B | Cognition token | 74.5 | 81.5 | 80.0 | 47.0 | 70.75 |
| Paper (SmolVLA 0.45B) | | 90 | 96 | 92 | 71 | 87.3 |

![comparison](results/figures/eval_comparison.png)

**Findings**
- The checkpoint default executes all 50 predicted actions before re-planning and scores 60.8% (3-seed mean). The paper re-plans every action in simulation. `n_action_steps=10` gives 79.3% (one seed) and `n_action_steps=1` gives 76.9%.
- **Ensembling helps** (V1): +9.75 points over per-step prediction on the baseline (86.63 vs 76.88), and +9.1 on the cognition model. A plain average is only 2.5 points behind the adaptive weights (84.13), a difference that is suggestive but not established; with CogACT's alpha = 0.1 the weights are nearly flat. The ensemble numbers are close to the paper's 87.3 but the paper's own setting is arm A, which is about 10 points lower, so this is **not** a reproduction of the paper's figure.
- **The cognition token, in this bottleneck form, hurts:** about 15 points below the baseline under both settings and in all 16 seed-by-suite-by-arm cells. Training loss was 12% higher (0.352 vs 0.315). Possible causes (untested): the bottleneck itself, a training/inference mask mismatch (the self-test covers the inference mask only), the init scale.

![ladder](results/figures/setting_ladder.png)

## Repository layout

```
cognition_token/   cognition_token.patch (minimal diff vs the pinned LeRobot commit) and the exact modified files used
v1_ensemble/       v1_ensemble.py, lerobot_eval_v1.py: the ensemble, applied in memory (no LeRobot file modified)
tests/             selftest_cognition.py: checks the bottleneck and that the token is saved, loaded and read
scripts/env/       pinned LeRobot setup, venv snapshot, common job preamble, headless-rendering patch
scripts/train/     train.sbatch, cog_smoke.sbatch, timing_compare.sbatch
scripts/eval/      eval_arms.sbatch (all evaluation settings, seeds and suites)
scripts/analysis/  collect_results.py (logs to CSV), summarize_results.py, make_figures.py, plot_loss.py
results/           eval_results.csv (every cell, with the Slurm job id), timing.csv, training_summary.csv, paper_reference.csv, figures
docs/              ENVIRONMENT.md, COGNITION_TOKEN.md, EXPERIMENT_LOG.md
```

## Method

**Baseline.** SmolVLA initialised from SmolVLM2-500M (cut to 16 layers) only, no robot pretraining; frozen VLM, trained action expert and projections.
LIBERO (`lerobot/libero`, dataset snapshot `a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4`), 100,000 steps, batch 32, seed 1000, LeRobot 0.6.2 at commit
`9f45b7b37cc4b33f8ecdb503aa4d209370bd528d`. (The paper used batch 64.)

**V1 ensemble.** At each step the model predicts a chunk; the last K+1 chunks are kept and the action for the current step is the weighted average of
the actions the chunks planned for it, with weights `exp(alpha * cosine similarity to the newest prediction)`, `alpha = 0.1`, `K = 4`
(K was a guess, not calibrated from LIBERO statistics). Weights are normalised (an assumption; the CogACT equation has none).
Blending runs on the policy's normalised actions and includes the gripper dimension.

**Cognition token.** One learnable vector `c` (960 numbers) is appended after the image, language and state tokens. `c` attends to everything before it; nothing before it attends to `c`;
the action expert is blocked from every prefix token except `c`, in cross- and self-attention, in training and inference. Expert layer *i* reads `c`'s key/value at VLM layer *i*.
It is off by default (`--policy.use_cognition_token=true` enables it). Details and the review against the baseline code: `docs/COGNITION_TOKEN.md`.

## Reproducing

All commands assume Slurm. Cluster-specific lines (`--account`, `--partition`, `module load python`) must be edited.

```bash
# 1. login node (internet): pinned LeRobot, with and without the patch, and the venv snapshot
scripts/env/setup_lerobot.sh ~/lerobot
scripts/env/setup_lerobot.sh ~/lerobot_cog --cognition
export BIG=/scratch/$USER/work && mkdir -p $BIG logs
LEROBOT_DIR=~/lerobot nice -n 19 bash scripts/env/make_venv_snapshot.sh      # see docs/ENVIRONMENT.md for the dataset/model cache

# 2. smoke test the cognition token (50 steps, self-test, timing)
sbatch --export=ALL,BIG=$BIG scripts/train/cog_smoke.sbatch

# 3. train (about 16 h on a 1g.24gb slice, about 8 h on a 2g.48gb slice)
sbatch --export=ALL,BIG=$BIG scripts/train/train.sbatch                      # baseline
sbatch --export=ALL,BIG=$BIG,USE_COG=1 scripts/train/train.sbatch            # cognition token

# 4. evaluate (about 2 h per arm and seed over all four suites); arms: n50 n10 A_n1 B_ens_adaptive_k4 C_ens_uniform_k4
sbatch --export=ALL,BIG=$BIG,CKPT=<ckpt>/pretrained_model,EVAL_ROOT=$BIG/eval/baseline scripts/eval/eval_arms.sbatch
sbatch --export=ALL,BIG=$BIG,USE_COG=1,CKPT=<cog_ckpt>/pretrained_model,EVAL_ROOT=$BIG/eval/cognition scripts/eval/eval_arms.sbatch

# 5. tables and figures
python3 scripts/analysis/collect_results.py $BIG/eval/baseline --out baseline.csv
python3 scripts/analysis/summarize_results.py results/eval_results.csv
python3 scripts/analysis/make_figures.py
```

Evaluation protocol (LeRobot's LIBERO docs): four suites, 10 tasks each, 10 episodes per task, `--env.init_states=true`, one task per batch (`--eval.batch_size=10`), and the same `--seed` for every model so all models see the same episodes.

## Limitations 

- **One trained model per variant.** Evaluation seeds vary only the episodes drawn, not the trained weights, so a gap of a few points is not evidence of a real difference. The 15-point cognition gap is far larger than the evaluation spread (the baseline's seed-to-seed SD was 3.7 points), but training-seed variation was not measured.
- Per-cell 95% intervals are about 9 to 10 points (100 episodes). No pooled interval is given because it would treat all episodes as independent.
- The paper's remaining gap is unexplained (candidates: batch 32 vs 64, a learning-rate schedule that reaches its floor at step 30K, dataset version).
- The `scripts/` here are **cleaned and consolidated** versions of the scripts that were run (paths parameterised, three evaluation scripts merged into `eval_arms.sbatch`, the later offline-safe preamble used everywhere). They were syntax-checked but **not re-run end to end in this form**. Early runs used an earlier preamble that rebuilt the venv with pip. `scripts/train/train.sbatch` for the cognition model is reconstructed from the run record.
- The headless-rendering patch hard-codes EGL device 1; it worked on the nodes tested, not necessarily elsewhere.

## Future Steps

- **CogACT itself** was not run on this dataset; only ideas from it were added to SmolVLA.
- **A trajectory-closeness metric** (how close executed trajectories are to the expert demonstrations) has not been computed; the results above use task success only.
- An additive cognition-token variant (the expert still sees the whole scene), a mask-equivalence check for the training mask, a second training seed, and a resume test.

## License and citations

Apache-2.0 (the modified files derive from LeRobot, which is Apache-2.0; see `LICENSE`).
- Shukor et al., *SmolVLA: A Vision-Language-Action Model for Affordable and Efficient Robotics*, arXiv:2506.01844.
- Li et al., *CogACT: A Foundational Vision-Language-Action Model for Synergizing Cognition and Action in Robotic Manipulation*, arXiv:2411.19650.
- LeRobot (Hugging Face); Liu et al., *LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning*, NeurIPS 2023 Datasets and Benchmarks.

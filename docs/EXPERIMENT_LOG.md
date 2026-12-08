# Experiment log (Slurm jobs)

All trained models: batch 32, 100K steps, seed 1000. Evaluation: 10 episodes per task, batch 10, `--env.init_states=true`, evaluation seeds 1000/1001/1002.

| Job | What | Result |
|---|---|---|
| 7085 | Baseline training, 1g.24gb | 16 h 14 min, final loss 0.315, 0.586 s/step |
| 9617 / 9887 / 9905 | Baseline evaluation at `n_action_steps=50`, 3 seeds | 3-seed mean 60.8%, SD 3.7. 9617 hit a 32 GB out-of-memory hang after 3 runs; 9887 reran libero_10 with 64 GB |
| 9956 / 12622 | Baseline at `n_action_steps=10`, seed 1000 | 73 / 92 / 83 / 69, average 79.3 |
| 12653-12655, 12703 | V1 arms A, B, C on the baseline, seeds 1000 and 1001 | A 76.88, B 86.63, C 84.13 |
| 18407 | Cognition smoke test (2g.48gb) | passed; 0.282 s/step, 6.78 GB |
| 18410 | Cognition training, 2g.48gb | 7 h 52 min, final loss 0.352 |
| 18479 | Cognition evaluation, arms A and B, seeds 1000 and 1001 | A 61.63, B 70.75 |
| (timing job) | 300-step same-slice timing on 1g.24gb | 0.600 s/step off, 0.602 s/step on |

Failed jobs that shaped the scripts: 12529 (half-deleted venv), 16955 (no internet for the pip rebuild, reported COMPLETED), 18155 (offline dataset lookup).
Per-cell numbers with their job ids: `results/eval_results.csv`.

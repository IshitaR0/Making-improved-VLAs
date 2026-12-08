| Model | Setting | eval seeds | spatial | object | goal | libero_10 | Average | SD of per-seed averages |
|---|---|---|---|---|---|---|---|---|
| baseline | A_n1 | 1000,1001 | 85.5 | 81.5 | 80.5 | 60.0 | **76.88** | 0.18 |
| baseline | B_ens_adaptive_k4 | 1000,1001 | 90.5 | 98.0 | 90.0 | 68.0 | **86.63** | 0.53 |
| baseline | C_ens_uniform_k4 | 1000,1001 | 89.5 | 95.0 | 85.5 | 66.5 | **84.13** | 0.88 |
| baseline | n10 | 1000 | 73.0 | 92.0 | 83.0 | 69.0 | **79.25** | n/a |
| baseline | n50 | 1000,1001,1002 | 58.3 | 65.0 | 72.7 | 47.3 | **60.83** | 3.69 |
| cognition | A_n1 | 1000,1001 | 71.5 | 66.5 | 69.0 | 39.5 | **61.63** | 1.59 |
| cognition | B_ens_adaptive_k4 | 1000,1001 | 74.5 | 81.5 | 80.0 | 47.0 | **70.75** | 0.00 |

Cognition minus baseline (same setting, mean over the same evaluation seeds):

| Setting | spatial | object | goal | libero_10 | Average |
|---|---|---|---|---|---|
| A_n1 | -14.0 | -15.0 | -11.5 | -20.5 | **-15.25** |
| B_ens_adaptive_k4 | -16.0 | -16.5 | -10.0 | -21.0 | **-15.88** |

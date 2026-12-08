# Cognition token for SmolVLA

## What the code does
`cognition_token/cognition_token.patch` (against LeRobot `9f45b7b`) adds, all gated on `use_cognition_token` (default false):
- config fields `use_cognition_token` and `cog_init_std` (1.0);
- a learnable `cog_token` of shape (1, 1, 960) in `VLAFlowMatching`, saved as `model.cog_token`;
- in `embed_prefix`: `c` appended as the **last** prefix position (after any padding), with attention mask 1 so no earlier token attends to it;
- in `forward` (training) and `denoise_step` (inference): one line each setting the expert's attention to every prefix column except the last one to `False`.

With the flag off the model is identical to baseline LeRobot. `cognition_token/modified_files/` holds the exact files used for the experiments (the patch is a minimal equivalent; after normalising formatting the two produce identical code apart from one comment line).

Layer mapping: SmolVLA keeps 16 VLM layers and the expert layer *i* cross-attends to the VLM's layer-*i* key/values, so the expert reads `c`'s key/value at each layer (16 pairs), not one final-layer vector. This is a per-layer variant of "append a cognition token and use its feature as the only condition" (CogACT's idea); an exactly single-vector version and the "run `c` alone through deeper layers" variant were not implemented.

## Checks
- Self-test (`tests/selftest_cognition.py`): loaded token equals saved (True); randomising the cached K/V of every prefix position except `c` changes the output by 0.0 (bottleneck holds); randomising `c`'s K/V changes it by 1.008 after 50 steps and 2.59 after 100K steps (the expert reads `c`, more with training).
- Smoke test (`scripts/train/cog_smoke.sbatch`): `cog_token` changed between checkpoints 25 and 50 (0.0003), so it receives gradients.
- Review: with formatting normalised, the modified files differ from the baseline only in the blocks above; the mask edits were checked against both layer types in `smolvlm_with_expert.py`.

## Not tested
- The self-test perturbs cached K/V, so it covers the inference mask but not the mask line in `forward` (training). Check: with the flag on, compare the training-forward loss with the loss from the `denoise_step` path at fixed noise and time.
- Code that may assume a fixed `prefix_length`, position IDs (reasoned about, not compared), the init scale, and the resume path.

## Result
Training loss 0.352 vs 0.315 (baseline) at 100K steps; LIBERO success about 15 points below the baseline under both execution settings (see the main README). In this form, where the expert sees the scene only through `c` and the VLM is frozen, the token hurts. An additive variant (the expert still sees everything) would test the question "does an extra learned token help" and needs a `cog_bottleneck` flag gating the two mask lines (not implemented).

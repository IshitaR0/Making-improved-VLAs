"""V1: CogACT-style adaptive action ensemble for SmolVLA.

Applied in memory only: importing this module replaces SmolVLAPolicy.reset and
SmolVLAPolicy.select_action for the current process. No lerobot file is modified.

Environment variables
  SMOLVLA_ENS_K      window size K (number of older chunks blended in); -1 or unset = off,
                     the original LeRobot behaviour is used unchanged
  SMOLVLA_ENS_ALPHA  alpha in exp(alpha * cosine similarity), default 0.1 (CogACT's value)
  SMOLVLA_ENS_MODE   "adaptive" (similarity-weighted) or "uniform" (plain average)

How it works: at every step the model predicts a fresh chunk (B, T, D). The last K+1 chunks are
kept. The action for the current step is the weighted average of a_t | o_{t-k} for k = 0..K, i.e.
the action at index k of the chunk predicted k steps ago. Weights are exp(alpha * cos(newest, older))
and are divided by their sum (the CogACT paper's equation shows no normalisation; this is an
assumption). The blend is done on the policy's normalised actions, before the postprocessor, and the
gripper dimension is included in both the cosine and the average.
"""
import os
from collections import deque

import torch
import torch.nn.functional as F

import lerobot.policies.smolvla.modeling_smolvla as M
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

K = int(os.environ.get("SMOLVLA_ENS_K", "-1"))  # -1 = off: original behaviour
ALPHA = float(os.environ.get("SMOLVLA_ENS_ALPHA", "0.1"))
MODE = os.environ.get("SMOLVLA_ENS_MODE", "adaptive")  # adaptive | uniform

_orig_reset = SmolVLAPolicy.reset
_orig_select = SmolVLAPolicy.select_action


def _reset(self):
    _orig_reset(self)
    self._ens_hist = deque(maxlen=max(K, 0) + 1)


@torch.no_grad()
def _select_action(self, batch, *, noise=None, **kwargs):
    if K < 0:
        return _orig_select(self, batch, noise=noise, **kwargs)
    assert not self._rtc_enabled(), "RTC is not supported with the ensemble"
    assert K < self.config.chunk_size, "K must be smaller than chunk_size"
    self.eval()
    batch = self._prepare_batch(batch)
    self._queues = M.populate_queues(self._queues, batch, exclude_keys=[M.ACTION])
    chunk = self._get_action_chunk(batch, noise=noise)  # (B, T, D)
    self._ens_hist.appendleft(chunk)
    preds = [c[:, k, :] for k, c in enumerate(self._ens_hist)]  # a_t | o_{t-k}
    cur = preds[0]
    if len(preds) == 1:
        return cur
    if MODE == "uniform":
        w = [torch.ones_like(cur[:, 0]) for _ in preds]
    else:
        w = [torch.exp(ALPHA * F.cosine_similarity(cur, p, dim=-1)) for p in preds]
    num = sum(wi.unsqueeze(-1) * p for wi, p in zip(w, preds))
    return num / sum(w).unsqueeze(-1)


SmolVLAPolicy.reset = _reset
SmolVLAPolicy.select_action = _select_action
print(f"[V1 ensemble] ACTIVE={K >= 0} K={K} alpha={ALPHA} mode={MODE}", flush=True)

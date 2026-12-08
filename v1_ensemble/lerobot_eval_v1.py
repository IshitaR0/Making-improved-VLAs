"""Run LeRobot's own evaluation entry point with the V1 ensemble patch applied in memory.

Usage (same arguments as lerobot-eval):
  SMOLVLA_ENS_K=4 python3 v1_ensemble/lerobot_eval_v1.py --policy.path=<checkpoint>/pretrained_model \
      --env.type=libero --env.task=libero_spatial --eval.batch_size=10 --eval.n_episodes=10 ...
With SMOLVLA_ENS_K unset or -1 the original behaviour is used (the banner shows ACTIVE=False).
"""
import os
import runpy
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v1_ensemble  # noqa: F401,E402  (patches SmolVLAPolicy in memory)

runpy.run_module("lerobot.scripts.lerobot_eval", run_name="__main__", alter_sys=True)

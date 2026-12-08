"""Self-test for the cognition token (run on a GPU node).

Usage:  python3 tests/selftest_cognition.py <output_dir>/checkpoints/<step>/pretrained_model

Needs a checkpoint trained with --policy.use_cognition_token=true. Checks:
  1. loaded cog_token == the one stored in model.safetensors            (expect True)
  2. randomising the cached K/V of every prefix position except c        (expect ~0: bottleneck holds)
  3. randomising c's cached K/V                                          (expect clearly > 0: c is read)
Note: this covers the inference mask (denoise_step), not the mask line in forward (training).
LIBERO_REVISION pins the dataset snapshot so the loader works offline (default: the snapshot used here).
"""
import os
REV = os.environ.get("LIBERO_REVISION", "a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4")
import sys, torch
from safetensors.torch import load_file
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

ckpt = sys.argv[1]
policy = SmolVLAPolicy.from_pretrained(ckpt).to("cuda").eval()
assert getattr(policy.model, "cog_token", None) is not None, "cog_token missing: flag not in checkpoint config?"
print("cog_token", tuple(policy.model.cog_token.shape), "requires_grad", policy.model.cog_token.requires_grad)

saved = load_file(f"{ckpt}/model.safetensors")["model.cog_token"].float().cpu()
loaded = policy.model.cog_token.detach().float().cpu()
print("loaded cog_token == saved:", torch.allclose(saved, loaded, atol=1e-3), "(expect True)")

pre, _ = make_pre_post_processors(policy.config, ckpt,
                                  preprocessor_overrides={"device_processor": {"device": "cuda"}})
batch = pre(LeRobotDataset("lerobot/libero", revision=REV, video_backend="pyav")[100])

vwe = policy.model.vlm_with_expert
inner = vwe.forward
st = {"mode": None}

def hooked(*a, **k):
    out = inner(*a, **k)
    ie = k.get("inputs_embeds")
    if st["mode"] and ie is not None and ie[1] is None and out[1] is not None:
        P = ie[0].shape[1]
        sl = slice(0, P - 1) if st["mode"] == "nonc" else slice(P - 1, P)
        for layer in out[1].layers:
            layer.keys[:, :, sl] = torch.randn_like(layer.keys[:, :, sl])
            layer.values[:, :, sl] = torch.randn_like(layer.values[:, :, sl])
    return out

vwe.forward = hooked

def run(mode):
    st["mode"] = mode
    torch.manual_seed(0)
    with torch.no_grad():
        return policy.predict_action_chunk(batch).float()

base, nonc, onlyc = run(None), run("nonc"), run("c")
print("randomise NON-c prefix K/V:", (base - nonc).abs().max().item(), "(expect ~0 = bottleneck holds)")
print("randomise c K/V           :", (base - onlyc).abs().max().item(), "(expect clearly > 0 = c is read)")
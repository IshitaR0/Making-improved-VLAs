# Environment and cluster notes

## Versions used
Python 3.13.5 (cluster module), torch 2.11.0+cu130, torchvision 0.26.0, LeRobot 0.6.2 at commit `9f45b7b37cc4b33f8ecdb503aa4d209370bd528d`,
installed with `pip install -e ".[smolvla,libero,training]"` after `pip install cmake "setuptools<82" wheel` and
`CMAKE_POLICY_VERSION_MINIMUM=3.5 pip install --no-build-isolation egl_probe hf-egl-probe` (the last two must come first). LeRobot pins torch below 2.12;
the cluster's module offers torch 2.13, which does not fit, so the venv has its own torch.
GPU: MIG slices of an RTX PRO 6000 (Blackwell): `1g.24gb` (baseline training) and `2g.48gb` (cognition training); use `--dataset.video_backend=pyav` (no system ffmpeg).

## Problems met and the fixes built into the scripts
| Problem | Cause | Fix |
|---|---|---|
| `Errno 14 Bad address` writing large files | Lustre filesystem | venv and live caches in node-local `/tmp`; results to scratch with `cp` |
| venv disappeared between jobs | `/tmp` on compute nodes is cleaned (probable) | restore from a snapshot on scratch (`job_preamble.sh`) |
| `pip` failed inside jobs | compute nodes have no outbound internet (DNS and raw IP fail) | build the snapshot on the login node; run every job offline (`HF_HUB_OFFLINE=1`) |
| `OfflineModeIsEnabled ... /refs` | default dataset revision makes the loader ask the Hub | pin `--dataset.revision=<commit hash>` |
| LIBERO rendering fails on MIG | NVIDIA EGL unusable; OSMesa/Xvfb absent; robosuite only tries Mesa device 0 | `patch_robosuite_egl.sh` (device 1); evaluation is then CPU-bound |
| evaluation hang / TIMEOUT | 32 GB RAM, peak use about 41 GB | `--mem=64G` and a per-run timeout |
| job reported COMPLETED but every stage failed | no early exit | guards: `VENV BROKEN`, `WRONG LEROBOT COPY`, `RENDER CHECK FAILED`, stop after two failed runs |

## Dataset and model cache (needs internet once)
`job_preamble.sh` copies `$BIG/hf_cache_local_copy` to `/tmp/hf_cache_$USER` and sets `HF_HOME` to it. LeRobot stores the dataset as a Hub-style snapshot under `$HF_HOME/lerobot/hub/datasets--lerobot--libero/snapshots/<hash>`.
Populate it once on a machine with internet by running a short training with `HF_HOME=$BIG/hf_cache_local_copy` (this also downloads `HuggingFaceTB/SmolVLM2-500M-Video-Instruct`), then check that the snapshot folder name equals the pinned revision. This step was done interactively in the original work and is not scripted.

## Checking the EGL device order on a new node
```python
from mujoco.egl import egl_ext as EGL
devs = EGL.eglQueryDevicesEXT(); print(len(devs))
for i, d in enumerate(devs):
    disp = EGL.eglGetPlatformDisplayEXT(EGL.EGL_PLATFORM_DEVICE_EXT, d, None)
    try: ok = disp != EGL.EGL_NO_DISPLAY and EGL.eglInitialize(disp, None, None) == EGL.EGL_TRUE
    except Exception as e: ok = type(e).__name__
    print(i, ok)   # on the nodes tested: device 0 EGLError, device 1 True
```
Run with `PYOPENGL_PLATFORM=egl __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json`.

# Source this in evaluation jobs (after job_preamble.sh). Makes LIBERO render headless on MIG slices.
# Why: NVIDIA's EGL fails on a MIG slice and OSMesa/Xvfb are not installed. Mesa's EGL reports two devices;
# device 0 returns a display but eglInitialize fails on it, device 1 works (probably a software renderer, so
# evaluation is CPU-bound). robosuite only tries all_devices[device_idx:device_idx+1] with device_idx taken from
# CUDA_VISIBLE_DEVICES (0), so it never reaches device 1. This hard-codes device 1: a hack that worked on the
# nodes tested; device order may differ elsewhere (check with the device listing in docs/ENVIRONMENT.md).
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
F=/tmp/testenv_$USER/lib/python3.13/site-packages/robosuite/renderers/context/egl_context.py
[ -f $BIG/egl_context.py.orig ] || cp $F $BIG/egl_context.py.orig        # keep the original for undoing
sed -i 's/candidates = all_devices\[device_idx : device_idx + 1\]/candidates = all_devices[1:2]/' $F
grep -n "candidates = " $F
if ! python3 -c "
from robosuite.renderers.context.egl_context import EGLGLContext
c = EGLGLContext(64, 64, device_id=0); print('RENDER OK')" 2>&1 | grep -q "RENDER OK"; then
  echo "RENDER CHECK FAILED"; exit 1
fi
echo "render check passed"

#!/bin/bash -l
# Build the Python environment on the LOGIN node (compute nodes may have no internet and /tmp may be
# cleaned) and save a snapshot on scratch. Jobs restore the snapshot by copying (see job_preamble.sh).
# The venv must live at /tmp/testenv_$USER, because a venv hard-codes its own path.
# Usage: BIG=/scratch/$USER/work LEROBOT_DIR=$HOME/lerobot nice -n 19 bash scripts/env/make_venv_snapshot.sh
export BIG=${BIG:?set BIG to your scratch work directory}
LEROBOT_DIR=${LEROBOT_DIR:-$HOME/lerobot}
export PIP_CACHE_DIR=${PIP_CACHE_DIR:-$BIG/pip_cache}
echo "host: $(hostname)"
curl -sS -m 10 -o /dev/null -w "pypi http=%{http_code}\n" https://pypi.org/simple/pip/ || { echo "NO NETWORK"; exit 1; }
module load python 2>/dev/null || true          # the work used Python 3.13.5
rm -rf /tmp/testenv_$USER
python3 -m venv /tmp/testenv_$USER
source /tmp/testenv_$USER/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install cmake "setuptools<82" wheel
export CMAKE_POLICY_VERSION_MINIMUM=3.5
python3 -m pip install --no-build-isolation egl_probe hf-egl-probe   # must come before the LeRobot install
cd "$LEROBOT_DIR" && python3 -m pip install -e ".[smolvla,libero,training]" > $BIG/install_snapshot.log 2>&1
grep -E "Successfully installed|ERROR" $BIG/install_snapshot.log | cut -c1-120
cd ~
python3 -c "import torch, lerobot; print('OK torch', torch.__version__, 'lerobot', lerobot.__version__)" || { echo "IMPORT FAILED: not saving"; exit 1; }
python3 -m pip check
mkdir -p $BIG/envs; rm -rf $BIG/envs/testenv_snapshot
cp -a /tmp/testenv_$USER $BIG/envs/testenv_snapshot && echo "SNAPSHOT SAVED" && du -sh $BIG/envs/testenv_snapshot

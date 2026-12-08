#!/usr/bin/env bash
set -eu
repo=$(cd "$(dirname "$0")/.." && pwd)
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONNOUSERSITE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
if [ -f /etc/vulkan/icd.d/nvidia_icd.json ]; then
    export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json
fi
envs=$(conda info --base)/envs
export ROBOTWIN_PYTHON="${ROBOTWIN_PYTHON:-$envs/robotwin/bin/python}"
export ROBOTWIN_ROOT="${ROBOTWIN_ROOT:-$repo/pj7/robotwin-runtime}"
export ROBOTWIN_RELEASE="${ROBOTWIN_RELEASE:-$repo/pj7/generalized}"
exec "${PJ7_PYTHON:-$envs/pj7-mujoco/bin/python}" -u "$repo/website/backend/robot_service.py" \
    --repo "$repo" --pusht-repo "$repo/pj7/act-pusht" --host 127.0.0.1 --port "${PJ7_PORT:-8018}" \
    --output "${PJ7_RUNS:-$HOME/pj7-web/runs}"

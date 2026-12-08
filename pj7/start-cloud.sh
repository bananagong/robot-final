#!/usr/bin/env bash
set -eu
work="$HOME/pj7-web"
mkdir -p "$work"
log="$work/serve-all.log"
echo "SSH 已登录，正在检查 PJ7 模型服务。"
exec 9>"$work/start-workbench.lock"
flock -w 240 9 || { echo "另一启动操作尚未结束，请稍后重试。" >&2; exit 1; }
port=$(python3 - <<'PY'
import json
import socket
import sys
from urllib.request import build_opener, ProxyHandler

http = build_opener(ProxyHandler({}))
available = []
for port in (8018, 18018):
    try:
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", port))
    except OSError:
        pass
    else:
        available.append(port)
        continue
    try:
        with http.open(f"http://127.0.0.1:{port}/health", timeout=3) as response:
            health = json.load(response)
        if isinstance(health, dict) and "direction" in (health.get("controllers") or []) and all(
            isinstance(health.get(task), dict) for task in ("pusht", "robotwin")
        ):
            print(port)
            break
    except (OSError, ValueError):
        pass
    print(f"端口 {port} 已被其他服务占用。", file=sys.stderr)
else:
    if not available:
        sys.exit("8018 和 18018 都已被占用，无法启动 PJ7。")
    print(available[0])
PY
)
export PJ7_PORT="$port"
health="http://127.0.0.1:$port/health"
echo "正在检查或启动三项模型，使用云端端口 $port。"
current=$(curl -fsS --max-time 3 "$health" 2>/dev/null || true)
legacy=false
if [ -f "$work/backend/robot_service.py" ] && [ -d "$work/colorlift-b3" ]; then legacy=true; fi
repair=false
if [ -n "$current" ] && python3 -c '
import json, sys
h = json.load(sys.stdin)
sys.exit(0 if (h.get("robotwin") or {}).get("error") == sys.argv[1] else 1)
' "ModuleNotFoundError: No module named 'PIL'" <<<"$current"; then repair=true; fi
if [ -z "$current" ] || "$repair"; then
    if "$legacy"; then
        cd "$work"
        envs="$HOME/miniconda3/envs"
        export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
        unset PYTHONNOUSERSITE
        export ROBOTWIN_PYTHON="$envs/robotwin/bin/python" ROBOTWIN_ROOT="$HOME/RoboTwin"
        export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
        if [ -f /etc/vulkan/icd.d/nvidia_icd.json ]; then
            export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json
        fi
        manifest=$(find "$HOME/generalized-pushing-robotwin2.0" -type f -path '*/完整发布包/manifest.json' -print -quit)
        [ -n "$manifest" ] || { echo "未找到泛化策略 manifest.json" >&2; exit 1; }
        export ROBOTWIN_RELEASE="${manifest%/*}"
        command=("$envs/pj7-mujoco/bin/python" -u backend/robot_service.py --repo "$work/colorlift-b3"
            --pusht-repo "$work/act-pusht" --host 127.0.0.1 --port "$port" --output "$work/runs")
    else
        repo=${PJ7_REPO:-"$HOME/robot-final"}
        [ -f "$repo/pj7/serve.sh" ] || { echo "找不到已部署的后端，请设置 PJ7_REPO 指向云端仓库目录。" >&2; exit 1; }
        export PATH="$HOME/miniconda3/bin:$PATH"
        export PYTHONNOUSERSITE=1
        ROBOTWIN_PYTHON=${ROBOTWIN_PYTHON:-"$(conda info --base)/envs/robotwin/bin/python"}
        command=(bash "$repo/pj7/serve.sh")
    fi
    if ! "$ROBOTWIN_PYTHON" -c 'from PIL import Image' 2>/dev/null; then
        echo "正在为 RoboTwin 的 Python 环境安装 Pillow。"
        "$ROBOTWIN_PYTHON" -m pip install --disable-pip-version-check --only-binary=:all: Pillow
        "$ROBOTWIN_PYTHON" -c 'from PIL import Image'
    fi
    if "$repair"; then
        echo "正在重新启动 PJ7 后台，使泛化推动重新检查环境。"
        python3 - "$port" "$health" <<'PY'
import json, os, re, signal, subprocess, sys, time
from pathlib import Path
from urllib.request import urlopen

port, url = sys.argv[1:]
rows = subprocess.check_output(["ss", "-Hltnp", "sport", "=", ":" + port], text=True)
pids = set(re.findall(r"pid=(\d+)", rows))
if len(pids) != 1:
    sys.exit("无法确认 PJ7 服务进程，请检查 " + port + " 的监听者。")
pid = int(pids.pop())
args = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
if not any(a.endswith(b"/robot_service.py") for a in args) or Path(f"/proc/{pid}").stat().st_uid != os.getuid():
    sys.exit("监听者与当前用户的 PJ7 服务不符。")
with urlopen(url, timeout=3) as response:
    h = json.load(response)
if "direction" not in h.get("controllers", []) or h.get("busy") is not False:
    sys.exit("PJ7 正在执行任务或服务已变化，请在回合结束后重试。")
os.kill(pid, signal.SIGTERM)
for _ in range(80):
    try:
        status = Path(f"/proc/{pid}/status").read_text().splitlines()
    except FileNotFoundError:
        break
    if any(line.startswith("State:") and "zombie" in line for line in status):
        break
    time.sleep(.5)
else:
    sys.exit("等待 PJ7 服务退出超时。")
PY
    fi
    nohup "${command[@]}" 9>&- >>"$log" 2>&1 </dev/null &
    child=$!
fi
for ((i=0; i<90; i++)); do
    if json=$(curl -fsS --max-time 2 "$health" 2>/dev/null); then
        if python3 -c '
import json, sys
h = json.load(sys.stdin)
if all(x.get("ready") is True for x in (h, h.get("pusht") or {}, h.get("robotwin") or {})):
    sys.exit(0)
if h.get("status") == "error":
    print(h.get("error") or h, file=sys.stderr)
    sys.exit(2)
for task in ("pusht", "robotwin"):
    state = h.get(task) or {}
    error = state.get("error") or ""
    if h.get("ready") and not state.get("ready") and error and not error.startswith("正在检查"):
        print(task + ": " + error, file=sys.stderr)
        sys.exit(2)
sys.exit(1)' <<<"$json"; then
            echo "B3、ACT-PushT、泛化推动均已就绪。"
            echo "PJ7_WORKBENCH_READY=$port"
            exit 0
        elif [ "$?" -eq 2 ]; then break
        fi
    fi
    if [ -n "${child:-}" ] && ! kill -0 "$child" 2>/dev/null; then break; fi
    sleep 2
done
echo "模型服务未就绪。请检查 $log" >&2
if [ -n "${json:-}" ]; then echo "$json" >&2; fi
if [ -f "$log" ]; then tail -n 12 "$log" >&2; fi
exit 1

"""Single-run subprocess bridge. SAPIEN uses its own Linux Python environment."""
import base64
import json
import math
from pathlib import Path
import subprocess
import threading

SHAPES = ("T", "L", "cross", "rectangle", "square", "triangle", "pentagon", "trapezoid", "hexagon", "asymmetric")
WORKER = Path(__file__).with_name("robotwin_worker.py")


def validate_request(value):
    items = value.get("objects")
    seed = value.get("seed")
    if value.get("task") != "RoboTwin" or value.get("mode") not in ("normal", "random"):
        raise ValueError("场景模式无效")
    if type(seed) is not int or not 0 <= seed <= 4294967295:
        raise ValueError("种子超出范围")
    if not isinstance(items, list) or not 1 <= len(items) <= 3:
        raise ValueError("请选择 1 至 3 种物块")
    objects = []
    for obj in items:
        if not isinstance(obj, dict) or obj.get("shape") not in SHAPES:
            raise ValueError("未知物块")
        item = {"shape": obj["shape"]}
        for key in ("start", "goal"):
            pose = obj.get(key)
            if not isinstance(pose, dict) or any(type(pose.get(k)) not in (float, int) or
                    not math.isfinite(pose[k]) for k in ("x", "y", "angle")):
                raise ValueError("物块位置或朝向无效")
            if not (-250 <= pose["x"] <= 250 and -300 <= pose["y"] <= 220 and abs(pose["angle"]) <= 180):
                raise ValueError("物块或目标超出桌面或朝向范围")
            item[key] = {k: pose[k] for k in ("x", "y", "angle")}
        objects.append(item)
    if len(set(o["shape"] for o in objects)) != len(objects):
        raise ValueError("每种形状只能放一件")
    return dict(task="RoboTwin", mode=value["mode"], seed=seed, objects=objects)


class RoboTwin:
    def __init__(self, args):
        self.args = args
        self.status = {"ready": False, "error": "正在检查 RoboTwin 环境"}
        self.command = []
        self.checking = True

    def probe(self):
        a = self.args
        try:
            for label, path in (("ROBOTWIN_PYTHON", a.robotwin_python), ("ROBOTWIN_RELEASE", a.robotwin_release),
                                ("ROBOTWIN_ROOT", a.robotwin_root)):
                if not path or not Path(path).exists():
                    raise ValueError(f"缺少 {label}，请配置 RoboTwin 2.0 运行环境")
            self.command = [str(a.robotwin_python), "-u", str(WORKER), "--release", str(a.robotwin_release),
                            "--robotwin", str(a.robotwin_root), "--gpu", str(a.gpu)]
            probe = subprocess.run([*self.command, "--probe"], capture_output=True, text=True, timeout=180)
            if probe.returncode:
                lines = (probe.stderr or probe.stdout).strip().splitlines()
                raise ValueError(lines[-1] if lines else f"SAPIEN 环境检查进程退出（{probe.returncode}）")
            self.status = {"ready": True, "model": "DP3+ / unified_v36"}
        except (ValueError, OSError, subprocess.TimeoutExpired) as exc:
            self.status = {"ready": False, "error": str(exc)}
        finally:
            self.checking = False

    def rollout(self, run, output):
        directory = output / run.id
        directory.mkdir(parents=True)
        run.directory = directory
        request = directory / "request.json"
        request.write_text(json.dumps(run.scene, ensure_ascii=False), encoding="utf-8")
        result = dict(task="RoboTwin", run_id=run.id, source="model", scene=run.scene,
                      status="error", termination="error", success=None, steps=0, objects=[], video=False)
        video = process = None
        stopped = threading.Event()

        def monitor():
            while not stopped.wait(.2):
                if run.cancel.is_set():
                    # Allow the native worker to finalize its current observation.
                    (directory / "cancel").touch()
                    if not stopped.wait(2) and process.poll() is None:
                        process.terminate()
                    if not stopped.wait(4) and process.poll() is None:
                        process.kill()
                    break
        try:
            import cv2
            import imageio.v2 as imageio
            import numpy as np
            run.state = "running"
            if not run.cancel.is_set():
                with (directory / "worker.log").open("w", encoding="utf-8") as log:
                    process = subprocess.Popen([*self.command, "--request", str(request), "--output", str(directory)],
                                               stdout=subprocess.PIPE, stderr=log, text=True, encoding="utf-8")
                    watcher = threading.Thread(target=monitor, daemon=True)
                    watcher.start()
                    for line in process.stdout:
                        if not line.startswith("ROBOTWIN_FRAME "):
                            log.write(line)
                            continue
                        frame = json.loads(line.partition(" ")[2])
                        run.step = frame["step"]
                        result.update(steps=run.step, objects=frame["objects"])
                        raw = base64.b64decode(frame["jpeg"])
                        rgb = cv2.cvtColor(cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
                        if video is None:
                            video = imageio.get_writer(str(directory / "preview.mp4"), fps=8, codec="libx264")
                        video.append_data(rgb)
                        frame["image"] = "data:image/jpeg;base64," + frame.pop("jpeg")
                        run.publish(frame)
                    code = process.wait()
                    if not run.cancel.is_set():
                        native = directory / "outcome.json"
                        if not native.is_file():
                            raise RuntimeError(f"RoboTwin 进程退出（{code}），详见 worker.log")
                        result.update(json.loads(native.read_text(encoding="utf-8")))
            if run.cancel.is_set():
                result.update(status="cancelled", termination="cancelled", success=None, message="已停止")
        except Exception as exc:
            result.update(status="error", termination="error", success=None, message=str(exc))
        finally:
            stopped.set()
            if process is not None:
                if process.poll() is None:
                    process.kill()
                process.wait()
                process.stdout.close()
            if video is not None:
                try:
                    video.close()
                    result["video"] = (directory / "preview.mp4").stat().st_size > 0
                except (RuntimeError, OSError) as exc:
                    result["video_error"] = str(exc)
            (directory / "result.json").write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        return result

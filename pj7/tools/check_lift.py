"""检查 PJ7 的 Lift 环境；默认离屏渲染，可用 --viewer 打开窗口。"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--viewer", action="store_true", help="打开机器人仿真窗口")
    parser.add_argument("--steps", type=int, help="物理控制步数，默认检查 5 步，窗口模式 600 步")
    args = parser.parse_args()
    steps = args.steps if args.steps is not None else (600 if args.viewer else 5)
    if steps < 1:
        parser.error("steps 必须大于零")

    # 图形后端必须在导入 MuJoCo / OpenGL 前选择。
    os.environ["MUJOCO_GL"] = "glfw" if args.viewer else "osmesa"
    if args.viewer:
        os.environ.pop("PYOPENGL_PLATFORM", None)
    else:
        os.environ["PYOPENGL_PLATFORM"] = "osmesa"

    import mujoco
    import numpy as np
    from PIL import Image
    import robosuite

    output = Path(__file__).resolve().parents[1] / "results"
    output.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, "-m", "pip", "check"], check=True)
    versions = subprocess.check_output(
        [sys.executable, "-m", "pip", "list", "--format=freeze"], text=True
    )
    (output.parent / "requirements-sim.txt").write_text(versions, encoding="utf-8")
    np.random.seed(42)
    env = robosuite.make(
        env_name="Lift",
        robots="Panda",
        has_renderer=args.viewer,
        has_offscreen_renderer=True,
        renderer="mjviewer" if args.viewer else "mujoco",
        use_camera_obs=True,
        camera_names="agentview",
        camera_heights=256,
        camera_widths=256,
        control_freq=20,
        horizon=max(steps, 50),
        ignore_done=True,
    )
    try:
        obs = env.reset()
        image = obs["agentview_image"]
        if image.shape != (256, 256, 3) or int(image.max()) == int(image.min()):
            raise RuntimeError(f"相机输出异常：shape={image.shape}")
        Image.fromarray(np.flipud(image)).save(output / "lift_scene.png")
        low, high = env.action_spec
        action = np.clip(np.zeros(env.action_dim), low, high)
        completed = 0
        print("Lift 已加载；目前执行零动作检查，还没有训练抓取策略。", flush=True)
        if args.viewer:
            print("窗口模式：约运行 30 秒，也可在终端按 Ctrl+C 结束。", flush=True)
        for _ in range(steps):
            start = time.monotonic()
            obs, reward, done, info = env.step(action)
            if not np.isfinite(obs["robot0_eef_pos"]).all():
                raise RuntimeError("末端位置出现非有限值")
            completed += 1
            if args.viewer:
                env.render()
                time.sleep(max(0.0, 1.0 / 20 - (time.monotonic() - start)))
        result = {
            "python": sys.version.split()[0],
            "mujoco": mujoco.__version__,
            "robosuite": robosuite.__version__,
            "task": "Lift",
            "robot": "Panda",
            "action_dim": env.action_dim,
            "image_shape": list(image.shape),
            "physics_steps_checked": completed,
            "renderer": "glfw" if args.viewer else "osmesa",
            "purpose": "Environment smoke test only; no trained policy or success-rate evaluation",
            "observation_keys": list(obs.keys()),
        }
        record = output / ("lift_viewer_check.json" if args.viewer else "lift_environment_check.json")
        record.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print("环境检查通过：", json.dumps(result, ensure_ascii=False), flush=True)
        print("场景图片：", output / "lift_scene.png", flush=True)
    except KeyboardInterrupt:
        print("已结束窗口检查。", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()

"""Web adapter for the released ACT-PushT full-vision policy."""

import base64
import hashlib
import json
import math
import numbers
import sys
from pathlib import Path

OBJECT_LIMITS = {"x": (-.16, .01), "y": (-.12, .12), "yaw": (-math.pi, math.pi)}
GOAL_LIMITS = {"x": (-.10, -.04), "y": (-.035, .035)}
HORIZON = 2400
DISPLAY_SIZE = 320
PUSH_T_MODEL = "Vision-ACT v3"


def validate_scene(value):
    mode, seed = value.get("mode"), value.get("seed")
    if type(seed) is not int or not 0 <= seed <= 4294967295:
        raise ValueError("种子必须是 0 到 4294967295 的整数")
    scene = {"task": "PushT", "mode": mode, "seed": seed}
    if mode == "random":
        return scene
    if mode != "manual":
        raise ValueError("请选择随机场景或手动摆放")
    for key, limits, label in (("block", OBJECT_LIMITS, "T 块"), ("goal", GOAL_LIMITS, "目标")):
        pose = value.get(key)
        if not isinstance(pose, dict) or set(pose) != set(limits):
            raise ValueError(f"{label}位姿字段无效")
        for axis, (lo, hi) in limits.items():
            coordinate = pose[axis]
            if isinstance(coordinate, bool) or not isinstance(coordinate, numbers.Real) or not lo <= coordinate <= hi:
                raise ValueError(f"{label}的 {axis} 超出场景范围")
        scene[key] = pose
    if math.hypot(scene["block"]["x"] - scene["goal"]["x"], scene["block"]["y"] - scene["goal"]["y"]) < .03 and abs(scene["block"]["yaw"]) < .35:
        raise ValueError("起点太接近目标，请将 T 块移远一些或增大旋转角度")
    return scene


def model_card(repo):
    if repo is None or not (repo / "models.json").is_file():
        raise ValueError("找不到 ACT-PushT 源码，请检查 PUSH_T_REPO")
    spec = json.loads((repo / "models.json").read_text(encoding="utf-8"))["full-vision"]
    checkpoint = repo / spec["checkpoint"]
    if not checkpoint.is_file():
        raise ValueError("Push-T 权重尚未下载，请运行 preview_pusht.py --download-only")
    return spec, checkpoint


def preview_layout(seed):
    import numpy as np

    # Match the independent seeded layout sampler in FullRandomPushT.reset_task.
    rng = np.random.default_rng(seed)
    goal = [rng.uniform(*limits) for limits in GOAL_LIMITS.values()]
    for _ in range(100):
        x, y, yaw = (rng.uniform(*limits) for limits in OBJECT_LIMITS.values())
        if math.hypot(x - goal[0], y - goal[1]) >= .03 or abs(yaw) >= .35:
            break
    return {"block": {"x": x, "y": y, "yaw": yaw}, "goal": dict(zip(GOAL_LIMITS, goal))}


class Cancelled(Exception):
    pass


def reset_manual(env, scene, cancel):
    import numpy as np
    from precision_env import STEP, VERTICES, rotation
    from shapely.geometry import Point, Polygon

    block, goal = scene["block"], scene["goal"]
    xy = np.array([block["x"], block["y"]])
    angle = block["yaw"]
    env.rng = np.random.default_rng(scene["seed"])
    env.placement_initializer.rng = env.rng
    env.goal = np.zeros(3)
    env.reset()
    site = env.robots[0].eef_site_id["right"]
    env.fixed_orientation = env.sim.data.site_xmat[site].reshape(3, 3).copy()
    env.goal[:] = [goal["x"], goal["y"], 0]
    goal_body = env.sim.model.body_name2id("goal")
    env.sim.model.body_pos[goal_body, :2] = env.goal[:2]
    env.sim.model.body_quat[goal_body] = [1, 0, 0, 0]

    clearance = Polygon(VERTICES @ rotation(angle).T + xy).buffer(.032, join_style=2)
    candidates = np.array([[-.22, 0], [-.07, -.20], [-.07, .20], [.08, 0],
                           [-.20, -.17], [-.20, .17], [.06, -.17], [.06, .17]])
    safe = [point for point in candidates if not clearance.covers(Point(point))]
    if not safe:
        raise ValueError("该布局下找不到推杆初始位置，请调整 T 块")
    start = max(safe, key=lambda point: np.linalg.norm(point - xy))
    joint = env.cube.joints[0]
    env.sim.data.set_joint_qpos(joint, np.array([.35, .35, .817, 1., 0., 0., 0.]))
    env.sim.data.qvel[:] = 0
    env.sim.forward()
    for step in range(350):
        if cancel.is_set():
            raise Cancelled
        env.move(np.clip((start - env.xy()) / STEP, -1, 1))
        if step > 80 and np.linalg.norm(start - env.xy()) < .0008:
            break
    if clearance.covers(Point(env.xy())):
        raise ValueError("推杆无法在 T 块外安全就位，请调整 T 块")

    pose = np.r_[xy, .817, math.cos(angle / 2), 0., 0., math.sin(angle / 2)]
    env.sim.data.set_joint_qpos(joint, pose)
    env.sim.data.qvel[:] = 0
    env.sim.forward()
    for _ in range(8):
        env.move(np.zeros(2))
    position, yaw = env.pose()
    yaw_error = math.atan2(math.sin(yaw - angle), math.cos(yaw - angle))
    if np.linalg.norm(position[:2] - xy) > .002 or abs(yaw_error) > math.radians(2) or env.metrics()["tilt"] >= .2:
        raise ValueError("T 块在初始化时发生明显移动或倾斜，请调整布局")
    env.timestep = 0
    env.done = False


class PushTModel:
    def __init__(self, repo):
        spec, checkpoint = model_card(repo)
        with checkpoint.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != spec["sha256"]:
            raise ValueError("Push-T 权重 SHA256 与发布清单不符，请重新下载")
        sys.path.insert(0, str(repo))
        from act_v2.full_random_vision import FullVisionACTPolicy

        self.policy = FullVisionACTPolicy(checkpoint_path=checkpoint, weight_kind="ema", **spec["inference"])
        self.identity = {"model": PUSH_T_MODEL, "checkpoint_sha256": digest, "inference": spec["inference"]}

    def rollout(self, run, output):
        import cv2
        import imageio_ffmpeg
        import numpy as np
        import torch
        from act_v2.full_random_env import CAMERAS, make_full_env, observe_full

        result = {**self.identity, "task": "PushT", "source": run.source, "run_id": run.id,
                  "scene": run.scene, "steps": 0, "max_coverage": 0., "max_tilt": 0.,
                  "status": "cancelled", "success": None, "termination": "cancelled", "message": "已停止"}
        directory = output / run.id
        directory.mkdir(parents=True)
        run.directory = directory
        save_json(directory / "request.json", run.scene)
        env = None
        writer = None
        last_metrics = {}
        try:
            if run.cancel.is_set():
                raise Cancelled
            env = make_full_env(images=True)
            seed = run.scene["seed"]
            if run.scene["mode"] == "manual":
                reset_manual(env, run.scene, run.cancel)
            else:
                env.reset_task(seed)
            self.policy.reset(seed)
            torch.manual_seed(seed)
            result["initial_state"] = scene_state(env)
            save_json(directory / "initial_state.json", result["initial_state"])
            if run.cancel.is_set():
                raise Cancelled
            writer = imageio_ffmpeg.write_frames(
                str(directory / "preview.mp4"), (2 * DISPLAY_SIZE, DISPLAY_SIZE),
                fps=10, codec="libx264", pix_fmt_in="rgb24", pix_fmt_out="yuv420p",
                output_params=["-movflags", "+faststart"], ffmpeg_log_level="error",
            )
            writer.send(None)

            def publish(step, metrics):
                images = [env.sim.render(width=DISPLAY_SIZE, height=DISPLAY_SIZE, camera_name=name)[::-1].copy()
                          for name in CAMERAS]
                writer.send(np.ascontiguousarray(np.concatenate(images, axis=1)))
                cameras = {}
                for name, image in zip(CAMERAS, images):
                    success, encoded = cv2.imencode(".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
                                                    [cv2.IMWRITE_JPEG_QUALITY, 80])
                    if success:
                        cameras[name] = "data:image/jpeg;base64," + base64.b64encode(encoded).decode("ascii")
                run.publish({"task": "PushT", "step": step, **scene_state(env), "coverage": metrics["coverage"],
                             "tilt": metrics["tilt"], "max_coverage": result["max_coverage"], "cameras": cameras})

            publish(0, env.metrics())
            termination = "horizon"
            for step in range(1, HORIZON + 1):
                if run.cancel.is_set():
                    raise Cancelled
                env.move(self.policy.action(observe_full(env)))
                last_metrics = env.metrics()
                run.step = result["steps"] = step
                # The release evaluator aggregates float32 metrics after each action.
                result["max_coverage"] = max(result["max_coverage"], float(np.float32(last_metrics["coverage"])))
                result["max_tilt"] = max(result["max_tilt"], float(np.float32(last_metrics["tilt"])))
                if last_metrics["coverage"] >= .95:
                    termination = "coverage"
                elif last_metrics["tilt"] > .2 or last_metrics["z"] < .79 or abs(env.xy()).max() > .35:
                    termination = "safety_limit"
                terminal = termination != "horizon" or step == HORIZON
                if step % 2 == 0 or terminal:
                    publish(step, last_metrics)
                if terminal:
                    break
            success = result["max_coverage"] >= .95 and result["max_tilt"] < .2
            result.update(status="completed" if success else "failed", success=success, termination=termination,
                          message="推块成功" if success else "本局未达到成功条件")
        except Cancelled:
            pass
        finally:
            try:
                if writer is not None:
                    writer.close()
            finally:
                if env is not None:
                    env.close()
        result.update(final_coverage=last_metrics.get("coverage"), final_tilt=last_metrics.get("tilt"))
        video = directory / "preview.mp4"
        result["video"] = video.name if video.is_file() and video.stat().st_size else None
        save_json(directory / "result.json", result)
        return result


def scene_state(env):
    position, yaw = env.pose()
    eef = env.sim.data.site_xpos[env.robots[0].eef_site_id["right"]]
    quaternion = env.sim.data.body_xquat[env.cube_body_id]
    sim = env.sim
    robot_links = [sim.data.body_xpos[sim.model.body_name2id(f"robot0_link{index}")].tolist()
                   for index in range(8)]
    return {
        "block": {**dict(zip(("x", "y", "z"), map(float, position))), "yaw": yaw,
                  "quaternion": quaternion.tolist()},
        "goal": {"x": float(env.goal[0]), "y": float(env.goal[1])},
        "eef": dict(zip(("x", "y", "z"), map(float, eef))),
        "robot_links": robot_links,
    }


def save_json(path: Path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")

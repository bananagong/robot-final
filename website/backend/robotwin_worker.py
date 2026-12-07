"""One isolated native RoboTwin episode. CLI and web consume the same request.json."""
import argparse
import base64
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from robotwin_bridge import validate_request


def weights(release, single=False):
    manifest = json.loads((release / "manifest.json").read_text())
    ensembles = manifest["ensembles"]
    if single:
        ensembles = {"policy": ensembles["policy"]}
    paths = {}
    for members in ensembles.values():
        for name in members:
            if name in paths:
                continue
            info = manifest["included_weights"][name]
            path = release / info["relative_path"]
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            if digest.hexdigest() != info["sha256"]:
                raise ValueError(f"权重校验失败：{name}")
            paths[name] = str(path)
    return {key: ",".join(paths[name] for name in members) for key, members in ensembles.items()}


def native_layout(scene):
    import numpy as np
    from pointworld_robotwin_train.shapes import footprint, TABLE_REGION
    from pointworld_robotwin_v2.geometry import Pose
    from pointworld_dp3.multi_object import initial_tip_for_layout
    from shapely.geometry import Point

    layout, goals = [], []
    occupied = {"start": [], "goal": []}
    for obj in scene["objects"]:
        shape = obj["shape"]
        for key in occupied:
            p = obj[key]
            xy = np.array([p["x"], p["y"]], dtype=float) / 1000
            yaw = math.radians(p["angle"])
            poly = footprint(shape, xy, yaw)
            if not TABLE_REGION.covers(poly):
                raise ValueError(f"{shape} {key} 轮廓超出桌面")
            if any(poly.intersects(other) for other in occupied[key]):
                raise ValueError(f"{shape} {key} 轮廓与其他轮廓重叠或贴边")
            occupied[key].append(poly)
            if key == "start":
                layout.append((shape, xy, yaw))
            else:
                goals.append((shape, Pose(xy, yaw)))
    tip = initial_tip_for_layout(occupied["start"])
    if any(Point(*tip).distance(p) < .022 for p in occupied["start"]):
        raise ValueError("机械臂起始位置空间不足，请调整布局")
    return layout, goals, tip


def observed_task(base, layout, goals, output, seed):
    """Observe the native environment without adding cameras/annotations to policy inputs."""
    import cv2
    import numpy as np
    import sapien
    from pointworld_dp3.multi_object import object_coverage
    from pointworld_robotwin_train.geometry import Geometry
    from pointworld_robotwin_train.benchmark import score
    from pointworld_robotwin_train.shapes import footprint

    single = len(layout) == 1
    folder = (layout[0][0] if single else f"multi{len(layout)}") + f"-{seed}"
    trace = output / folder / "steps.jsonl"
    geometries = [Geometry(shape) for shape, _, _ in layout]
    last = {"step": 0, "active": 0 if single else None, "park": False, "objects": []}

    class ObservedTask(base):
        observer = None
        last_time = 0
        offset = 0

        def setup(self, *args, **kwargs):
            super().setup(*args, **kwargs)
            camera = self.scene.add_camera(name="web_overview", width=768, height=512,
                                           fovy=np.deg2rad(48), near=.05, far=4.)
            eye = np.array([.02, .58, 1.52])
            forward = np.array([0., -.04, .755]) - eye
            forward /= np.linalg.norm(forward)
            left = np.cross([0., 0., 1.], forward)
            left /= np.linalg.norm(left)
            matrix = np.eye(4)
            matrix[:3, :3] = np.column_stack([forward, left, np.cross(forward, left)])
            matrix[:3, 3] = eye
            camera.entity.set_pose(sapien.Pose(matrix))
            self.observer = camera
            initial = [p.tolist() for p in self.poses()]
            (output / "initial_state.json").write_text(json.dumps(initial))
            self.observe(force=True)

        def observe(self, force=False):
            if (output / "cancel").exists() and not force:
                raise InterruptedError("已停止")
            if self.observer is None or (not force and time.monotonic()-self.last_time < .12):
                return
            self.last_time = time.monotonic()
            if trace.is_file():
                with trace.open(encoding="utf-8") as f:
                    f.seek(self.offset)
                    for line in f:
                        row = json.loads(line)
                        last["step"] = row["step"]
                    self.offset = f.tell()
            self.scene.update_render()
            self.observer.take_picture()
            rgb = np.uint8(np.clip(self.observer.get_picture("Color")[:, :, :3], 0, 1)*255)
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            projection = self.observer.get_intrinsic_matrix() @ self.observer.get_extrinsic_matrix()[:3]
            objects = []
            for i, ((shape, goal), geometry) in enumerate(zip(goals, geometries)):
                if single:
                    metrics = score(self, geometry, goal)
                    coverage, done = metrics["coverage"], metrics["success"]
                else:
                    coverage, done, _ = object_coverage(self, i, geometry, goal)
                objects.append(dict(shape=shape, coverage=float(coverage), done=bool(done)))
                points = np.array(footprint(shape, goal.xy, goal.yaw).exterior.coords)
                outline = np.column_stack([points, np.full(len(points), .741+self.table_z_bias), np.ones(len(points))])
                uv = outline @ projection.T
                px = np.rint(uv[:, :2]/uv[:, 2:]).astype(np.int32)
                cv2.polylines(bgr, [px], True, [(49,94,184),(103,124,73),(176,110,82)][i], 2, cv2.LINE_AA)
            last["objects"] = objects
            ok, jpeg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if not ok:
                raise ValueError("SAPIEN 相机编码失败")
            frame = {**last, "jpeg": base64.b64encode(jpeg).decode("ascii")}
            print("ROBOTWIN_FRAME", json.dumps(frame), flush=True)

        def move_tip(self, *args, **kwargs):
            result = super().move_tip(*args, **kwargs)
            self.observe()
            return result

        def capture_clip(self, *args, **kwargs):
            result = super().capture_clip(*args, **kwargs)
            self.observe()
            return result

        def close(self):
            try:
                self.observe(force=True)
            finally:
                self.observer = None
                super().close()

    return ObservedTask, last


def episode(args, routes, scene):
    from pointworld_dp3 import multi_object as multi, rollout
    from pointworld_robotwin_train.shape_spectrum import register_shapes
    register_shapes()
    layout, goals, tip = native_layout(scene)
    root = args.output / "work"
    rollout.prepare_meshes(root)
    seed, count = scene["seed"], len(layout)
    ctx = rollout.Context(root, args.robotwin, routes["policy"])
    factory, last = observed_task(ctx.factory, layout, goals, args.output, seed)
    ctx.factory = factory
    if count == 1:
        spec = dict(actor="student", shape=layout[0][0], use_subgoal=True, wrist_recovery=True)
        # The release exposes a scene generator rather than a layout argument.
        # This interpreter owns exactly one episode.
        rollout.generate_single_full_random = lambda rng, shape, geometry: (layout, goals[0][1])
        row = rollout.run_episode(ctx, spec, dict(seed=seed, scene="full_random"), args.output)
        success = row["success"]
    else:
        # Read the release's preset options, including all recovery switches.
        random_mode = scene["mode"] == "random"
        opts = multi.parse_args(["--controller-preset","unified_v36","--robotwin",str(args.robotwin),
                                 "--root",str(root),"--policy",routes["policy"],"--seeds",str(seed),
                                 "--n-objects",str(count),"--output",str(args.output),
                                 *(["--full-random"] if random_mode else [])])
        flags = {k:v for k,v in vars(opts).items() if type(v) is bool and k in
                 inspect.signature(multi.run_multi_object_episode).parameters}
        flags["full_random"] = random_mode
        # The release CLI enables every cumulative preset from v24 through v36.
        flags.update({f"unified_v{version}": True for version in range(24, 37)})
        generator = "generate_full_random_layout" if random_mode else "generate_multi_object_layout"
        setattr(multi, generator, lambda rng, shapes, n_objects: (layout, goals, tip))
        goal_indices = {id(goal): i for i, (_, goal) in enumerate(goals)}
        clamp = multi.clamp_back_wall_subgoal
        execute_pick = multi.execute_tamp_pick_candidates

        def track_goal(subgoal, obs_pose, final_goal, parking_target=None):
            last.update(active=goal_indices[id(final_goal)], park=parking_target is not None)
            return clamp(subgoal, obs_pose, final_goal, parking_target)

        def track_pick(env, pose, geometry, bystanders, action, **kwargs):
            last.update(active=int(action["obj_idx"]), park=action["mode"] == "cycle_break_pick")
            return execute_pick(env, pose, geometry, bystanders, action, **kwargs)

        multi.clamp_back_wall_subgoal = track_goal
        multi.execute_tamp_pick_candidates = track_pick
        row = multi.run_multi_object_episode(factory, args.robotwin, ctx.gripper, ctx.student, None,
                seed, [s for s,_,_ in layout], count, args.output, **flags,
                max_replans_per_obj=42 if random_mode else 38,
                finger_footprint=rollout.closed_panda_footprint(args.robotwin),
                edge_student=rollout.Student(routes["edge_policy"]),
                triangle_student=rollout.Student(routes["triangle_policy"]),
                bystander_student=rollout.Student(routes["bystander_policy"]))
        success = row.get("all_success", False)
    (args.output / "trial.json").write_text(json.dumps(row, default=lambda v:v.tolist()))
    error = row["status"] == "error"
    return dict(status="error" if error else "completed", termination=row["status"],
                success=None if error else bool(success), steps=row.get("steps", row.get("total_replans",0)),
                objects=last["objects"], message=row.get("error") or ("全部到位" if success else "未全部到位"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--release", type=Path, required=True)
    p.add_argument("--robotwin", type=Path, required=True)
    p.add_argument("--gpu", default="0")
    p.add_argument("--probe", action="store_true")
    p.add_argument("--request", type=Path)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    if not a.probe and not (a.output and a.request):
        p.error("provide --probe or both --request and --output")
    a.release, a.robotwin = a.release.resolve(), a.robotwin.resolve()
    if a.output:
        a.output = a.output.resolve()
        a.output.mkdir(parents=True, exist_ok=True)
    try:
        uuid = subprocess.check_output(["nvidia-smi", "-i", a.gpu, "--query-gpu=uuid", "--format=csv,noheader"], text=True).strip()
        os.environ["CUDA_VISIBLE_DEVICES"] = uuid
        sys.path[:0] = [str(a.release/"source"), str(a.release/"teacher-frozen"), str(a.robotwin)]
        scene = None if a.probe else validate_request(json.loads(a.request.read_text(encoding="utf-8")))
        os.chdir(a.robotwin)
        from pointworld_dp3 import rollout, multi_object
        import sapien
        import cv2
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("PyTorch 无法使用 CUDA")
        rollout.pin_renderer()
        routes = weights(a.release, single=bool(scene and len(scene["objects"]) == 1))
        if a.probe:
            # The same GPU selection and RenderSystem as pin_renderer().
            from pointworld_robotwin_train.scale_collect import task_factory
            from pointworld_robotwin_v2.task import PushTTask
            from imageio_ffmpeg import get_ffmpeg_exe
            subprocess.run([get_ffmpeg_exe(), "-version"], check=True, stdout=subprocess.DEVNULL)
            if not callable(task_factory):
                raise RuntimeError("发布包缺少 RoboTwin 场景构造函数")
            if not (a.robotwin/"assets/embodiments/franka-panda/panda.urdf").is_file():
                raise ValueError("缺少 RoboTwin Panda 资产")
            device = sapien.Device("cuda:0")
            probe_scene = sapien.Scene([sapien.physx.PhysxCpuSystem(), sapien.render.RenderSystem(device)])
            camera = probe_scene.add_camera("probe", 32, 32, 1., .1, 3.)
            probe_scene.update_render()
            camera.take_picture()
            camera.get_picture("Color")
        else:
            result = episode(a, routes, scene)
            (a.output/"outcome.json").write_text(json.dumps(result, ensure_ascii=False))
    except Exception as exc:
        if a.output and not a.probe:
            (a.output/"outcome.json").write_text(json.dumps(dict(status="error", termination="error",
                    success=None, message=str(exc)), ensure_ascii=False))
        traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

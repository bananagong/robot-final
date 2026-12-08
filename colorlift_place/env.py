"""Place 任务环境：在 B3 ColorLift 上追加固定容器和第 5 段"放入容器"判据。

继承关系刻意保持简单：

    robosuite Lift
      └── colorlift.env.ColorLift     （原 B3：三色方块 + 抓取保持判据）
            └── PlaceColorLift        （本文件：加容器 + 放置判据）

原有 B3 的 step()/reward()/_check_success() 一行不改；新增的只有：
  * _load_model 里把容器加入场景；
  * _score_step 末尾追加放置状态与 place_success；
  * step() 不因 place_success 提前结束（让方块真正落稳）。
"""
import os

import numpy as np
import mujoco

from colorlift.config import CAMERAS, COLORS
from colorlift.env import ColorLift, RGBA
from catlab_assets import CubeObject
from lift_act.env import camera_quat
from robosuite.environments.manipulation.lift import Lift
from robosuite.models.tasks import ManipulationTask

from .config import PHASES, PlaceConfig, colorlift_dataclass_config
from .container import ContainerObject


class FixedLayoutSampler:
    """网页提交的固定布局：位置、朝向、颜色顺序全部照搬，不做随机化。"""

    def __init__(self, objects, env):
        self.objects, self.env = list(objects), env
        self.rng = env.rng

    def sample(self):
        result = {}
        for slot, obj in enumerate(self.objects):
            angle = self.env.layout["yaw"][slot]
            position = np.r_[self.env.layout["xy"][slot],
                             self.env.config.table_height + self.env.config.cube_size / 2]
            result[obj.name] = (position, np.array([np.cos(angle / 2), 0, 0, np.sin(angle / 2)]), obj)
        return result

    def reset(self):
        pass

    def add_objects(self, objects):
        pass


class BoundedColorSampler:
    """原 ColorSampler 的矩形区域版本：保证方块中心落在容器内腔之外。

    原 B3 用 xy_limit 作圆形采样半径；Place 任务里 +Y 侧被容器占据，因此
    用显式的 x/y 区间，并保留原有的最小间距检查。
    """

    def __init__(self, objects, config, rng, x_range, y_range):
        self.objects, self.config, self.rng = objects, config, rng
        self.x_range = tuple(float(v) for v in x_range)
        self.y_range = tuple(float(v) for v in y_range)

    def sample(self):
        cfg = self.config
        minimum = max(cfg.min_center_distance, np.sqrt(2) * cfg.cube_size + 0.005)
        result, positions = {}, []
        for index in self.rng.permutation(len(self.objects)):
            obj = self.objects[index]
            for _ in range(4000):
                xy = np.array([self.rng.uniform(*self.x_range), self.rng.uniform(*self.y_range)])
                if all(np.linalg.norm(xy - other) >= minimum for other in positions):
                    break
            else:
                raise RuntimeError("Could not place the cubes outside the container; widen the sampling range")
            positions.append(xy)
            yaw = self.rng.uniform(-cfg.yaw_limit, cfg.yaw_limit)
            pos = np.r_[xy, cfg.table_height + cfg.cube_size / 2]
            result[obj.name] = (pos, np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]), obj)
        return result

    def reset(self):
        self.objects = []

    def add_objects(self, objects):
        self.objects.extend(objects if isinstance(objects, (list, tuple)) else [objects])


class PlaceColorLift(ColorLift):
    """在 ColorLift 基础上加一个固定容器，并判定"方块放进容器"。

    新增的基础属性：
      place            PlaceConfig，容器几何与放置判据
      container        静态箱体对象
      container_body_id / container_geom_ids
    """

    def __init__(self, robots="Panda", *, config=None, place=None, target_color=None, **kwargs):
        self.place = place or PlaceConfig()
        self.layout = None
        self.container = None
        self.container_body_id = None
        self.container_geom_ids = set()
        self._container_geom_ids = set()
        self.settlement = None
        kwargs.setdefault("horizon", config.horizon if config is not None else 550)
        super().__init__(robots=robots, config=config, target_color=target_color, **kwargs)

    # ------------------------------------------------------------------
    def _load_model(self):
        """与 colorlift.env.ColorLift._load_model 相同，唯一区别是把容器一并
        放进 ManipulationTask；相机、颜色物体、摆放流程保持原样。"""
        self.table_offset[2] = self.config.table_height
        # 直接调用 Lift._load_model，跳过 ColorLift 自带的物体组装。
        Lift._load_model(self)
        arena = self.model.mujoco_arena
        for name, pos in zip(CAMERAS, [[0, -0.52, 1.23], [0.52, 0.02, 1.23]]):
            arena.set_camera(name, pos=pos, quat=camera_quat(pos, [0, 0, 0.85]),
                             camera_attribs={"fovy": "44"})
        self.color_objects = {color: CubeObject(color + "_cube", size=self.config.cube_size,
                                                mass=self.config.cube_mass, rgba=RGBA[color])
                              for color in COLORS}
        self.cube = self.color_objects[self.target_color]
        self.container = ContainerObject(
            "container",
            inner_half=self.place.container_inner_half,
            wall_thickness=self.place.container_wall_thickness,
            wall_height=self.place.container_wall_height,
            floor_thickness=self.place.container_floor_thickness,
            position=(self.place.container_center_xy[0], self.place.container_center_xy[1],
                      self.place.table_height),
            rgba=self.place.container_rgba,
        )
        x_range = getattr(self.config, "sampling_x_range", (-self.place.base["xy_limit"],
                                                           self.place.base["xy_limit"]))
        y_range = getattr(self.config, "sampling_y_range", (-self.place.base["xy_limit"],
                                                           self.place.base["xy_limit"]))
        objects = list(self.color_objects.values())
        if getattr(self, "layout", None) is not None:
            self.placement_initializer = FixedLayoutSampler(objects, self)
        else:
            self.placement_initializer = BoundedColorSampler(
                objects, self.config, self.rng, x_range, y_range)
        self.model = ManipulationTask(arena, self.model.mujoco_robots,
                                      [*self.color_objects.values(), self.container])

    # ------------------------------------------------------------------
    def _setup_references(self):
        super()._setup_references()
        self.container_body_id = self.sim.model.body_name2id(self.container.root_body)
        self.container_geom_ids = {self.sim.model.geom_name2id(name)
                                   for name in self.container.contact_geoms}
        self._container_geom_ids = set(self.container_geom_ids)
        # 记下"物理槽位 -> 初始颜色"的映射；reset_layout 时颜色会重新分配，
        # 但 body/geom id 是按物理槽位固定的，所以这里保留一份原始对应关系。
        self._physical_objects = [self.color_objects[color] for color in COLORS]
        self._physical_ids = {
            "body": [self.color_body_ids[color] for color in COLORS],
            "contact": [self.color_geom_ids[color] for color in COLORS],
            "visual": [self.color_visual_geom_ids[color] for color in COLORS],
        }

    def _reset_internal(self):
        # 若本次是固定布局，先把"颜色 -> 物理槽位"重新绑定，再由父类完成重置。
        if getattr(self, "layout", None) is not None and getattr(self, "_physical_ids", None):
            self.color_objects = {color: self._physical_objects[slot]
                                  for slot, color in enumerate(self.layout["colors_by_slot"])}
            self.color_body_ids = {color: self._physical_ids["body"][slot]
                                   for slot, color in enumerate(self.layout["colors_by_slot"])}
            self.color_geom_ids = {color: self._physical_ids["contact"][slot]
                                   for slot, color in enumerate(self.layout["colors_by_slot"])}
            self.color_visual_geom_ids = {color: self._physical_ids["visual"][slot]
                                          for slot, color in enumerate(self.layout["colors_by_slot"])}
            self.cube = self.color_objects[self.target_color]
            # 颜色随槽位变化时，渲染颜色也要跟着变，否则相机看到的是旧颜色。
            model = self.sim.model._model
            for color, geom_ids in self.color_visual_geom_ids.items():
                for geom_id in geom_ids:
                    model.geom_rgba[geom_id] = RGBA[color]
        super()._reset_internal()
        self._reset_scoring()

    # ------------------------------------------------------------------
    def assert_no_overlap(self):
        if self.layout is None:
            return super().assert_no_overlap()
        # The base class uses circumscribed circles, which reject edge neighbours.
        from shapely.geometry import Polygon
        from itertools import combinations
        shapes = []
        for bid in self.color_body_ids.values():
            rotation = self.sim.data.body_xmat[bid].reshape(3, 3)
            xy = self.sim.data.body_xpos[bid, :2]
            h = self.config.cube_size / 2
            offsets = np.array([[-h,-h],[h,-h],[h,h],[-h,h]])
            shapes.append(Polygon(xy + offsets @ rotation[:2,:2].T))
        if any(a.intersection(b).area > 1e-7 for a, b in combinations(shapes, 2)):
            raise ValueError("方块实际轮廓重叠")

    def _container_collisions(self):
        """机器人和方块与容器侧壁的接触（法向力超过阈值才算）。"""
        categories, peak = set(), 0.0
        wrench = np.zeros(6)
        for index, contact in enumerate(self.sim.data.contact):
            a, b = int(contact.geom1), int(contact.geom2)
            other = None
            if a in self._container_geom_ids:
                other = b
            elif b in self._container_geom_ids:
                other = a
            if other is None:
                continue
            if other in self.robot_geom_ids:
                category = "robot_container"
            elif any(other in geoms for geoms in self.color_geom_ids.values()):
                category = "cube_container"
            else:
                continue
            mujoco.mj_contactForce(self.sim.model._model, self.sim.data._data, index, wrench)
            force = abs(float(wrench[0]))
            if force >= self.config.collision_force_n:
                categories.add(category)
                peak = max(peak, force)
        return sorted(categories), peak

    def _score_step(self):
        # 先用原 B3 逻辑算抓取/抬升/碰撞，得到完整的 info 字典。
        info = super()._score_step()
        place, episode = self.place, self._episode
        cube_position = self.sim.data.body_xpos[self.color_body_ids[self.target_color]].copy()
        cube_xy = cube_position[:2]
        linear = float(np.linalg.norm(self.sim.data.get_body_xvelp(self.cube.root_body)))
        angular = float(np.linalg.norm(self.sim.data.get_body_xvelr(self.cube.root_body)))
        gripper_gap = float(np.abs(self._gripper_qpos).sum())
        grasping_target = bool(self._check_grasp(self.robots[0].gripper,
                                                 self.color_objects[self.target_color]))
        released = gripper_gap >= place.release_gap and episode.get("target_grasped_ever", False)

        rotation = self.sim.data.body_xmat[self.color_body_ids[self.target_color]].reshape(3, 3)
        extent = np.abs(rotation).sum(axis=1) * self.config.cube_size / 2
        inside = bool(np.all(np.abs(cube_xy - place.container_center_xy) + extent[:2]
                             <= place.container_inner_half - place.place_tolerance))
        on_floor = abs(cube_position[2] - extent[2] - place.floor_top) <= .002
        if inside:
            # "进入容器"是一次性事件：方块中心第一次落进内腔就记住。
            episode["carried_over_container"] = True
            episode["placed_in_container"] = True
        if released and episode["release_step"] is None:
            episode["release_step"] = episode["control_steps"]
            episode["target_released"] = True

        settled = (linear <= place.settle_linear_speed and angular <= place.settle_angular_speed)
        below_rim = float(cube_position[2]) < place.rim_height
        placed_now = bool(inside and below_rim and on_floor and settled and released
                          and not info.get("target_grasped", False))
        drift = 0.0 if self._place_anchor is None else float(np.linalg.norm(cube_position - self._place_anchor))
        valid = placed_now and drift <= self.config.max_hold_drift
        if valid:
            if episode["place_streak"] == 0:
                self._place_anchor = cube_position.copy()
            episode["place_streak"] += 1
        else:
            episode["place_streak"] = 0
            self._place_anchor = None
        episode["max_place_streak"] = max(episode["max_place_streak"], episode["place_streak"])
        episode["place_drift_m"] = drift
        episode["lift_success"] = bool(info.get("success", False))
        episode["place_success"] = bool(episode["place_streak"] >= place.place_steps
                                        and not info.get("wrong_color_grasp", False))
        container_contacts, container_peak = self._container_collisions()
        episode["container_contact_steps"] += bool(container_contacts)
        info.update({
            "place_streak": episode["place_streak"],
            "place_seconds": episode["place_streak"] / place.hz,
            "max_place_streak": episode["max_place_streak"],
            "place_drift_m": drift,
            "carried_over_container": episode["carried_over_container"],
            "placed_in_container": episode["placed_in_container"],
            "target_released": episode["target_released"],
            "release_step": episode["release_step"],
            "lift_success": episode["lift_success"],
            "place_success": episode["place_success"],
            "gripper_gap_m": gripper_gap,
            "grasp": grasping_target,
            "inside_container": inside, "on_floor": bool(on_floor),
            "below_rim": below_rim,
            "settled": settled,
            "container_contacts": container_contacts,
            "container_contact_steps": episode["container_contact_steps"],
            "container_contact_peak_n": container_peak,
            "container_center_xy": list(place.container_center_xy),
            "container_rim_height_m": place.rim_height,
            "place_tolerance_m": place.place_tolerance,
        })
        # 原 B3 的 success 字段含义保持不变：仅表示"抬起并保持成功"。
        # 放置成功用独立的 place_success 表达，不覆盖 success。
        return info

    def step(self, action):
        # 本步观测到的夹爪开口，_score_step 用它判断"是否已松开"（只读机器人本体感觉）。
        self._gripper_qpos = np.asarray(self._get_observations()["robot0_gripper_qpos"]).copy()
        obs, _, done, info = super().step(action)
        # 原 B3 在"抬起并保持成功"时就结束回合；Place 任务必须继续走完第 5 段。
        # 因此这里只保留"错色抓取"和"放置成功"两种终止条件。
        if done and not info.get("wrong_color_grasp"):
            done = bool(info.get("place_success"))
        info["success"] = info["place_success"]
        return obs, float(info["success"]), bool(done), info

    def _reset_scoring(self):
        """只重置评分状态，不动物理。布局静置检查会把这一步单独做一次。"""
        import copy
        fresh = copy.deepcopy(self._episode)
        for key, value in {
            "carried_over_container": False, "placed_in_container": False,
            "target_released": False, "release_step": None, "place_streak": 0,
            "max_place_streak": 0, "place_success": False, "lift_success": False,
            "place_drift_m": 0.0, "container_contact_steps": 0,
        }.items():
            fresh[key] = value
        self._episode = fresh
        self._place_anchor = None
        for color in COLORS:
            self._last_grasp_step[color] = -1000
            self._wrong_grasp_streak[color] = 0

    # ------------------------------------------------------------------
    def reset_layout(self, layout, target_color):
        """按网页提交的布局重置，并做 0.5 s 静置检查。

        关键：采样器是在 `_load_model` 时创建的（那时还没有网页布局，只能随机
        采样）。这里必须**同时把采样器换成固定布局版本**，否则方块会被随机
        摆放，网页上的位置与仿真完全对不上。
        """
        from dataclasses import replace
        self.layout = dict(layout)
        self.config = replace(self.config, target_color=target_color)
        self.target_color = target_color
        objects = [self.color_objects[color] for color in COLORS]
        self.placement_initializer = FixedLayoutSampler(objects, self)
        obs = self.reset()
        ids = [self.color_body_ids[color] for color in COLORS]
        before = np.array([self.sim.data.body_xpos[body_id].copy() for body_id in ids])
        for _ in range(round(0.5 * self.config.hz)):
            obs, _, _, _ = self.step(np.r_[np.zeros(6), -1.0])
        after = np.array([self.sim.data.body_xpos[body_id].copy() for body_id in ids])
        tilt = [float(np.arccos(np.clip(self.sim.data.body_xmat[body_id].reshape(3, 3)[2, 2], -1, 1)))
                for body_id in ids]
        drift = np.linalg.norm(after - before, axis=1)
        self.settlement = {
            "max_drift_m": float(drift.max()),
            "drift_by_color": {color: float(value) for color, value in zip(COLORS, drift)},
            "max_height_error_m": float(np.abs(after[:, 2] - (self.config.table_height
                                                             + self.config.cube_size / 2)).max()),
            "max_tilt_rad": float(max(tilt)),
            "positions_after_settle": {color: after[index].tolist() for index, color in enumerate(COLORS)},
        }
        self._reset_scoring()
        self.initial_positions = {color: self.sim.data.body_xpos[body_id].copy()
                                  for color, body_id in self.color_body_ids.items()}
        self.initial_heights = {color: float(position[2])
                                for color, position in self.initial_positions.items()}
        # 阈值可用环境变量调整。默认**不阻塞**：网页提交的布局不保证物理上完全稳定，
        # 静置期间有位移也继续跑，把数值写进结果备查；只有显式设 PLACE_SETTLE_STRICT=1
        # 时才把超限当错误。
        limits = {
            "max_drift_m": float(os.environ.get("PLACE_SETTLE_DRIFT_M", "0.020")),
            "max_height_error_m": float(os.environ.get("PLACE_SETTLE_HEIGHT_M", "0.020")),
            "max_tilt_rad": float(os.environ.get("PLACE_SETTLE_TILT_RAD", "0.150")),
        }
        warn = {"max_drift_m": 0.004, "max_height_error_m": 0.004, "max_tilt_rad": 0.060}
        noisy = [f"{key}={self.settlement[key]:.4f}" for key in limits
                 if self.settlement[key] > warn[key]]
        if noisy:
            detail = "、".join(f"{color}:{value * 1000:.1f}mm"
                              for color, value in self.settlement["drift_by_color"].items())
            print(f"[place] 布局静置有位移（{', '.join(noisy)}；各方块 {detail}），继续运行", flush=True)
        over = [f"{key}={self.settlement[key]:.4f} > {limit:.4f}"
                for key, limit in limits.items() if self.settlement[key] > limit]
        if over and os.environ.get("PLACE_SETTLE_STRICT") == "1":
            raise ValueError("初始场景静置后不稳定（" + "；".join(over)
                             + "）。把方块间距拉开，或调大 PLACE_SETTLE_DRIFT_M")
        return self._get_observations(force_update=True)

    def episode_metadata(self):
        metadata = super().episode_metadata()
        metadata.update(self.place.episode_metadata())
        metadata["phases"] = list(PHASES)
        metadata["container_body_name"] = self.container.root_body
        return metadata


def make_env(gpu=0, place=None, config=None, cameras=True):
    """构造 Place 环境。config 为 None 时用自包含的 B3 参数 + Place 采样区。"""
    place = place or PlaceConfig()
    cfg = config or colorlift_dataclass_config(place)
    return PlaceColorLift(
        config=cfg, place=place, has_renderer=False,
        has_offscreen_renderer=cameras, use_camera_obs=cameras,
        camera_names=list(CAMERAS), camera_heights=cfg.image_size, camera_widths=cfg.image_size,
        render_gpu_device_id=gpu, hard_reset=False, seed=0,
    )

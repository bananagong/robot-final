"""Place 任务的显式参数。所有几何量单位是米，角度单位是弧度。

约定：容器固定在工作台的 +Y 一侧（方案 A），方块采样区被限制在容器
内腔之外的区域，保证初始摆放不会与容器碰撞。
"""
from dataclasses import asdict, dataclass, replace
from pathlib import Path
import json
import math

COLORS = ("red", "yellow", "blue")
PHASES = ("approach", "align", "close", "lift_hold", "place")

# B3 原任务配置的关键取值（用于在没有 experiments/ 目录时也能自包含运行）。
# 数值与仓库 experiments/colorlift_v1/config.json 一致。
BASE_POSITION = dict(
    hz=20, horizon=180, cube_size=0.04, cube_mass=0.064, table_height=0.8,
    xy_limit=0.11, min_center_distance=0.095, yaw_limit=0.20,
    lift_threshold=0.04, hold_seconds=2.0,
    max_linear_speed=0.025, max_angular_speed=0.4, max_hold_drift=0.005,
    contact_grace_steps=2, wrong_grasp_confirm_steps=3,
    collision_force_n=5.0, object_collision_force_n=1.0,
    approach_height=0.945, grasp_height=0.818, lift_height=0.94,
    osc_kp=150.0, osc_damping_ratio=1.0,
    image_size=128, minimum_close_steps=8, empty_grasp_abort_steps=12,
    empty_gripper_gap=0.006,
)

# 容器固定位置：工作台 +Y 侧，**在方块可放区域（±145 mm）之外**。
# 容器外沿半宽 = inner_half + wall = 0.065，所以中心至少要到 0.145 + 0.065 = 0.210；
# 取 0.222 留出 12 mm 间隙，避免方块刚放好就贴着箱壁。
PLACE_POSITION = (0.0, 0.222)


@dataclass
class PlaceConfig:
    """Place 任务的几何、判据和规划参数。

    container_center_xy 是容器内腔中心（水平面）。容器底面正好贴在桌面
    上，所以内腔底面高度等于 table_height。
    """

    # --- 容器几何 -------------------------------------------------------
    container_center_xy: tuple = PLACE_POSITION
    container_inner_half: float = 0.0325      # 内腔半边长（方口 6.5 cm）
    container_wall_thickness: float = 0.010
    container_wall_height: float = 0.040     # 从内腔底面到侧壁上沿（上沿 0.84）
    container_floor_thickness: float = 0.004
    container_rgba: tuple = (0.22, 0.28, 0.36, 1.0)

    # --- 放置运动规划 ---------------------------------------------------
    transport_height: float = 0.935          # 搬运时 EEF 高度（高于侧壁上沿）
    place_clearance: float = 0.030           # 横移时 EEF 至少比上沿高这么多
    place_height: float = 0.866              # 松开时的 EEF 高度
    place_descend_step: float = 0.030        # 第 5 段每步最大下降量
    place_transport_step: float = 0.040      # 第 5 段每步最大横移量
    place_max_steps: int = 90                # 第 5 段预算

    # --- 成功判据 -------------------------------------------------------
    place_tolerance: float = 0.0005           # 方块边缘离侧壁至少留这么多，才算放进去
    place_hold_seconds: float = 1.0          # 落位后需要稳定的时长
    release_gap: float = 0.060               # 夹爪张开超过该值视为"已松开"（闭合夹住约为 0.04）
    settle_linear_speed: float = 0.02
    settle_angular_speed: float = 0.4

    # --- 基座配置 -------------------------------------------------------
    base: dict = None

    def __post_init__(self):
        self.container_center_xy = tuple(float(v) for v in self.container_center_xy)
        self.base = dict(BASE_POSITION) if self.base is None else dict(self.base)
        if len(self.container_center_xy) != 2:
            raise ValueError("container_center_xy must be a 2D point")
        for name in ("container_inner_half", "container_wall_thickness", "container_wall_height",
                     "place_tolerance", "release_gap"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if not 0 < self.place_tolerance <= self.container_inner_half:
            raise ValueError("place_tolerance must be inside the container opening")
        if self.transport_height <= self.rim_height:
            raise ValueError("transport_height must clear the container rim")
        if self.place_height <= self.rim_height:
            raise ValueError("place_height must be above the container rim")

    # --- 派生几何 -------------------------------------------------------
    @property
    def table_height(self):
        return float(self.base["table_height"])

    @property
    def cube_size(self):
        return float(self.base["cube_size"])

    @property
    def hz(self):
        return int(self.base["hz"])

    @property
    def grasp_height(self):
        return float(self.base["grasp_height"])

    @property
    def approach_height(self):
        return float(self.base["approach_height"])

    @property
    def lift_height(self):
        return float(self.base["lift_height"])

    @property
    def rim_height(self):
        """容器侧壁上沿的绝对高度。"""
        return self.table_height + self.container_wall_height

    @property
    def floor_top(self):
        """内腔底面的绝对高度（方块静止时底面贴在这里）。"""
        return self.table_height

    @property
    def place_steps(self):
        return int(math.ceil(self.place_hold_seconds * self.hz))

    @property
    def container_outer_half(self):
        return self.container_inner_half + self.container_wall_thickness

    @property
    def container_center(self):
        x, y = self.container_center_xy
        return (x, y, self.table_height)

    def inside_container(self, xy, tol=None):
        """方块**整体**落入内腔才算：中心到容器中心的最大偏移 =
        内腔半宽 - 方块半宽 - 余量。这样方块不会压到侧壁。"""
        slack = self.place_tolerance if tol is None else tol
        half = self.container_inner_half - self.cube_size / 2.0 - slack
        return (abs(xy[0] - self.container_center_xy[0]) <= half
                and abs(xy[1] - self.container_center_xy[1]) <= half)

    # --- 序列化 ---------------------------------------------------------
    def save(self, path):
        payload = asdict(self)
        payload["container_center_xy"] = list(self.container_center_xy)
        payload["container_rgba"] = list(self.container_rgba)
        Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path=None):
        if not path:
            return cls()
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        payload["container_center_xy"] = tuple(payload["container_center_xy"])
        payload["container_rgba"] = tuple(payload["container_rgba"])
        return cls(**payload)

    def episode_metadata(self):
        """写进每个 episode 结果里的容器契约，前端和报告都靠它复现。"""
        return {
            "task": "ColorLiftPlace",
            "container_center_xy": list(self.container_center_xy),
            "container_center_xyz": list(self.container_center),
            "container_inner_half_m": self.container_inner_half,
            "container_wall_thickness_m": self.container_wall_thickness,
            "container_wall_height_m": self.container_wall_height,
            "container_rim_height_m": self.rim_height,
            "container_floor_top_m": self.floor_top,
            "place_tolerance_m": self.place_tolerance,
            "place_height_m": self.place_height,
            "transport_height_m": self.transport_height,
            "release_gap_m": self.release_gap,
        }


def colorlift_config(place=None, **overrides):
    """构造 B3 基座 ColorLift 配置，并按 place 需要改写少数几何参数。

    原 B3 配置直接把 xy_limit 当作方块采样半径。Place 任务里容器占据了
    +Y 一侧，所以把采样区改成显式的矩形范围，避开容器占地。
    """
    place = place or PlaceConfig()
    base = dict(place.base)
    # 方块中心允许区域：容器占地外、工作台可达范围内。
    reach = place.container_center_xy[1] - place.container_outer_half - 0.018
    base.setdefault("sampling_x_range", (-float(base["xy_limit"]), float(base["xy_limit"])))
    base["sampling_y_range"] = (-float(base["xy_limit"]), min(float(base["xy_limit"]), reach))
    base["horizon"] = int(overrides.pop("horizon", 550))
    base.update(overrides)
    return base


def colorlift_dataclass_config(place=None, **overrides):
    """把 dict 转成 colorlift.Config，供 ColorLift 直接使用。"""
    from colorlift.config import Config
    values = colorlift_config(place, **overrides)
    known = {key: value for key, value in values.items()
             if key in Config.__dataclass_fields__ and key not in ("sampling_x_range", "sampling_y_range")}
    cfg = Config(**known)
    # 采样区不在 Config 里，挂成运行时附加属性，由 PlaceColorLift 读取。
    object.__setattr__(cfg, "sampling_x_range", tuple(values["sampling_x_range"]))
    object.__setattr__(cfg, "sampling_y_range", tuple(values["sampling_y_range"]))
    return replace(cfg)

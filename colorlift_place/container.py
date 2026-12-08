"""容器几何：把 assets/container.xml 实例化成 robosuite 可加载的静态物体。"""
from pathlib import Path
import numpy as np
from robosuite.models.objects import MujocoXMLObject
from robosuite.utils.mjcf_utils import array_to_string

ASSETS = Path(__file__).resolve().parent / "assets"

# XML 里按默认尺寸写死的值（group 0 为碰撞体，group 1 为显示体）。
_DEFAULT_INNER = 0.060
_DEFAULT_WALL = 0.012
_DEFAULT_WALL_HEIGHT = 0.050
_DEFAULT_FLOOR = 0.004


def container_placement(place):
    """返回 (中心坐标, 是否已放置)。容器永远固定在场景里，不做随机采样。"""
    return np.asarray(place.container_center, dtype=float), True


class ContainerObject(MujocoXMLObject):
    """无关节的静态箱体：内腔地面在局部 z=0，侧壁向上。

    它作为普通物体加进 ManipulationTask，因此 robosuite 会负责命名前缀和
    资产合并；但因为它没有任何关节，也不会被随机摆放采样器移动。
    """

    def __init__(self, name="container", *, inner_half=_DEFAULT_INNER,
                 wall_thickness=_DEFAULT_WALL, wall_height=_DEFAULT_WALL_HEIGHT,
                 floor_thickness=_DEFAULT_FLOOR, position=(0.0, 0.0, 0.8),
                 rgba=(0.22, 0.28, 0.36, 1.0)):
        for label, value in (("inner_half", inner_half), ("wall_thickness", wall_thickness),
                             ("wall_height", wall_height), ("floor_thickness", floor_thickness)):
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{label} must be finite and positive")
        self.inner_half = float(inner_half)
        self.wall_thickness = float(wall_thickness)
        self.wall_height = float(wall_height)
        self.floor_thickness = float(floor_thickness)
        super().__init__(str(ASSETS / "container.xml"), name=name, joints=None,
                         obj_type="all", duplicate_collision_geoms=False)
        self._apply_geometry()
        self.set_pos(position)
        self._apply_color(rgba)

    # ------------------------------------------------------------------
    def _apply_geometry(self):
        """把 XML 里的默认立方体缩放到配置尺寸。

        坐标约定（局部 z，原点在内腔底面）：
          * 侧壁从 z=0 向上到 z=wall_height
          * 底面顶面压到桌面以下 1mm，避免与桌面共面抖动
        """
        inner, wall, height, floor = (self.inner_half, self.wall_thickness,
                                      self.wall_height, self.floor_thickness)
        outer = inner + wall
        cx = inner + wall / 2.0            # 侧壁中心相对原点的水平偏移
        wall_half_len = inner              # 侧壁沿长度方向的半长
        for geom in self.get_obj().iter("geom"):
            name = geom.get("name").removeprefix(self.naming_prefix)
            if name.startswith("floor"):
                geom.set("size", array_to_string([outer, outer, floor / 2.0]))
                geom.set("pos", array_to_string([0, 0, -(floor / 2.0 + 0.001)]))
            elif name.startswith(("wall_y_plus", "wall_y_minus")):
                sign = 1.0 if name.startswith("wall_y_plus") else -1.0
                geom.set("size", array_to_string([wall_half_len + wall, wall / 2.0, height / 2.0]))
                geom.set("pos", array_to_string([0, sign * cx, height / 2.0]))
            elif name.startswith(("wall_x_plus", "wall_x_minus")):
                sign = 1.0 if name.startswith("wall_x_plus") else -1.0
                geom.set("size", array_to_string([wall / 2.0, wall_half_len, height / 2.0]))
                geom.set("pos", array_to_string([sign * cx, 0, height / 2.0]))

    def _apply_color(self, rgba):
        rgba = np.asarray(rgba, dtype=float)
        if rgba.shape != (4,) or np.any(rgba < 0) or np.any(rgba > 1):
            raise ValueError("rgba must contain four values in [0, 1]")
        for geom in self.get_obj().iter("geom"):
            if geom.get("group") == "1":
                geom.set("rgba", array_to_string(rgba))

    # ------------------------------------------------------------------
    @property
    def bottom_offset(self):
        return np.array([0.0, 0.0, -self.floor_thickness])

    @property
    def top_offset(self):
        return np.array([0.0, 0.0, self.wall_height])

    @property
    def horizontal_radius(self):
        return float(np.sqrt(2.0) * (self.inner_half + self.wall_thickness))

    def get_bounding_box_half_size(self):
        outer = self.inner_half + self.wall_thickness
        return np.array([outer, outer, (self.wall_height + self.floor_thickness) / 2.0])

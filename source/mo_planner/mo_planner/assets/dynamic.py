# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""全局动态障碍物资产：生成、运动模型和运行时状态。

Isaac Lab 3.0 + Newton 后端不支持把刚体放在全局世界（world -1），因此动态障碍物
不再作为物理刚体创建，而是作为全局可见网格（``/World/Dynamic/Obstacle_xxx``）。
障碍物位姿完全由 :class:`GlobalObstacleManager` 维护，深度相机通过
:class:`mo_planner.sensors.MoRayCasterCamera` 从管理器读取变换，
碰撞检测与奖励直接读取管理器状态。无人机本身关闭了碰撞，不依赖物理引擎接触。
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.envs import ManagerBasedEnv
from isaaclab.utils import configclass

__all__ = [
    "GlobalObstacleManager",
    "GlobalObstacleMotionCfg",
    "GlobalObstacleSpawnerCfg",
    "get_global_obstacle_manager",
    "global_obstacle_prim_paths",
    "has_scene_entity",
    "make_global_obstacle_collection_cfg",
    "spawn_global_obstacles",
    "step_global_obstacles",
]


##
# 运动参数
##


@configclass
class GlobalObstacleMotionCfg:
    """有界随机航点运动配置。"""

    asset_name: str = "dynamic_obstacles"
    """全局障碍物场景实体的注册名称。"""

    motion_half_extent: tuple[float, float, float] = (1.0, 1.0, 0.4)
    """每个障碍物相对初始运动原点允许的 XYZ 最大偏移。"""

    speed_range: tuple[float, float] = (0.25, 0.75)
    """追踪随机航点的最小和最大速度，单位为 m/s。"""

    arrival_threshold: float = 0.05
    """判定到达航点并重新采样的距离阈值，单位为 m。"""


##
# 运动引擎
##


class GlobalObstacleManager:
    """使用有界随机航点驱动一套全局障碍物。

    障碍物状态形状为 ``[1, num_objects, ...]``。该管理器将运动状态保存在
    环境设备上，并独立于单个回合，在每个物理步中只调用一次。
    """

    def __init__(self, env: ManagerBasedEnv, cfg: GlobalObstacleMotionCfg | None = None):
        self._physics_dt = env.physics_dt
        self.cfg = (cfg or GlobalObstacleMotionCfg()).copy()
        scene_asset = env.scene[self.cfg.asset_name]
        self.asset = scene_asset
        self._device = env.device

        self._validate_cfg()
        spawn_cfg = scene_asset.cfg.spawn
        positions = getattr(spawn_cfg, "positions", None)
        if not positions:
            raise RuntimeError(
                f"Scene entity '{self.cfg.asset_name}' has no obstacle positions. "
                "Create it with make_global_obstacle_collection_cfg()."
            )
        self._initial_positions = torch.tensor(positions, dtype=torch.float32, device=self._device).view(1, -1, 3)

        self._motion_half_extent = torch.tensor(
            self.cfg.motion_half_extent,
            dtype=torch.float32,
            device=self._device,
        ).view(1, 1, 3)

        self._initialized = False
        self._anchor_pos_w: torch.Tensor
        self._position_w: torch.Tensor
        self._target_pos_w: torch.Tensor
        self._linear_velocity_w: torch.Tensor
        self._velocity_w: torch.Tensor
        self._speed: torch.Tensor
        self._pose_w: torch.Tensor

    @property
    def physics_dt(self) -> float:
        """运动更新使用的物理时间步。"""
        return self._physics_dt

    @property
    def num_objects(self) -> int:
        """障碍物数量。"""
        return int(self._initial_positions.shape[1])

    def initialize(self) -> None:
        """初始化运动原点，并为所有障碍物采样第一个航点。"""
        self._anchor_pos_w = self._initial_positions.clone()
        num_objects = self._anchor_pos_w.shape[1]
        self._pose_w = torch.zeros((1, num_objects, 7), dtype=torch.float32, device=self._device)
        self._pose_w[..., 3:] = torch.tensor((0.0, 0.0, 0.0, 1.0), device=self._device)
        self._position_w = self._anchor_pos_w.clone()
        self._target_pos_w = self._anchor_pos_w.clone()
        self._linear_velocity_w = torch.zeros_like(self._position_w)
        self._velocity_w = torch.zeros(
            (*self._position_w.shape[:-1], 6),
            dtype=self._position_w.dtype,
            device=self._position_w.device,
        )
        self._speed = torch.empty(
            (*self._position_w.shape[:-1], 1),
            dtype=self._position_w.dtype,
            device=self._position_w.device,
        )

        all_objects = torch.ones(
            self._position_w.shape[:-1],
            dtype=torch.bool,
            device=self._position_w.device,
        )
        self._sample_waypoints(all_objects)
        self._initialized = True

    def step(self, dt: float) -> None:
        """推进一个物理步。"""
        if dt <= 0.0:
            raise ValueError(f"Obstacle motion time-step must be positive, received: {dt}.")
        if not self._initialized:
            self.initialize()

        # 为物理步开始时已经到达目标的障碍物重新采样航点。
        delta = self._target_pos_w - self._position_w
        distance = torch.linalg.vector_norm(delta, dim=-1, keepdim=True)
        arrived = distance[..., 0] <= self.cfg.arrival_threshold
        self._sample_waypoints(arrived)

        # 重新计算目标方向，并执行一次不会越过航点的直线积分。
        delta = self._target_pos_w - self._position_w
        distance = torch.linalg.vector_norm(delta, dim=-1, keepdim=True)
        direction = delta / distance.clamp_min(1.0e-6)
        travel = torch.minimum(self._speed * dt, distance)
        displacement = direction * travel

        self._position_w.add_(displacement)
        self._linear_velocity_w.copy_(displacement / dt)
        self._velocity_w[..., :3] = self._linear_velocity_w
        self._pose_w[..., :3].copy_(self._position_w)

    @property
    def anchor_pos_w(self) -> torch.Tensor:
        """障碍物运动原点，形状为 ``[1, num_objects, 3]``。"""
        self._ensure_initialized()
        return self._anchor_pos_w

    @property
    def position_w(self) -> torch.Tensor:
        """脚本控制的障碍物位置，形状为 ``[1, num_objects, 3]``。"""
        self._ensure_initialized()
        return self._position_w

    @property
    def target_pos_w(self) -> torch.Tensor:
        """当前局部航点，形状为 ``[1, num_objects, 3]``。"""
        self._ensure_initialized()
        return self._target_pos_w

    @property
    def linear_velocity_w(self) -> torch.Tensor:
        """实际脚本线速度，形状为 ``[1, num_objects, 3]``。"""
        self._ensure_initialized()
        return self._linear_velocity_w

    def _sample_waypoints(self, object_mask: torch.Tensor) -> None:
        """为 ``object_mask`` 选中的障碍物采样新目标和速度。"""
        random_offset = (2.0 * torch.rand_like(self._target_pos_w) - 1.0) * self._motion_half_extent
        candidate_targets = self._anchor_pos_w + random_offset

        min_speed, max_speed = self.cfg.speed_range
        candidate_speeds = torch.empty_like(self._speed).uniform_(min_speed, max_speed)

        selection = object_mask.unsqueeze(-1)
        self._target_pos_w.copy_(torch.where(selection, candidate_targets, self._target_pos_w))
        self._speed.copy_(torch.where(selection, candidate_speeds, self._speed))

    def _ensure_initialized(self) -> None:
        if not self._initialized:
            self.initialize()

    def _validate_cfg(self) -> None:
        if len(self.cfg.motion_half_extent) != 3:
            raise ValueError("motion_half_extent must contain exactly three values.")
        if any(value < 0.0 for value in self.cfg.motion_half_extent):
            raise ValueError("motion_half_extent values must be non-negative.")
        if not any(value > 0.0 for value in self.cfg.motion_half_extent):
            raise ValueError("At least one motion_half_extent value must be positive.")

        min_speed, max_speed = self.cfg.speed_range
        if min_speed <= 0.0 or max_speed < min_speed:
            raise ValueError("speed_range must satisfy 0 < min_speed <= max_speed.")
        if self.cfg.arrival_threshold < 0.0:
            raise ValueError("arrival_threshold must be non-negative.")


##
# 外部接口
##


def get_global_obstacle_manager(
    env: ManagerBasedEnv,
    cfg: GlobalObstacleMotionCfg | None = None,
) -> GlobalObstacleManager:
    """返回动态障碍物资产所拥有的运动管理器。"""
    scene_asset = env.scene[cfg.asset_name if cfg is not None else "dynamic_obstacles"]
    manager = getattr(scene_asset, "motion_manager", None)
    if manager is None:
        manager = GlobalObstacleManager(env, cfg)
        setattr(scene_asset, "motion_manager", manager)
    return manager


def has_scene_entity(env: ManagerBasedEnv, asset_name: str) -> bool:
    """检查场景中是否注册了指定实体。"""
    try:
        env.scene[asset_name]
        return True
    except KeyError:
        return False


def step_global_obstacles(
    env: ManagerBasedEnv,
    dt: float | None = None,
    cfg: GlobalObstacleMotionCfg | None = None,
) -> None:
    """推进全局障碍物一次，应在物理仿真前调用。"""
    physics_dt = env.physics_dt if dt is None else dt
    get_global_obstacle_manager(env, cfg).step(physics_dt)


##
# 场景配置生成与生成器
##


def global_obstacle_prim_paths(root_prim_path: str, count: int) -> list[str]:
    """返回全局障碍物网格的 prim 路径列表。"""
    return [f"{root_prim_path}/Obstacle_{index:03d}" for index in range(count)]


def spawn_global_obstacles(
    prim_path: str,
    cfg: GlobalObstacleSpawnerCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
) -> object:
    """生成父 Xform 以及每个障碍物的可见立方体网格。"""
    stage = sim_utils.get_current_stage()
    sim_utils.create_prim(prim_path, prim_type="Xform", translation=translation, orientation=orientation, stage=stage)

    visual_material = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.85, 0.2, 0.15))
    for index, position in enumerate(cfg.positions):
        obstacle_cfg = sim_utils.CuboidCfg(
            size=cfg.obstacle_size,
            visual_material=visual_material,
        )
        obstacle_cfg.func(
            f"{prim_path}/Obstacle_{index:03d}",
            obstacle_cfg,
            translation=position,
            orientation=(0.0, 0.0, 0.0, 1.0),
        )
    return stage.GetPrimAtPath(prim_path)


@configclass
class GlobalObstacleSpawnerCfg(sim_utils.SpawnerCfg):
    """在全局路径下生成一组静态可见障碍物网格（无物理刚体）。"""

    func: Callable = spawn_global_obstacles
    obstacle_size: tuple[float, float, float] = (0.5, 0.5, 1.0)
    positions: list[tuple[float, float, float]] = []


def make_global_obstacle_collection_cfg(
    count: int = 100,
    terrain_size: tuple[float, float] = (40.0, 40.0),
    margin: float = 2.0,
    obstacle_size: tuple[float, float, float] = (0.5, 0.5, 1.0),
    obstacle_height: float = 1.5,
    obstacle_height_range: tuple[float, float] | None = None,
) -> AssetBaseCfg | None:
    """按照近似正方形网格创建一套全局障碍物场景实体。

    初始位置同时作为运动原点。``count <= 0`` 时返回 ``None``，表示禁用动态障碍物。
    传入 ``obstacle_height_range`` 时，每个障碍物的中心高度在范围内独立随机采样。
    """
    if count < 0:
        raise ValueError(f"Obstacle count must be non-negative, received: {count}.")
    if count == 0:
        return None
    if margin < 0.0:
        raise ValueError(f"Obstacle margin must be non-negative, received: {margin}.")
    if obstacle_height_range is not None:
        if obstacle_height_range[0] < 0.0 or obstacle_height_range[1] < obstacle_height_range[0]:
            raise ValueError(
                f"obstacle_height_range must satisfy 0 <= min <= max, received: {obstacle_height_range}."
            )

    terrain_width, terrain_length = terrain_size
    usable_width = terrain_width - 2.0 * margin
    usable_length = terrain_length - 2.0 * margin
    if usable_width <= 0.0 or usable_length <= 0.0:
        raise ValueError("Obstacle margin leaves no usable terrain area.")

    num_cols = math.ceil(math.sqrt(count))
    num_rows = math.ceil(count / num_cols)
    cell_width = usable_width / num_cols
    cell_length = usable_length / num_rows

    positions: list[tuple[float, float, float]] = []
    for obstacle_index in range(count):
        row, col = divmod(obstacle_index, num_cols)
        x = -0.5 * terrain_width + margin + (col + 0.5) * cell_width
        y = -0.5 * terrain_length + margin + (row + 0.5) * cell_length

        if obstacle_height_range is not None:
            height = random.uniform(*obstacle_height_range)
        else:
            height = obstacle_height
        positions.append((x, y, height))

    return AssetBaseCfg(
        prim_path="/World/Dynamic",
        spawn=GlobalObstacleSpawnerCfg(positions=positions, obstacle_size=obstacle_size),
    )

# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""导航任务环境：在 Isaac Lab 3.0 中挂接全局动态障碍物的推进与重置逻辑。"""

from __future__ import annotations

from isaaclab.envs import ManagerBasedRLEnv

from mo_planner.assets.dynamic import get_global_obstacle_manager, has_scene_entity

__all__ = ["MoPlannerEnv"]


class MoPlannerEnv(ManagerBasedRLEnv):
    """管理式导航环境。

    Isaac Lab 3.0 的资产类由物理后端工厂创建，无法再通过继承 ``RigidObjectCollection``
    来定制行为。这里改为在环境实例上安装两个轻量钩子：

    * 场景写入仿真前推进一次全局动态障碍物（每个物理步一次）；
    * 忽略场景对全局障碍物集合的 reset（该集合只有 1 个实例，跨环境共享）。
    """

    def __init__(self, cfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        self._install_global_obstacle_hooks()

    def _install_global_obstacle_hooks(self) -> None:
        if not has_scene_entity(self, "dynamic_obstacles"):
            return

        manager = get_global_obstacle_manager(self)
        if has_scene_entity(self, "depth_camera"):
            # 深度相机每帧从管理器读取障碍物位姿。
            self.scene["depth_camera"].motion_manager = manager

        original_write_data_to_sim = self.scene.write_data_to_sim

        def write_data_to_sim() -> None:
            manager.step(manager.physics_dt)
            original_write_data_to_sim()

        self.scene.write_data_to_sim = write_data_to_sim

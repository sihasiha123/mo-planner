# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""导航任务使用的深度相机：在 Newton 后端上跟踪脚本驱动的全局障碍物。"""

from __future__ import annotations

import warp as wp
from isaaclab_newton.sensors import LegacyMultiMeshRayCasterCamera

__all__ = ["MoRayCasterCamera"]


class MoRayCasterCamera(LegacyMultiMeshRayCasterCamera):
    """把全局动态障碍物的脚本位姿写入光线投射网格变换表。

    Newton 后端不允许全局世界（world -1）中存在刚体，因此动态障碍物以静态网格创建，
    其运动由 :class:`mo_planner.assets.dynamic.GlobalObstacleManager` 维护。这里在每个传感器更新时，
    把管理器中的障碍物位置写回光线投射器最后 ``num_obstacles`` 个网格槽位
    （与场景配置中 ``mesh_prim_paths`` 的顺序一致：地面在前，障碍物在后）。
    """

    motion_manager = None

    def _update_mesh_transforms(self) -> None:
        super()._update_mesh_transforms()
        manager = getattr(self, "motion_manager", None)
        if manager is None:
            return
        positions = manager.position_w[0]  # (num_obstacles, 3)
        num_obstacles = positions.shape[0]
        mesh_positions = wp.to_torch(self._mesh_positions_w)  # (num_envs, num_meshes, 3)
        total_meshes = mesh_positions.shape[1]
        if num_obstacles == 0 or total_meshes < num_obstacles:
            return
        mesh_positions[:, total_meshes - num_obstacles :, :] = positions.unsqueeze(0)

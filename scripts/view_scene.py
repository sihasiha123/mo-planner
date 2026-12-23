# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""仅查看导航场景效果（不训练）。

使用 kitless 的 Newton OpenGL 视口（``--viz newton_gl``），不启动 Kit GUI，
避免 Isaac Sim 视口在本机卡死。无人机保持零速度悬停，动态障碍物按随机航点运动。

用法::

    isaaclab -p scripts/view_scene.py --num_envs 1 --viz newton_gl
"""

from __future__ import annotations

import argparse
import time

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="View the navigation scene without training.")
parser.add_argument("--task", type=str, default="Mo-Planner-v0")
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--steps", type=int, default=0, help="0 表示一直运行，直到手动关闭窗口。")
add_launcher_args(parser)
args_cli = parser.parse_args()
if not args_cli.visualizer:
    args_cli.visualizer = ["newton_gl"]

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

from isaaclab.visualizers import VisualizerCfg  # noqa: E402
from isaaclab_visualizers.newton import NewtonGLBackendCfg  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

import mo_planner.tasks  # noqa: F401, E402


def main() -> None:
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    # 俯视全场：相机在 -Y 侧上方看向地图中心。
    env_cfg.sim.visualizer_cfgs = [
        VisualizerCfg(
            backend=NewtonGLBackendCfg(),
            eye=(0.0, -45.0, 35.0),
            lookat=(0.0, 0.0, 1.0),
        )
    ]

    with launch_simulation(env_cfg, args_cli):
        env = gym.make(args_cli.task, cfg=env_cfg)
        env.reset()
        device = env.unwrapped.device
        actions = torch.zeros(env.action_space.shape, device=device)
        step = 0
        try:
            while args_cli.steps <= 0 or step < args_cli.steps:
                with torch.inference_mode():
                    env.step(actions)
                step += 1
                time.sleep(1.0 / 60.0)
        except KeyboardInterrupt:
            pass
        env.close()


if __name__ == "__main__":
    main()

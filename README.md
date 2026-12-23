# mo-planner

基于 **Isaac Lab 3.0.0 / Isaac Sim 6.2 / Newton** 的无人机导航 PPO 深度相机训练 baseline。

## 特点

- 单帧前视深度相机（96×54，最大 4m，`distance_to_image_plane`）
- 深度图 CNN 感知 + 自身状态/目标特征融合
- 标准 PPO（GAE、clip、value clipping、entropy、ValueNorm），Beta 速度动作分布
- 无 Transformer、无多帧历史堆叠等时序模块
- Newton（MuJoCo Warp）物理后端；全局动态障碍物由管理器驱动并同步给深度相机
- 任务 ID：`Mo-Planner-v0`

## 目录

```text
scripts/                    训练、评估、环境检查、动力学测试、场景查看脚本
source/mo_planner/          Python 包 mo_planner
  mo_planner/assets/        无人机、动态障碍物、地形资产
  mo_planner/controllers/   速度控制器
  mo_planner/sensors.py     Newton 下的深度相机（同步动态障碍物）
  mo_planner/tasks/manager_based/nav/
                            MoPlannerEnv / MoPlannerEnvCfg / MDP 配置
    agents/                 PPO 网络、配置（ppo.yaml）
```

## 环境

使用已安装 Isaac Lab 3.0.0 的容器 `isaaclab`（虚拟环境 `/opt/isaaclab-venv`）。

以可编辑模式安装本包：

```bash
docker exec isaaclab /opt/isaaclab-venv/bin/python -m pip install --no-build-isolation --no-deps -e /home/lab/lwaszh/mo-planner/source/mo_planner
```

> 无人机 USD 资产 `source/mo_planner/mo_planner/assets/usd/drone_175_v8.usd` 为真实模型，
> 关节方向已按 Newton 要求修正（父关节在前、子关节在后）。

## 验证

```bash
# 列出任务
docker exec isaaclab bash -lc 'cd /home/lab/lwaszh/mo-planner && /opt/isaaclab-venv/bin/isaaclab -p scripts/list_envs.py'

# 零动作运行环境
docker exec isaaclab bash -lc 'cd /home/lab/lwaszh/mo-planner && /opt/isaaclab-venv/bin/isaaclab -p scripts/zero_agent.py --task Mo-Planner-v0 --num_envs 4'

# 随机动作
docker exec isaaclab bash -lc 'cd /home/lab/lwaszh/mo-planner && /opt/isaaclab-venv/bin/isaaclab -p scripts/random_agent.py --task Mo-Planner-v0 --num_envs 4'

# 无人机动力学/控制器测试
docker exec isaaclab bash -lc 'cd /home/lab/lwaszh/mo-planner && /opt/isaaclab-venv/bin/isaaclab -p scripts/test_drone_dynamics.py'

# 查看场景（kitless Newton GL 视口）
docker exec isaaclab bash -lc 'cd /home/lab/lwaszh/mo-planner && /opt/isaaclab-venv/bin/isaaclab -p scripts/view_scene.py --task Mo-Planner-v0 --num_envs 1 --viz newton_gl'
```

## 训练

```bash
docker exec isaaclab bash -lc 'cd /home/lab/lwaszh/mo-planner && /opt/isaaclab-venv/bin/isaaclab -p scripts/train.py \
    --task Mo-Planner-v0 --algo ppo --num_envs 1024 --max_iterations 1000 --save_interval 100'
```

常用参数：

```text
--num_envs        并行环境数量（默认 1024）
--seed            随机种子
--max_iterations  最大训练迭代次数（默认 1000）
--save_interval   模型保存间隔（默认 100）
--log_dir         训练日志目录（默认 runs）
--headless        兼容旧命令的空操作（Isaac Lab 3.0 默认无界面）
```

训练结果保存在项目根目录 `runs/ppo_<时间>/`，包含 checkpoint 和 wandb 离线日志。

## 评估

```bash
docker exec isaaclab bash -lc 'cd /home/lab/lwaszh/mo-planner && /opt/isaaclab-venv/bin/isaaclab -p scripts/eval.py \
    --task Mo-Planner-v0 --checkpoint <模型路径> --num_envs 16 --episodes_per_env 1'
```

## 观测与动作

- 观测（policy 组，三个独立张量）：
  - `state (N, 9)`：机体系线速度(3)、重力单位方向(3)、机体系角速度(3)
  - `goal (N, 4)`：机体系目标单位方向(3)、目标距离(1)
  - `depth (N, 1, 54, 96)`：深度 / 4m，范围 [0, 1]
- 动作：机体系速度 `[vx, vy, vz]`（m/s），Beta 分布均值/采样映射到 ±2 m/s，经 `VelocityController` 转为推力/力矩

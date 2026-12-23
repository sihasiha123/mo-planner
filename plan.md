# mo-planner 全新 baseline 方案（Isaac Lab 3.0.0 + 深度相机 + PPO）

> 本文档仅为方案，确认后再执行。
> 目标：**不动现有 `/home/lab/lwaszh/nav` 项目**，在 `/home/lab/lwaszh/mo-planner`
> 新建一个干净的 PPO 深度相机导航训练 baseline。新项目基于 **Isaac Lab 3.0.0 / Isaac Sim 6.2 / Newton**，
> 只使用**单帧深度相机 + CNN 感知 + 标准 PPO**，不包含任何 Transformer / 多帧时序预测模块。

---

## 1. 目标与边界

### 1.1 要做的事
1. 新建目录 `/home/lab/lwaszh/mo-planner`（当前 `nav` 文件夹保持原样，仅新增本 `plan.md`）
2. 新建独立 Python 包 `mo_planner` 和独立任务 `Mo-Planner-v0`
3. 重新编写一套**简洁、可读、从零组织**的 PPO 深度相机训练 baseline：
   - 传感器：前视深度相机（96×54，最大 4m，`distance_to_image_plane`）
   - 感知：单帧深度图 CNN 编码
   - 算法：标准 PPO（on-policy，GAE，clip，value clipping，entropy bonus，ValueNorm）
   - 动作：三维机体系速度指令 `[vx, vy, vz]`（m/s），沿用速度控制器
4. 保留 `nav` 项目验证过的任务环境和 Isaac Lab 3.0 / Newton 适配经验，但代码在新项目中重新整理，不直接复制时序模块
5. 在容器 `isaaclab` 中以 editable 模式安装 `mo_planner`，跑通 list_envs / zero_agent / 动力学测试 / 1 轮训练 / 评估

### 1.2 明确不做的事
- 不修改 `/home/lab/lwaszh/nav` 下的源码、配置、脚本（只多一个 `plan.md`）
- 不包含 `HistoryBuffer`、`TemporalFeatureExtractor`、Transformer、多帧窗口、`age_seconds`、`valid_mask` 等时序内容
- 不兼容旧 checkpoint（网络结构完全不同）
- 默认不保留旧的 `Template-Nav-v0` 任务名（新任务名 `Mo-Planner-v0`）

---

## 2. 新项目目录结构

```text
/home/lab/lwaszh/mo-planner/
├── README.md
├── pyproject.toml
├── plan.md                              # 本方案
├── scripts/
│   ├── train.py                         # 新写的单帧 PPO 训练脚本
│   ├── eval.py                          # 评估脚本
│   ├── zero_agent.py
│   ├── random_agent.py
│   ├── list_envs.py
│   ├── test_drone_dynamics.py           # 无人机动力学/控制器冒烟测试
│   └── view_scene.py                    # kitless Newton GL 场景查看
└── source/
    └── mo_planner/
        ├── setup.py                     # name = "mo_planner"
        ├── pyproject.toml
        ├── config/extension.toml
        └── mo_planner/
            ├── __init__.py
            ├── sensors.py               # 深度相机（Newton 下同步全局障碍物位姿）
            ├── assets/
            │   ├── __init__.py
            │   ├── quadcopter.py        # 无人机配置（DRONE_CFG / DRONE_NO_COLLIDER_CFG）
            │   ├── dynamic.py           # 全局动态障碍物 + 运动管理器
            │   ├── terrain.py           # 静态地形碰撞网格保留
            │   └── usd/drone_175_v8.usd # 复制真实无人机 USD（含已修正的关节方向）
            ├── controllers/
            │   ├── __init__.py
            │   ├── controller.py        # LVController
            │   ├── controller_cfg.py
            │   ├── velocity_controller.py
            │   └── velocity_controller_cfg.py
            ├── tasks/
            │   ├── __init__.py
            │   └── manager_based/
            │       ├── __init__.py
            │       └── nav/
            │           ├── __init__.py       # 注册 Mo-Planner-v0
            │           ├── nav_env.py        # MoPlannerEnv（场景钩子）
            │           ├── nav_env_cfg.py    # MoPlannerEnvCfg（Newton 配置）
            │           └── mdp/
            │               ├── __init__.py
            │               ├── actions.py        # 机体系速度动作
            │               ├── commands.py       # 导航目标命令
            │               ├── events.py         # reset 无人机 / 初始化障碍物
            │               ├── observations.py   # state(9), goal(4), depth(1,54,96)
            │               ├── rewards.py        # 导航奖励
            │               ├── terminations.py   # 静态/动态碰撞、越界、成功、超时
            │               ├── geometry.py       # 球-盒/高度场碰撞检测
            │               └── recorders.py      # 可选奖励分项记录
            └── agents/
                ├── __init__.py
                ├── common.py            # ValueNorm / obs 转换 / MLP 工具
                ├── ppo.py               # 单帧 CNN + PPO
                └── ppo.yaml             # PPO 超参
```

> 说明：环境侧（资产、控制器、MDP、动态障碍物）可以复用 `nav` 中已验证的逻辑，
> 但在 `mo-planner` 中作为全新包重新组织、重命名、清理注释与无用代码；
> `agents/` 与训练/评估脚本按单帧 baseline 重新实现。

---

## 3. 任务环境定义（baseline 与原 nav 保持一致）

为了让新 baseline 与旧项目在相同任务上可对比，环境语义默认保持不变：

- **场景**：40×40 地形（高度场障碍物），100 个全局动态障碍物（随机航点运动），无人机在 `+Y` 边出生，飞往 `-Y` 边目标
- **无人机**：`drone_175_v8.usd`，使用 `DRONE_CFG`（Newton 根据碰撞体计算惯量，关闭碰撞会导致控制器发散）
- **物理后端**：Newton（`NewtonCfg` + `MJWarpSolverCfg`，`solver="newton"`, `integrator="implicitfast"`），`dt=1/60`, `decimation=1`
- **动作**：`UavVelocityAction`，输入机体系速度 `[vx, vy, vz]`，动作范围 ±2 m/s，内部转到世界系并交给 `VelocityController`
- **观测**（每项单独张量，不拼接）：
  - `state`: `(N, 9)` 机体系线速度(3) + 重力单位方向(3) + 机体系角速度(3)
  - `goal`: `(N, 4)` 目标方向单位向量(3) + 距离(1)
  - `depth`: `(N, 1, 54, 96)` 单帧深度 / 4m，范围 [0, 1]
- **奖励/终止**：沿用原导航奖励（进展、速度、静态/动态避障、高度、平滑、时间、到达、碰撞、越界）与终止项（静态碰撞、动态碰撞、越界、成功、超时）
- **Isaac Lab 3.0 适配**：四元数 `(x,y,z,w)`、`ProxyArray.torch`、`write_*_to_sim_index`、`GRAVITY_VEC_W` 归一化、Newton 全局障碍物以可见网格 + 管理器驱动、深度相机同步障碍物位姿

---

## 4. Baseline 算法设计（核心）

### 4.1 观测与网络结构（单帧，无时序）

```text
depth (N, 1, 54, 96)
   │
   ├─ Conv2d(1→16, k=3, s=2, p=1) → GroupNorm(8) → ELU      # 54×96 → 27×48
   ├─ Conv2d(16→32, k=3, s=2, p=1) → GroupNorm(8) → ELU     # 27×48 → 14×24
   ├─ Conv2d(32→64, k=3, s=2, p=1) → GroupNorm(8) → ELU     # 14×24 → 7×12
   ├─ AdaptiveAvgPool2d((2, 3)) → flatten → 6×64 = 384
   └─ Linear(384, 256) → ELU                                  # 视觉特征 256

state (N, 9) → Linear(9, 64) → ELU
goal  (N, 4) → Linear(4, 64) → ELU

concat([visual(256), state_feat(64), goal_feat(64)]) = 384
   └─ MLP: Linear(384, 256) → ELU → Linear(256, 256) → LayerNorm(256)
          │
          ├─ Actor:  Linear(256, 3) → Softplus → alpha/beta（Beta 分布，3 维独立）
          └─ Critic: Linear(256, 1) → 状态价值
```

- 单帧输入，无历史缓存、无滑动窗口、无 attention/transformer
- 动作分布默认沿用原项目的 **Beta 分布**（动作归一化到 [0,1]，映射到 `[-action_limit, +action_limit]`）
- 可选替代：Gaussian + tanh（待确认，见第 8 节）

### 4.2 PPO 训练流程（标准 on-policy）

Rollout（每个环境连续 `training_frame_num=32` 步）：
```text
obs_td = env.reset()
for t in range(T):
    action, log_prob, value = agent.act(obs_td)
    next_obs, reward, terminated, truncated, info = env.step(action)
    next_value = agent.value(next_obs)          # no_grad，单帧前向
    store: obs(state/goal/depth), action_norm, log_prob, value,
           reward, done, next_value
    obs_td = next_obs
```
更新：
```text
GAE: delta = r + gamma * next_value * (1-done) - value
     adv = delta + gamma * lambda * (1-done) * adv
return = adv + value
adv = (adv - mean) / (std + 1e-6)
ValueNorm.update(return); return = ValueNorm.normalize(return)

for epoch in range(training_epoch_num):
    shuffle transitions → minibatches(num_minibatches)
    new_log_prob, entropy, new_value = agent.evaluate(obs_batch, action_norm_batch)
    ratio = exp(new_log_prob - old_log_prob)
    actor_loss = -min(ratio*adv, clip(ratio, 1±clip_ratio)*adv).mean()
    critic_loss = max(smooth_l1(new_value, return),
                      smooth_l1(clip(new_value, old_value±clip_ratio), return)).mean()
    loss = actor_loss + value_loss_coef * critic_loss - entropy_coef * entropy.mean()
    clip_grad_norm + Adam step
```

- 无 HistoryBuffer、无序列前缀、无 `_make_temporal_observation`
- 保存/加载：`feature_extractor`、`actor`、`critic`、`value_norm` 四个 state_dict

### 4.3 `agents/ppo.yaml` 默认超参

```yaml
algo:
  feature_extractor:
    learning_rate: 0.0005
    visual_dim: 256
    state_dim: 64
    goal_dim: 64
    hidden_dim: 256
  actor:
    learning_rate: 0.0005
    clip_ratio: 0.1
    action_limit: 2.0        # m/s
  critic:
    learning_rate: 0.0005
    clip_ratio: 0.1
    value_loss_coefficient: 1.0
  entropy_loss_coefficient: 0.001
  gamma: 0.99
  gae_lambda: 0.95
  max_grad_norm: 5.0
  training_frame_num: 32
  training_epoch_num: 4
  num_minibatches: 32
```

---

## 5. 脚本设计

- `scripts/train.py`：新写的训练入口
  - 默认 `--task Mo-Planner-v0 --algo ppo --num_envs 1024 --max_iterations 1000 --save_interval 100 --log_dir runs`
  - 支持 `--seed`、`--headless`（兼容旧命令，3.0 默认无头）、`--disable_fabric`
  - 输出终端指标 + wandb 离线日志（可选，默认开启离线）
  - checkpoint 保存到 `runs/ppo_<时间>/checkpoint_*.pt`
- `scripts/eval.py`：加载 checkpoint，支持确定性 Beta 均值/随机采样，统计成功率、碰撞率、越界、超时、平均回报
- `scripts/zero_agent.py` / `random_agent.py` / `list_envs.py`：与 3.0 适配版本一致，任务名改为 `Mo-Planner-v0`
- `scripts/test_drone_dynamics.py`：沿用已验证的 Newton + InteractiveScene 动力学测试
- `scripts/view_scene.py`：kitless Newton GL 场景查看（`--viz newton_gl`）

---

## 6. Isaac Lab 3.0.0 / Newton 适配要点（新项目直接内置）

1. 四元数顺序统一为 `(x, y, z, w)`
2. 资产/传感器数据通过 `ProxyArray.torch` 读取
3. 写入使用 `write_root_pose_to_sim_index`、`write_joint_position_to_sim_index`、`write_body_link_pose_to_sim_index` 等
4. `sim.physics = NewtonCfg(solver_cfg=MJWarpSolverCfg(...))`，`enable_external_forces_every_iteration` 不设置
5. 全局动态障碍物以可见网格创建（Newton 不支持 world -1 刚体），由 `GlobalObstacleManager` 驱动
6. 深度相机自定义子类（继承 `isaaclab_newton.sensors.LegacyMultiMeshRayCasterCamera`），每帧把障碍物位姿写入光线投射网格表
7. `MoPlannerEnv` 在 `scene.write_data_to_sim` 前推进障碍物，并把管理器挂到相机
8. 无人机使用 `DRONE_CFG`（Newton 由碰撞体计算惯量；关闭碰撞会导致姿态控制器发散）
9. 真实 `drone_175_v8.usd` 的关节 `body0/body1` 已修正为父在前、子在后（Newton 要求）
10. 脚本使用 `isaaclab -p <script>` 运行；`--headless` 作为兼容空参数保留

---

## 7. 实施步骤（确认后执行）

1. 创建 `/home/lab/lwaszh/mo-planner` 目录结构
2. 复制无人机 USD 到 `mo-planner/source/mo_planner/mo_planner/assets/usd/`
3. 在新项目中编写/整理环境侧代码（assets / controllers / sensors / tasks / mdp）
4. 新写 `agents/common.py`、`agents/ppo.py`、`agents/ppo.yaml`（单帧 CNN + PPO）
5. 新写 `scripts/train.py`、`eval.py` 及其余脚本
6. 编写 `README.md`、`pyproject.toml`、`setup.py`、`extension.toml`
7. 在容器 `isaaclab` 中安装 `mo_planner`（editable），不影响已安装的 `nav`
8. 验证：
   - `list_envs.py` 显示 `Mo-Planner-v0`
   - `zero_agent.py --task Mo-Planner-v0 --num_envs 4` 正常
   - 深度相机/障碍物运动 smoke test 正常
   - `test_drone_dynamics.py` 通过
   - `train.py --num_envs 4 --max_iterations 1` 跑通并保存 checkpoint
   - `eval.py --checkpoint ...` 跑通

---

## 8. 待确认项（请确认或修改）

1. **任务环境是否完全沿用 nav**（同样的 40×40 地形、100 个动态障碍物、奖励/终止权重、观测定义）？
   还是希望 baseline 更简单（例如去掉动态障碍物、只保留静态地形）？
2. **动作分布**：默认沿用 Beta 分布（与原 nav 一致）；是否需要改成标准 PPO 的 Gaussian + tanh？
3. **CNN 结构**：默认沿用 Conv(1→16→32→64, stride2) + 2×3 区域池化 + MLP 融合；
   是否希望更简单的「CNN 后直接 flatten + MLP」结构？
4. **网络宽度**：默认 visual 256 / state 64 / goal 64 / hidden 256；是否沿用原 token_dim=128？
5. **是否保留 wandb 离线日志**（默认保留，可关闭）？
6. **任务名/包名**：`Mo-Planner-v0` / `mo_planner` 是否 OK？是否需要保留 `Template-Nav-v0` 别名？
7. **git**：新项目是否初始化新的 git 仓库（不继承 nav 历史）？
8. **动态障碍物**：是否保留 Newton 下的「可见网格 + 管理器 + 相机同步」方案（默认保留）？

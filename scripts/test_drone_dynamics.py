"""Fly the project quadcopter around a rectangular waypoint trajectory.

Usage:
    isaaclab -p scripts/test_drone_dynamics.py [--headless]
    （Isaac Lab 3.0 / Isaac Sim 6.2，默认 Newton 物理后端）
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description="Fly the project quadcopter around a rectangular waypoint trajectory.")
parser.add_argument("--hover_duration_s", type=float, default=3.0, help="Duration of the zero-velocity hover phase.")
parser.add_argument("--forward_distance_m", type=float, default=10.0, help="Rectangle length along world +X in meters.")
parser.add_argument("--left_distance_m", type=float, default=5.0, help="Rectangle width along world +Y in meters.")
parser.add_argument("--cruise_speed_mps", type=float, default=0.8, help="World-frame waypoint tracking speed in m/s.")
parser.add_argument("--waypoint_tolerance_m", type=float, default=0.20, help="Planar distance required to reach a waypoint.")
parser.add_argument("--corner_settle_s", type=float, default=0.25, help="Zero-velocity settling time at each waypoint.")
parser.add_argument("--leg_timeout_scale", type=float, default=2.5, help="Maximum leg duration as a multiple of nominal travel time.")
parser.add_argument("--sim_dt", type=float, default=1.0 / 120.0, help="Physics timestep in seconds.")
parser.add_argument("--strict", action="store_true", help="Exit with a non-zero status when a dynamics criterion fails.")
parser.add_argument("--headless", action="store_true", default=False, help="Deprecated no-op; headless is the default. Use --viz kit for a viewport.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app


import torch

from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sim import SimulationContext
from isaaclab.utils import configclass

from mo_planner.assets import DRONE_CFG
from mo_planner.controllers import VelocityController, VelocityControllerCfg


@configclass
class _DroneSceneCfg(InteractiveSceneCfg):
    """单无人机场景：地面、灯光与无人机。"""

    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg(size=(20.0, 20.0)))
    light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(intensity=2000.0, color=(0.8, 0.8, 0.8)),
    )
    robot: ArticulationCfg = DRONE_CFG


@dataclass
class PhaseMetrics:
    name: str
    samples: torch.Tensor

    @property
    def final_position(self) -> torch.Tensor:
        return self.samples[-1, 0:3]

    @property
    def final_velocity(self) -> torch.Tensor:
        return self.samples[-1, 3:6]


@dataclass
class WaypointMetrics:
    name: str
    target_position: torch.Tensor
    samples: torch.Tensor
    reached: bool
    elapsed_s: float

    @property
    def final_position(self) -> torch.Tensor:
        return self.samples[-1, 0:3]

    @property
    def position_error(self) -> float:
        return torch.linalg.vector_norm(self.final_position[:2] - self.target_position[:2]).item()


def _spawn_scene() -> tuple[SimulationContext, Articulation, InteractiveScene]:
    sim_cfg = sim_utils.SimulationCfg(dt=args_cli.sim_dt, device=args_cli.device)
    sim_cfg.physics = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(solver="newton", integrator="implicitfast", njmax=200, nconmax=100),
        num_substeps=1,
        use_cuda_graph=True,
    )
    sim = SimulationContext(sim_cfg)
    sim.set_camera_view(eye=[5.0, 5.0, 3.5], target=[0.0, 0.0, 1.5])

    # Isaac Lab 3.0 的 Newton 后端要求通过场景克隆计划复制资产。
    scene = InteractiveScene(_DroneSceneCfg(num_envs=1, env_spacing=0.0))
    robot = scene["robot"]
    sim.reset()
    print("[INFO] Simulation reset complete.", flush=True)
    return sim, robot, scene


def _reset_robot(robot: Articulation, controller: VelocityController) -> None:
    root_pose = robot.data.default_root_pose.torch.clone()
    root_velocity = torch.zeros((robot.num_instances, 6), device=robot.device, dtype=torch.float32)
    robot.write_root_link_pose_to_sim_index(root_pose=root_pose)
    robot.write_root_link_velocity_to_sim_index(root_velocity=root_velocity)
    robot.write_joint_position_to_sim_index(position=robot.data.default_joint_pos.torch)
    robot.write_joint_velocity_to_sim_index(velocity=robot.data.default_joint_vel.torch)
    robot.reset()
    controller.reset_idx(torch.arange(robot.num_instances, device=robot.device))


def _root_pose_w(robot: Articulation) -> torch.Tensor:
    """根 link 世界系位姿 (N, 7)，四元数顺序为 (x, y, z, w)。"""
    return robot.data.root_link_pose_w.torch


def _sample_root_state(robot: Articulation) -> torch.Tensor:
    pose = _root_pose_w(robot)[0]
    velocity = robot.data.root_link_vel_w.torch[0]
    return torch.cat((pose[0:3], velocity[0:3], velocity[3:6], pose[3:7])).detach().cpu()


def _step_simulation(
    sim: SimulationContext,
    robot: Articulation,
    controller: VelocityController,
    command: torch.Tensor,
) -> torch.Tensor:
    controller.apply_action(command)
    robot.write_data_to_sim()
    sim.step()
    robot.update(sim.get_physics_dt())
    return _sample_root_state(robot)


def _hold_velocity(
    sim: SimulationContext,
    robot: Articulation,
    controller: VelocityController,
    name: str,
    duration_s: float,
    velocity_command: tuple[float, float, float],
) -> PhaseMetrics:
    steps = max(1, round(duration_s / sim.get_physics_dt()))
    command = torch.tensor(velocity_command, device=sim.device, dtype=torch.float32).unsqueeze(0)
    samples: list[torch.Tensor] = []

    for _ in range(steps):
        samples.append(_step_simulation(sim, robot, controller, command))

    print(f"[INFO] Completed {name} phase ({steps} physics steps).", flush=True)
    return PhaseMetrics(name=name, samples=torch.stack(samples))


def _fly_to_waypoint(
    sim: SimulationContext,
    robot: Articulation,
    controller: VelocityController,
    name: str,
    target_position: torch.Tensor,
) -> WaypointMetrics:
    position = _root_pose_w(robot)[0, 0:3]
    planar_distance = torch.linalg.vector_norm(target_position[:2] - position[:2]).item()
    nominal_duration = planar_distance / args_cli.cruise_speed_mps
    max_steps = max(1, round(max(1.0, nominal_duration * args_cli.leg_timeout_scale) / sim.get_physics_dt()))
    zero_command = torch.zeros((1, 3), device=sim.device)
    samples: list[torch.Tensor] = []
    reached = False

    print(f"[INFO] Flying {name} to {target_position.tolist()}.", flush=True)
    for step in range(max_steps):
        position = _root_pose_w(robot)[0, 0:3]
        error = target_position - position
        planar_error = torch.linalg.vector_norm(error[:2])
        if planar_error.item() <= args_cli.waypoint_tolerance_m:
            reached = True
            break

        command = torch.zeros((1, 3), device=sim.device)
        command[0, :2] = args_cli.cruise_speed_mps * error[:2] / planar_error
        command[0, 2] = torch.clamp(2.0 * error[2], min=-0.5, max=0.5)
        samples.append(_step_simulation(sim, robot, controller, command))

    settle_steps = max(1, round(args_cli.corner_settle_s / sim.get_physics_dt()))
    for _ in range(settle_steps):
        samples.append(_step_simulation(sim, robot, controller, zero_command))

    elapsed_s = (len(samples) if reached else max_steps + settle_steps) * sim.get_physics_dt()
    metrics = WaypointMetrics(
        name=name,
        target_position=target_position.detach().cpu(),
        samples=torch.stack(samples),
        reached=reached,
        elapsed_s=elapsed_s,
    )
    print(
        f"[INFO] {name}: reached={metrics.reached}, error={metrics.position_error:.3f} m, "
        f"duration={metrics.elapsed_s:.2f} s.",
        flush=True,
    )
    return metrics


def _validate(hover: PhaseMetrics, legs: list[WaypointMetrics], initial_position: torch.Tensor) -> list[str]:
    failures: list[str] = []
    all_samples = torch.cat([hover.samples, *(leg.samples for leg in legs)])
    if not torch.isfinite(all_samples).all():
        failures.append("non-finite root state encountered")

    hover_altitude_error = torch.max(torch.abs(hover.samples[:, 2] - hover.samples[0, 2])).item()
    hover_vertical_speed = torch.abs(hover.final_velocity[2]).item()
    final_position_error = torch.linalg.vector_norm(legs[-1].final_position[:2] - initial_position[:2]).item()

    print("\n[RESULT] Dynamics summary", flush=True)
    print(f"  hover altitude drift: {hover_altitude_error:.3f} m", flush=True)
    print(f"  hover final vertical speed: {hover_vertical_speed:.3f} m/s", flush=True)
    for leg in legs:
        print(f"  {leg.name}: reached={leg.reached}, planar error={leg.position_error:.3f} m", flush=True)
    print(f"  return-to-origin error: {final_position_error:.3f} m", flush=True)

    if hover_altitude_error > 0.75:
        failures.append(f"hover altitude drift exceeded 0.75 m ({hover_altitude_error:.3f} m)")
    if hover_vertical_speed > 2.0:
        failures.append(f"hover vertical speed exceeded 2.0 m/s ({hover_vertical_speed:.3f} m/s)")
    for leg in legs:
        if not leg.reached:
            failures.append(f"{leg.name} did not reach its waypoint")
        elif leg.position_error > args_cli.waypoint_tolerance_m:
            failures.append(f"{leg.name} settled outside the waypoint tolerance ({leg.position_error:.3f} m)")
    if final_position_error > args_cli.waypoint_tolerance_m:
        failures.append(f"return-to-origin error exceeded tolerance ({final_position_error:.3f} m)")
    return failures


def main() -> int:
    sim, robot, _scene = _spawn_scene()
    print("[INFO] Creating velocity controller.", flush=True)
    controller = VelocityController(
        robot=robot,
        cfg=VelocityControllerCfg(),
        num_envs=robot.num_instances,
        device=sim.device,
        dt=sim.get_physics_dt(),
    )
    print("[INFO] Drone articulation loaded", flush=True)
    print(f"  bodies: {robot.body_names}", flush=True)
    print(f"  joints: {robot.joint_names}", flush=True)
    print(f"  total mass: {robot.data.body_mass.torch.sum().item():.4f} kg", flush=True)
    print(f"  control body: {controller.body_names[0]} (id={controller.body_id})", flush=True)

    _reset_robot(robot, controller)
    print("[INFO] Robot reset complete; starting hover phase.", flush=True)
    hover = _hold_velocity(sim, robot, controller, "hover", args_cli.hover_duration_s, (0.0, 0.0, 0.0))
    initial_position = _root_pose_w(robot)[0, 0:3].detach().clone()
    x_side = torch.tensor([args_cli.forward_distance_m, 0.0, 0.0], device=sim.device)
    y_side = torch.tensor([0.0, args_cli.left_distance_m, 0.0], device=sim.device)
    waypoints = [
        ("forward (+X)", initial_position + x_side),
        ("left (+Y)", initial_position + x_side + y_side),
        ("backward (-X)", initial_position + y_side),
        ("return (-Y)", initial_position),
    ]
    legs: list[WaypointMetrics] = []
    for name, target_position in waypoints:
        leg = _fly_to_waypoint(sim, robot, controller, name, target_position)
        legs.append(leg)
        if not leg.reached:
            break
    failures = _validate(hover, legs, initial_position.detach().cpu())

    if failures:
        print("[FAIL] " + "; ".join(failures), flush=True)
        return 1
    print("[PASS] UAV dynamics smoke test passed.", flush=True)
    return 0


if __name__ == "__main__":
    import traceback

    try:
        exit_code = main()
    except BaseException:
        # Isaac Lab 3.0 的 AppLauncher.close() 会以 SystemExit 结束进程，
        # 必须先打印真实异常，避免被 finally 中的 close() 掩盖。
        traceback.print_exc()
        simulation_app.close(exit_code=1)
        raise
    simulation_app.close(exit_code=exit_code if args_cli.strict else 0)

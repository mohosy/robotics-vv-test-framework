"""Software-in-the-loop (SIL) simulation runner for V&V testing."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol, Tuple

import numpy as np

from robotics_vv.scenarios.loader import ScenarioDefinition


# ---------------------------------------------------------------------------
# Protocols for pluggable components
# ---------------------------------------------------------------------------

class SensorInterface(Protocol):
    """Protocol that all sensor implementations must satisfy."""

    name: str

    def sample(self, robot_pose: np.ndarray, world: Any) -> Dict[str, Any]:
        """Return a sensor reading given current robot pose and world."""
        ...


class ModuleInterface(Protocol):
    """Protocol for perception / localisation / planning / control modules."""

    name: str

    def step(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """Process one timestep and return outputs."""
        ...


class RobotInterface(Protocol):
    """Protocol for the robot model."""

    def get_pose(self) -> np.ndarray:
        """Return the current pose [x, y, theta]."""
        ...

    def apply_control(self, cmd: Dict[str, Any], dt: float) -> None:
        """Apply a control command and advance kinematics by dt."""
        ...


class WorldInterface(Protocol):
    """Protocol for the simulated world."""

    def check_collision(self, pose: np.ndarray, radius: float) -> bool:
        """Return True if the robot at *pose* with *radius* is in collision."""
        ...

    def step(self, dt: float) -> None:
        """Advance dynamic world elements by dt."""
        ...


class FaultInjectorInterface(Protocol):
    """Protocol for the fault injection engine."""

    def tick(self, sim_time: float) -> None:
        """Advance fault schedule to *sim_time*."""
        ...

    def get_active_faults(self) -> List[Dict[str, Any]]:
        """Return currently active faults."""
        ...

    def apply_sensor_fault(self, sensor_name: str, reading: Dict[str, Any]) -> Dict[str, Any]:
        """Apply active faults to a sensor reading, returning modified data."""
        ...

    def apply_actuator_fault(self, cmd: Dict[str, Any]) -> Dict[str, Any]:
        """Apply active actuator faults to a control command."""
        ...


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class TimestepLog:
    """Structured log entry for a single simulation timestep."""

    time: float
    pose: List[float]
    sensor_readings: Dict[str, Any]
    module_outputs: Dict[str, Any]
    control_cmd: Dict[str, Any]
    active_faults: List[Dict[str, Any]]
    collision: bool
    waypoint_reached: Optional[int]
    safety_violation: bool


@dataclass
class SimulationResult:
    """Complete result of a SIL simulation run.

    Attributes:
        scenario_name: Name of the executed scenario.
        passed: Whether the run met all pass criteria.
        duration: Wall-clock duration of the simulation in seconds.
        sim_time: Total simulated time in seconds.
        final_pose: Robot pose at termination [x, y, theta].
        waypoints_reached: Number of waypoints reached.
        collisions: Total collision count.
        position_errors: Per-waypoint position error list.
        safety_violations: Total safety violation count.
        fault_log: Chronological list of fault events.
        full_trajectory: List of [x, y, theta] poses at each timestep.
        module_outputs: Aggregated module output history.
        termination_reason: Why the simulation ended.
        timestep_logs: Full structured per-timestep log.
    """

    scenario_name: str = ""
    passed: bool = False
    duration: float = 0.0
    sim_time: float = 0.0
    final_pose: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    waypoints_reached: int = 0
    collisions: int = 0
    position_errors: List[float] = field(default_factory=list)
    safety_violations: int = 0
    fault_log: List[Dict[str, Any]] = field(default_factory=list)
    full_trajectory: List[List[float]] = field(default_factory=list)
    module_outputs: Dict[str, List[Dict[str, Any]]] = field(default_factory=dict)
    termination_reason: str = ""
    timestep_logs: List[TimestepLog] = field(default_factory=list)


# ---------------------------------------------------------------------------
# SIL Runner
# ---------------------------------------------------------------------------

class SILRunner:
    """Main software-in-the-loop simulation loop.

    Orchestrates sensor sampling, module execution, fault injection,
    kinematics, and result collection for a single scenario run.
    """

    # Waypoint reach threshold in metres
    WAYPOINT_RADIUS: float = 1.0
    # Robot collision radius in metres
    ROBOT_RADIUS: float = 0.5
    # Minimum safe obstacle clearance (m) for safety violation detection
    SAFETY_CLEARANCE: float = 0.3

    def __init__(
        self,
        scenario: ScenarioDefinition,
        robot: RobotInterface,
        world: WorldInterface,
        sensors: List[SensorInterface],
        modules: Dict[str, ModuleInterface],
        fault_injector: FaultInjectorInterface,
    ) -> None:
        """Initialise the SIL runner.

        Args:
            scenario: The scenario definition to execute.
            robot: Robot kinematics model.
            world: Simulated world with collision checking.
            sensors: List of sensor instances.
            modules: Dict mapping module role ('perception', 'localization',
                'planning', 'control') to module instances.
            fault_injector: Fault injection engine.
        """
        self.scenario = scenario
        self.robot = robot
        self.world = world
        self.sensors = sensors
        self.modules = modules
        self.fault_injector = fault_injector

    def run(self, dt: float = 0.05) -> SimulationResult:
        """Execute the full simulation loop.

        The loop proceeds as follows each timestep:
            1. Tick fault injector
            2. Sample all sensors (apply sensor faults)
            3. Run perception module
            4. Run localisation module
            5. Run planning module
            6. Run control module
            7. Apply actuator faults to control command
            8. Apply control to robot kinematics
            9. Step world
            10. Check collisions and waypoint progress
            11. Log everything
            12. Check termination conditions

        Args:
            dt: Simulation timestep in seconds.

        Returns:
            A SimulationResult with all collected data.
        """
        wall_start = time.monotonic()

        sim_time = 0.0
        collisions = 0
        safety_violations = 0
        waypoint_idx = 0
        waypoints = self.scenario.waypoints
        total_waypoints = len(waypoints)

        trajectory: List[List[float]] = []
        position_errors: List[float] = []
        fault_log: List[Dict[str, Any]] = []
        timestep_logs: List[TimestepLog] = []
        module_output_history: Dict[str, List[Dict[str, Any]]] = {
            name: [] for name in self.modules
        }

        termination_reason = "max_duration"
        prev_faults: List[str] = []

        while sim_time < self.scenario.max_duration:
            # 1. Tick fault injector
            self.fault_injector.tick(sim_time)
            active_faults = self.fault_injector.get_active_faults()

            # Log newly activated faults
            active_ids = [f"{f.get('type')}:{f.get('target')}" for f in active_faults]
            for af in active_faults:
                fid = f"{af.get('type')}:{af.get('target')}"
                if fid not in prev_faults:
                    fault_log.append({"time": sim_time, **af})
            prev_faults = active_ids

            # 2. Sample sensors
            pose = self.robot.get_pose()
            sensor_readings: Dict[str, Any] = {}
            for sensor in self.sensors:
                raw = sensor.sample(pose, self.world)
                reading = self.fault_injector.apply_sensor_fault(sensor.name, raw)
                sensor_readings[sensor.name] = reading

            # 3-6. Run modules in pipeline order
            pipeline_input: Dict[str, Any] = {
                "sensor_readings": sensor_readings,
                "pose_estimate": pose.tolist() if isinstance(pose, np.ndarray) else list(pose),
                "sim_time": sim_time,
                "dt": dt,
                "waypoints": waypoints,
                "current_waypoint_idx": waypoint_idx,
                "active_faults": active_faults,
            }

            module_step_outputs: Dict[str, Any] = {}
            for role in ["perception", "localization", "planning", "control"]:
                module = self.modules.get(role)
                if module is not None:
                    out = module.step(pipeline_input)
                    module_step_outputs[role] = out
                    module_output_history[role].append(out)
                    pipeline_input.update(out)

            # 7. Apply actuator faults
            control_cmd = module_step_outputs.get("control", {})
            control_cmd = self.fault_injector.apply_actuator_fault(control_cmd)

            # 8. Apply control to robot
            self.robot.apply_control(control_cmd, dt)

            # 9. Step world
            self.world.step(dt)

            # 10. Check collisions and waypoint progress
            new_pose = self.robot.get_pose()
            pose_list = new_pose.tolist() if isinstance(new_pose, np.ndarray) else list(new_pose)
            trajectory.append(pose_list)

            collision = self.world.check_collision(new_pose, self.ROBOT_RADIUS)
            if collision:
                collisions += 1

            # Safety violation: close call even if no collision
            near_miss = self.world.check_collision(new_pose, self.ROBOT_RADIUS + self.SAFETY_CLEARANCE)
            safety_violation = near_miss and not collision
            if safety_violation:
                safety_violations += 1

            waypoint_reached: Optional[int] = None
            if waypoint_idx < total_waypoints:
                wp = waypoints[waypoint_idx]
                dist = math.hypot(pose_list[0] - wp[0], pose_list[1] - wp[1])
                position_errors.append(dist)
                if dist < self.WAYPOINT_RADIUS:
                    waypoint_reached = waypoint_idx
                    waypoint_idx += 1

            # 11. Log
            ts_log = TimestepLog(
                time=round(sim_time, 4),
                pose=pose_list,
                sensor_readings=sensor_readings,
                module_outputs=module_step_outputs,
                control_cmd=control_cmd,
                active_faults=active_faults,
                collision=collision,
                waypoint_reached=waypoint_reached,
                safety_violation=safety_violation,
            )
            timestep_logs.append(ts_log)

            sim_time += dt

            # 12. Termination checks
            if waypoint_idx >= total_waypoints:
                termination_reason = "goal_reached"
                break

            if collisions > self.scenario.pass_criteria.max_collisions + 5:
                termination_reason = "critical_collision"
                break

            if safety_violations > self.scenario.pass_criteria.max_safety_violations + 10:
                termination_reason = "critical_safety"
                break

        wall_duration = time.monotonic() - wall_start

        # Evaluate pass criteria
        criteria = self.scenario.pass_criteria
        final_pose = trajectory[-1] if trajectory else [0.0, 0.0, 0.0]
        max_pos_err = max(position_errors) if position_errors else 0.0

        passed = (
            max_pos_err <= criteria.max_position_error
            and sim_time <= criteria.max_completion_time
            and waypoint_idx >= criteria.min_waypoints_reached
            and collisions <= criteria.max_collisions
            and safety_violations <= criteria.max_safety_violations
        )

        # Run custom checks
        result = SimulationResult(
            scenario_name=self.scenario.name,
            passed=passed,
            duration=wall_duration,
            sim_time=sim_time,
            final_pose=final_pose,
            waypoints_reached=waypoint_idx,
            collisions=collisions,
            position_errors=position_errors,
            safety_violations=safety_violations,
            fault_log=fault_log,
            full_trajectory=trajectory,
            module_outputs=module_output_history,
            termination_reason=termination_reason,
            timestep_logs=timestep_logs,
        )

        for check in criteria.custom_checks:
            if not check(result):
                result.passed = False
                break

        return result

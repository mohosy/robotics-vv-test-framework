#!/usr/bin/env python3
"""
Robotics V&V Test Framework -- Command-Line Interface
======================================================

Main entry point for running verification and validation scenarios,
test suites, Monte Carlo analyses, stress tests, and coverage reports
against a simulated autonomous robot.

Usage:
    python3 main.py demo                        # Quick showcase of all features
    python3 main.py list                        # List available scenarios
    python3 main.py run --scenario <name>       # Run a single scenario
    python3 main.py suite                       # Run the full test suite
    python3 main.py monte-carlo --scenario <n>  # Monte Carlo analysis
    python3 main.py stress                      # Maximum fault density stress test
    python3 main.py coverage                    # Full suite + coverage report
    python3 main.py report                      # Full suite + text evidence report
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from dataclasses import asdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Framework imports
# ---------------------------------------------------------------------------
from robotics_vv.scenarios.library import ScenarioLibrary
from robotics_vv.scenarios.loader import ScenarioDefinition, PassCriteria
from robotics_vv.runner.harness import (
    ComponentFactory,
    TestHarness,
    TestResult,
    SuiteResult,
    MonteCarloResult,
)
from robotics_vv.runner.sil import SimulationResult
from robotics_vv.runner.coverage import CoverageTracker, CoverageReport
from robotics_vv.core.robot import Robot, RobotState
from robotics_vv.core.world import World, WorldConfig, WeatherCondition, LightingCondition, TerrainType
from robotics_vv.core.sensor import LidarSensor, IMUSensor, GPSSensor, CameraSensor, EncoderSensor
from robotics_vv.modules.perception import PerceptionModule, PerceptionConfig
from robotics_vv.modules.localization import LocalizationModule, LocalizationConfig
from robotics_vv.modules.planning import PlanningModule, PlanningConfig
from robotics_vv.modules.control import ControlModule, ControlConfig
from robotics_vv.faults.injector import FaultInjector, FaultDefinition, FaultEffect, FaultSeverity

# ---------------------------------------------------------------------------
# Terminal formatting helpers
# ---------------------------------------------------------------------------

_WIDTH = 78

def _hr(char: str = "-") -> str:
    return char * _WIDTH

def _banner(text: str) -> str:
    pad = max(0, _WIDTH - len(text) - 4)
    left = pad // 2
    right = pad - left
    return f"{'=' * left}  {text}  {'=' * right}"

def _header(text: str) -> str:
    return f"\n{_hr('=')}\n  {text}\n{_hr('=')}"

def _subheader(text: str) -> str:
    return f"\n  {text}\n  {'-' * len(text)}"

def _status_icon(passed: bool) -> str:
    return "[PASS]" if passed else "[FAIL]"

def _pct(value: float) -> str:
    return f"{value * 100:.1f}%"

def _right_align(label: str, value: str, width: int = _WIDTH - 4) -> str:
    gap = max(1, width - len(label) - len(value))
    return f"  {label}{'.' * gap}{value}"

def _table_row(cols: List[str], widths: List[int]) -> str:
    parts = []
    for c, w in zip(cols, widths):
        parts.append(f" {c:<{w}} ")
    return "|".join(parts)

def _progress_bar(current: int, total: int, width: int = 40) -> str:
    frac = current / max(total, 1)
    filled = int(frac * width)
    bar = "#" * filled + "-" * (width - filled)
    return f"[{bar}] {current}/{total}"


# ---------------------------------------------------------------------------
# Adapter wrappers to satisfy SIL runner protocols
# ---------------------------------------------------------------------------

class _RobotAdapter:
    """Wraps core.Robot to satisfy sil.RobotInterface protocol."""

    def __init__(self, robot: Robot) -> None:
        self._robot = robot

    def get_pose(self) -> np.ndarray:
        s = self._robot.state
        return np.array([s.x, s.y, s.theta])

    def apply_control(self, cmd: Dict[str, Any], dt: float) -> None:
        steering = cmd.get("steering_angle", 0.0)
        throttle = cmd.get("throttle", 0.0)
        self._robot.step(dt, steering, throttle)


class _WorldAdapter:
    """Wraps core.World to satisfy sil.WorldInterface protocol."""

    def __init__(self, world: World) -> None:
        self._world = world

    def check_collision(self, pose: np.ndarray, radius: float) -> bool:
        x, y = float(pose[0]), float(pose[1])
        if not self._world.in_bounds(x, y):
            return True
        # Check a few points around the robot circle
        for angle in np.linspace(0, 2 * np.pi, 8, endpoint=False):
            px = x + radius * np.cos(angle)
            py = y + radius * np.sin(angle)
            if self._world.in_bounds(px, py) and self._world.is_occupied(px, py):
                return True
        return self._world.is_occupied(x, y)

    def step(self, dt: float) -> None:
        pass  # Static world


class _SensorAdapter:
    """Wraps a core sensor model to satisfy sil.SensorInterface protocol."""

    def __init__(self, sensor: Any, name: str, robot_ref: Robot, world_ref: World) -> None:
        self._sensor = sensor
        self.name = name
        self._robot_ref = robot_ref
        self._world_ref = world_ref

    def sample(self, robot_pose: np.ndarray, world: Any) -> Dict[str, Any]:
        state = RobotState(
            x=float(robot_pose[0]),
            y=float(robot_pose[1]),
            theta=float(robot_pose[2]),
            vx=self._robot_ref.state.vx,
            vy=self._robot_ref.state.vy,
            omega=self._robot_ref.state.omega,
            timestamp=self._robot_ref.state.timestamp,
        )
        reading = self._sensor.sample(state, self._world_ref)
        return {
            "data": reading.data,
            "noise_level": reading.noise_level,
            "is_valid": reading.is_valid,
            "timestamp": reading.timestamp,
        }


class _ModuleAdapter:
    """Generic module adapter satisfying sil.ModuleInterface."""

    def __init__(self, name: str) -> None:
        self.name = name

    def step(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        raise NotImplementedError


class _PerceptionAdapter(_ModuleAdapter):
    def __init__(self, module: PerceptionModule) -> None:
        super().__init__("perception")
        self._mod = module

    def step(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        readings = inputs.get("sensor_readings", {})
        pose = inputs.get("pose_estimate", [0, 0, 0])
        lidar_data = np.zeros(10)
        camera_data: List[Tuple[float, float, float]] = []
        if "lidar" in readings:
            lidar_data = readings["lidar"].get("data", lidar_data)
        if "camera" in readings:
            cd = readings["camera"].get("data", np.empty((0, 2)))
            if cd is not None and len(cd) > 0:
                camera_data = [(float(r[0]), float(r[1]), 0.8) for r in cd]
        out = self._mod.process(lidar_data, camera_data, np.array(pose[:3]))
        return {
            "detected_obstacles": out.detected_obstacles,
            "drivable_area_mask": out.drivable_area_mask,
            "perception_confidence": out.confidence_score,
        }


class _LocalizationAdapter(_ModuleAdapter):
    def __init__(self, module: LocalizationModule) -> None:
        super().__init__("localization")
        self._mod = module
        self._initialized = False

    def step(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        dt = inputs.get("dt", 0.05)
        readings = inputs.get("sensor_readings", {})

        if not self._initialized:
            pose = inputs.get("pose_estimate", [0, 0, 0])
            init_state = np.array([pose[0], pose[1], pose[2], 0.0, 0.0])
            self._mod.initialize(init_state)
            self._initialized = True

        self._mod.predict(dt, np.array([0.0, 0.0]))

        sensor_dict: Dict[str, np.ndarray] = {}
        if "gps" in readings and readings["gps"].get("is_valid", False):
            gps_data = readings["gps"]["data"]
            if gps_data is not None and not np.any(np.isnan(gps_data)):
                sensor_dict["gps"] = gps_data[:2]
        if "imu" in readings and readings["imu"].get("is_valid", False):
            imu_data = readings["imu"]["data"]
            if imu_data is not None and len(imu_data) >= 3:
                sensor_dict["imu"] = np.array([imu_data[2], imu_data[2]])  # theta proxy, omega
        if "encoder" in readings and readings["encoder"].get("is_valid", False):
            enc_data = readings["encoder"]["data"]
            if enc_data is not None and len(enc_data) >= 2:
                sensor_dict["encoder"] = np.array([(enc_data[0] + enc_data[1]) / 2.0])

        loc_out = self._mod.update(sensor_dict)
        return {
            "estimated_pose": loc_out.estimated_pose.tolist(),
            "localization_confidence": loc_out.confidence,
            "is_gps_denied": loc_out.is_gps_denied,
            "pose_estimate": loc_out.estimated_pose.tolist() + loc_out.velocity.tolist(),
        }


class _PlanningAdapter(_ModuleAdapter):
    def __init__(self, module: PlanningModule) -> None:
        super().__init__("planning")
        self._mod = module

    def step(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        pose_est = inputs.get("pose_estimate", inputs.get("estimated_pose", [0, 0, 0]))
        if len(pose_est) < 3:
            pose_est = list(pose_est) + [0.0] * (3 - len(pose_est))
        pose = np.array(pose_est[:3])
        waypoints = inputs.get("waypoints", [])
        wp_idx = inputs.get("current_waypoint_idx", 0)
        if wp_idx < len(waypoints):
            goal = np.array(waypoints[wp_idx][:2])
        else:
            goal = pose[:2]
        obstacles = inputs.get("detected_obstacles", [])
        grid = inputs.get("drivable_area_mask", np.zeros((50, 50), dtype=np.uint8))
        out = self._mod.plan(pose, goal, grid, obstacles)
        return {
            "path": out.path,
            "planning_cost": out.cost,
            "is_feasible": out.is_feasible,
            "is_emergency_stop": out.is_emergency_stop,
        }


class _ControlAdapter(_ModuleAdapter):
    def __init__(self, module: ControlModule) -> None:
        super().__init__("control")
        self._mod = module

    def step(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        pose_est = inputs.get("pose_estimate", [0, 0, 0, 0])
        if len(pose_est) < 4:
            pose_est = list(pose_est) + [0.0] * (4 - len(pose_est))
        robot_state = np.array(pose_est[:4])
        path = inputs.get("path", [])
        obstacles = inputs.get("detected_obstacles", [])

        if inputs.get("is_emergency_stop", False) or len(path) < 2:
            return {"steering_angle": 0.0, "throttle": 0.0}

        out = self._mod.compute(robot_state, path, obstacles)
        return {
            "steering_angle": out.steering_angle,
            "throttle": out.throttle,
            "tracking_error": out.tracking_error,
        }


class _FaultInjectorAdapter:
    """Wraps faults.FaultInjector to satisfy sil.FaultInjectorInterface."""

    def __init__(self, injector: FaultInjector) -> None:
        self._inj = injector

    def tick(self, sim_time: float) -> None:
        self._inj.tick(sim_time)

    def get_active_faults(self) -> List[Dict[str, Any]]:
        return [
            {
                "type": af.definition.effect.value,
                "target": af.definition.target_sensor,
                "severity": af.definition.severity.value,
            }
            for af in self._inj.get_active_faults()
        ]

    def apply_sensor_fault(self, sensor_name: str, reading: Dict[str, Any]) -> Dict[str, Any]:
        data = reading.get("data")
        if data is not None and isinstance(data, np.ndarray):
            result = self._inj.apply_to_sensor(sensor_name, data)
            if result is None:
                reading = dict(reading)
                reading["data"] = None
                reading["is_valid"] = False
            else:
                reading = dict(reading)
                reading["data"] = result
        return reading

    def apply_actuator_fault(self, cmd: Dict[str, Any]) -> Dict[str, Any]:
        arr = np.array([cmd.get("steering_angle", 0.0), cmd.get("throttle", 0.0)])
        result = self._inj.apply_to_actuator(arr)
        return {"steering_angle": float(result[0]), "throttle": float(result[1])}


# ---------------------------------------------------------------------------
# Component factory
# ---------------------------------------------------------------------------

_FAULT_EFFECT_MAP = {
    "sensor_denial": FaultEffect.GPS_DENIAL,
    "sensor_degradation": FaultEffect.SENSOR_NOISE_INCREASE,
    "sensor_bias": FaultEffect.SENSOR_BIAS,
    "sensor_spoofing": FaultEffect.GPS_SPOOF,
    "actuator_degradation": FaultEffect.ACTUATOR_DEGRADATION,
    "dynamic_obstacle": FaultEffect.PERCEPTION_FALSE_POSITIVE,
}

_SEVERITY_MAP = {
    (0.0, 0.3): FaultSeverity.MINOR,
    (0.3, 0.6): FaultSeverity.MODERATE,
    (0.6, 0.9): FaultSeverity.SEVERE,
    (0.9, 1.1): FaultSeverity.CRITICAL,
}


def _severity_from_float(v: float) -> FaultSeverity:
    for (lo, hi), sev in _SEVERITY_MAP.items():
        if lo <= v < hi:
            return sev
    return FaultSeverity.CRITICAL


class DefaultComponentFactory(ComponentFactory):
    """Builds all simulation components from a ScenarioDefinition."""

    def __init__(self, seed: Optional[int] = None) -> None:
        self._seed = seed
        self._robot: Optional[Robot] = None
        self._world: Optional[World] = None

    def build_robot(self, scenario: ScenarioDefinition) -> _RobotAdapter:
        start = scenario.waypoints[0] if scenario.waypoints else [0.0, 0.0]
        initial = RobotState(x=start[0], y=start[1], theta=0.0)
        self._robot = Robot(
            wheelbase=0.5,
            max_speed=2.0,
            max_steering_angle=np.pi / 4,
            collision_radius=0.5,
            initial_state=initial,
        )
        return _RobotAdapter(self._robot)

    def build_world(self, scenario: ScenarioDefinition) -> _WorldAdapter:
        wc = scenario.world_config
        bounds_raw = wc.get("bounds", [(-50, 50), (-50, 50)])
        if len(bounds_raw) == 2 and isinstance(bounds_raw[0], (list, tuple)):
            x_min, x_max = bounds_raw[0]
            y_min, y_max = bounds_raw[1]
        else:
            x_min, y_min, x_max, y_max = bounds_raw
        config = WorldConfig(
            grid_resolution=0.5,
            bounds=(float(x_min), float(y_min), float(x_max), float(y_max)),
        )
        self._world = World(config=config)
        for obs in wc.get("obstacles", []):
            pos = obs.get("position", [0, 0])
            if obs.get("type") == "cylinder":
                r = obs.get("radius", 1.0)
                self._world.add_obstacle_circle(pos[0], pos[1], r)
            elif obs.get("type") == "box":
                sz = obs.get("size", [1, 1])
                self._world.add_obstacle_rect(
                    pos[0] - sz[0] / 2, pos[1] - sz[1] / 2,
                    pos[0] + sz[0] / 2, pos[1] + sz[1] / 2,
                )
        return _WorldAdapter(self._world)

    def build_sensors(self, scenario: ScenarioDefinition) -> list:
        assert self._robot is not None and self._world is not None
        seed = self._seed
        sensors = [
            _SensorAdapter(LidarSensor(num_beams=36, max_range=20.0, seed=seed), "lidar", self._robot, self._world),
            _SensorAdapter(IMUSensor(seed=seed), "imu", self._robot, self._world),
            _SensorAdapter(GPSSensor(noise_std=0.5, seed=seed), "gps", self._robot, self._world),
            _SensorAdapter(CameraSensor(max_range=25.0, seed=seed), "camera", self._robot, self._world),
            _SensorAdapter(EncoderSensor(seed=seed), "encoder", self._robot, self._world),
        ]
        return sensors

    def build_modules(self, scenario: ScenarioDefinition) -> Dict[str, Any]:
        return {
            "perception": _PerceptionAdapter(PerceptionModule()),
            "localization": _LocalizationAdapter(LocalizationModule()),
            "planning": _PlanningAdapter(PlanningModule()),
            "control": _ControlAdapter(ControlModule()),
        }

    def build_fault_injector(self, scenario: ScenarioDefinition) -> _FaultInjectorAdapter:
        inj = FaultInjector()
        for f in scenario.faults:
            effect = _FAULT_EFFECT_MAP.get(f.get("type", ""), FaultEffect.SENSOR_NOISE_INCREASE)
            target = f.get("target", "unknown")
            # Map target-specific effects
            if f.get("type") == "sensor_denial" and target == "gps":
                effect = FaultEffect.GPS_DENIAL
            elif f.get("type") == "sensor_denial" and target == "camera":
                effect = FaultEffect.CAMERA_BLACKOUT
            elif f.get("type") == "sensor_spoofing" and target == "gps":
                effect = FaultEffect.GPS_SPOOF
            severity_val = f.get("severity", 0.5)
            duration = f.get("duration", -1)
            if duration < 0:
                duration = float("inf")
            params: Dict[str, Any] = {}
            if "spoof_offset" in f:
                params["spoof_offset"] = f["spoof_offset"]
            if "bias_rate" in f:
                params["bias"] = [f["bias_rate"] * 100, f["bias_rate"] * 100, f["bias_rate"] * 10]
            inj.schedule(FaultDefinition(
                effect=effect,
                severity=_severity_from_float(severity_val),
                target_sensor=target,
                parameters=params,
                start_time=f.get("onset_time", 0.0),
                duration=duration,
            ))
        return _FaultInjectorAdapter(inj)


# ---------------------------------------------------------------------------
# Scenario lookup
# ---------------------------------------------------------------------------

_SCENARIO_METHODS = {
    "nominal_navigation": ScenarioLibrary.nominal_navigation,
    "gps_denied_navigation": ScenarioLibrary.gps_denied_navigation,
    "obstacle_avoidance_stress": ScenarioLibrary.obstacle_avoidance_stress,
    "sensor_degradation_rain": ScenarioLibrary.sensor_degradation_rain,
    "multi_fault_resilience": ScenarioLibrary.multi_fault_resilience,
    "emergency_stop_validation": ScenarioLibrary.emergency_stop_validation,
    "long_duration_drift": ScenarioLibrary.long_duration_drift,
    "adversarial_gps_spoofing": ScenarioLibrary.adversarial_gps_spoofing,
    "narrow_corridor_precision": ScenarioLibrary.narrow_corridor_precision,
    "full_stress_test": ScenarioLibrary.full_stress_test,
}


def _get_scenario(name: str) -> ScenarioDefinition:
    if name not in _SCENARIO_METHODS:
        print(f"  Error: Unknown scenario '{name}'.")
        print(f"  Available: {', '.join(sorted(_SCENARIO_METHODS))}")
        sys.exit(1)
    return _SCENARIO_METHODS[name]()


# ---------------------------------------------------------------------------
# Result serialization
# ---------------------------------------------------------------------------

def _result_to_dict(result: TestResult) -> Dict[str, Any]:
    d: Dict[str, Any] = {
        "scenario_name": result.scenario_name,
        "passed": result.passed,
        "duration_s": round(result.duration, 4),
        "criteria_evaluation": result.criteria_evaluation,
    }
    if result.sim_result:
        sr = result.sim_result
        d["sim"] = {
            "sim_time": round(sr.sim_time, 2),
            "waypoints_reached": sr.waypoints_reached,
            "collisions": sr.collisions,
            "safety_violations": sr.safety_violations,
            "max_position_error": round(max(sr.position_errors) if sr.position_errors else 0.0, 4),
            "termination_reason": sr.termination_reason,
        }
    return d


def _save_json(data: Any, path: str) -> None:
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=str)
    print(f"\n  Results saved to: {path}")


# ---------------------------------------------------------------------------
# Display helpers
# ---------------------------------------------------------------------------

def _print_test_result(result: TestResult, verbose: bool = True) -> None:
    icon = _status_icon(result.passed)
    print(f"\n  {icon}  {result.scenario_name}")
    if result.sim_result and verbose:
        sr = result.sim_result
        max_err = max(sr.position_errors) if sr.position_errors else 0.0
        print(f"         Sim time: {sr.sim_time:.1f}s  |  Wall time: {result.duration:.2f}s")
        print(f"         Waypoints: {sr.waypoints_reached}  |  Max pos error: {max_err:.3f}m")
        print(f"         Collisions: {sr.collisions}  |  Safety violations: {sr.safety_violations}")
        print(f"         Termination: {sr.termination_reason}")
        if result.criteria_evaluation:
            fails = [k for k, v in result.criteria_evaluation.items() if not v]
            if fails:
                print(f"         Failed criteria: {', '.join(fails)}")


def _print_suite_table(suite: SuiteResult) -> None:
    print(_subheader("Test Results"))
    w_name, w_status, w_err, w_time, w_wp, w_col = 32, 8, 12, 10, 5, 5
    header = _table_row(
        ["Scenario", "Status", "Max Err (m)", "Time (s)", "WP", "Col"],
        [w_name, w_status, w_err, w_time, w_wp, w_col],
    )
    print(f"  {header}")
    print(f"  {'-' * len(header)}")
    for r in suite.results:
        sr = r.sim_result
        max_err = max(sr.position_errors) if sr and sr.position_errors else 0.0
        sim_t = sr.sim_time if sr else 0.0
        wp = sr.waypoints_reached if sr else 0
        col = sr.collisions if sr else 0
        row = _table_row(
            [
                r.scenario_name[:w_name],
                _status_icon(r.passed),
                f"{max_err:.4f}",
                f"{sim_t:.1f}",
                str(wp),
                str(col),
            ],
            [w_name, w_status, w_err, w_time, w_wp, w_col],
        )
        print(f"  {row}")
    print(f"  {'-' * len(header)}")
    print(f"\n  Total: {len(suite.results)}  |  Passed: {suite.total_passed}"
          f"  |  Failed: {suite.total_failed}  |  Pass rate: {_pct(suite.pass_rate)}")


def _print_suite_summary(suite: SuiteResult) -> None:
    print(_subheader("Summary Statistics"))
    stats = suite.summary_stats
    print(_right_align("Total scenarios", str(stats.get("total_scenarios", 0))))
    print(_right_align("Mean wall-clock duration", f"{stats.get('mean_duration', 0):.3f}s"))
    print(_right_align("Mean max position error", f"{stats.get('mean_max_position_error', 0):.4f}m"))
    print(_right_align("Worst-case position error", f"{stats.get('max_position_error', 0):.4f}m"))
    print(_right_align("Overall pass rate", _pct(suite.pass_rate)))


def _print_monte_carlo(mc: MonteCarloResult, scenario_name: str) -> None:
    print(_subheader(f"Monte Carlo Analysis: {scenario_name}"))
    print(_right_align("Total runs", str(mc.num_runs)))
    print(_right_align("Pass rate", _pct(mc.pass_rate)))
    print(_right_align("Mean max position error", f"{mc.mean_position_error:.4f}m"))
    print(_right_align("Std dev position error", f"{mc.std_position_error:.4f}m"))

    if mc.failure_modes:
        print(_subheader("Failure Mode Distribution"))
        total_fails = sum(mc.failure_modes.values())
        for mode, count in sorted(mc.failure_modes.items(), key=lambda x: -x[1]):
            pct = count / max(total_fails, 1) * 100
            bar_len = int(pct / 100 * 30)
            bar = "#" * bar_len + "-" * (30 - bar_len)
            print(f"    {mode:<25} {count:>4} ({pct:5.1f}%)  [{bar}]")
    else:
        print("\n  No failures recorded.")


def _print_coverage(report: CoverageReport) -> None:
    print(_subheader("Coverage Report"))
    print(_right_align("Total scenarios run", str(report.total_scenarios_run)))
    print(_right_align("Unique scenarios", str(report.unique_scenarios_run)))
    print(_right_align("Overall pass rate", _pct(report.overall_pass_rate)))
    print(_right_align("Tag coverage", _pct(report.tag_coverage_pct)))
    print(_right_align("Fault type coverage", _pct(report.fault_coverage_pct)))
    print(_right_align("Requirement coverage", _pct(report.requirement_coverage_pct)))

    if report.scenario_coverage:
        print(_subheader("Scenario Tag Coverage"))
        for tag, cov in sorted(report.scenario_coverage.items()):
            bar_len = int(cov.pass_rate * 20)
            bar = "#" * bar_len + "-" * (20 - bar_len)
            print(f"    {tag:<30} {cov.run_count:>3} runs  {_pct(cov.pass_rate):>7}  [{bar}]")

    if report.fault_coverage:
        print(_subheader("Fault Type Coverage"))
        for ft, cov in sorted(report.fault_coverage.items()):
            bar_len = int(cov.pass_rate * 20)
            bar = "#" * bar_len + "-" * (20 - bar_len)
            print(f"    {ft:<30} {cov.run_count:>3} runs  {_pct(cov.pass_rate):>7}  [{bar}]")

    if report.requirement_coverage:
        print(_subheader("Requirement Coverage"))
        for req_id, req in sorted(report.requirement_coverage.items()):
            status_str = {"covered_pass": "[PASS]", "covered_fail": "[FAIL]", "untested": "[ -- ]"}.get(req.status, "[ ?? ]")
            print(f"    {status_str}  {req_id:<12}  {req.description}")

    if report.gaps:
        print(_subheader("Coverage Gaps"))
        for gap in report.gaps:
            print(f"    ! {gap}")


# ---------------------------------------------------------------------------
# Core command implementations
# ---------------------------------------------------------------------------

def _make_harness(dt: float = 0.05, seed: Optional[int] = None) -> TestHarness:
    return TestHarness(factory=DefaultComponentFactory(seed=seed), dt=dt)


def _build_coverage_tracker() -> CoverageTracker:
    tracker = CoverageTracker()
    all_tags = set()
    all_faults = set()
    for s in ScenarioLibrary.all_scenarios():
        all_tags.update(s.tags)
        for f in s.faults:
            all_faults.add(f"{f.get('type')}:{f.get('target')}")
    tracker.register_tags(sorted(all_tags))
    tracker.register_fault_types(sorted(all_faults))
    tracker.register_requirement("REQ-NAV-001", "Robot shall navigate to all waypoints", ["nominal_navigation"])
    tracker.register_requirement("REQ-GPS-001", "Robot shall maintain localization without GPS", ["gps_denied_navigation"])
    tracker.register_requirement("REQ-OBS-001", "Robot shall avoid all obstacles", ["obstacle_avoidance_stress"])
    tracker.register_requirement("REQ-SAF-001", "Robot shall stop within 2m of sudden obstacle", ["emergency_stop_validation"])
    tracker.register_requirement("REQ-RES-001", "Robot shall tolerate cascading sensor failures", ["multi_fault_resilience"])
    tracker.register_requirement("REQ-SEC-001", "Robot shall reject GPS spoofing attacks", ["adversarial_gps_spoofing"])
    tracker.register_requirement("REQ-DUR-001", "Robot shall handle long-duration IMU drift", ["long_duration_drift"])
    tracker.register_requirement("REQ-PRE-001", "Robot shall navigate narrow corridors", ["narrow_corridor_precision"])
    return tracker


def cmd_list(args: argparse.Namespace) -> None:
    print(_header("Available V&V Scenarios"))
    scenarios = ScenarioLibrary.all_scenarios()
    for i, s in enumerate(scenarios, 1):
        n_faults = len(s.faults)
        n_wp = len(s.waypoints)
        fault_str = f"{n_faults} fault{'s' if n_faults != 1 else ''}"
        print(f"\n  {i:>2}. {s.name}")
        print(f"      {s.description}")
        print(f"      Waypoints: {n_wp}  |  Faults: {fault_str}  |  Duration: {s.max_duration:.0f}s")
        print(f"      Tags: {', '.join(s.tags)}")
    print(f"\n  Total: {len(scenarios)} scenarios")
    print(_hr())


def cmd_run(args: argparse.Namespace) -> None:
    scenario = _get_scenario(args.scenario)
    print(_header(f"Running Scenario: {scenario.name}"))
    print(f"  {scenario.description}")
    print(f"  Waypoints: {len(scenario.waypoints)}  |  Faults: {len(scenario.faults)}  |  Max duration: {scenario.max_duration:.0f}s")
    print(_hr("-"))
    print("  Simulating", end="", flush=True)

    harness = _make_harness(dt=args.dt)
    t0 = time.time()
    result = harness.run_scenario(scenario)
    elapsed = time.time() - t0

    print(f" ... done ({elapsed:.2f}s)")
    _print_test_result(result)
    print(_hr())

    if args.output:
        _save_json(_result_to_dict(result), args.output)


def cmd_suite(args: argparse.Namespace) -> None:
    scenarios = ScenarioLibrary.all_scenarios()
    print(_header("V&V Test Suite Execution"))
    print(f"  Scenarios: {len(scenarios)}")
    print(_hr("-"))

    harness = _make_harness()
    results: List[TestResult] = []
    for i, s in enumerate(scenarios, 1):
        print(f"  {_progress_bar(i, len(scenarios))}  {s.name:<35}", end="", flush=True)
        r = harness.run_scenario(s)
        results.append(r)
        print(f"  {_status_icon(r.passed)}")

    total_passed = sum(1 for r in results if r.passed)
    total_failed = len(results) - total_passed
    pass_rate = total_passed / len(results) if results else 0.0

    durations = [r.duration for r in results]
    errors = [max(r.sim_result.position_errors) if r.sim_result and r.sim_result.position_errors else 0.0 for r in results]

    suite = SuiteResult(
        results=results,
        total_passed=total_passed,
        total_failed=total_failed,
        pass_rate=pass_rate,
        summary_stats={
            "total_scenarios": len(results),
            "mean_duration": float(np.mean(durations)),
            "mean_max_position_error": float(np.mean(errors)),
            "max_position_error": float(np.max(errors)),
        },
    )

    print(_hr("-"))
    _print_suite_table(suite)
    _print_suite_summary(suite)
    print(_hr())

    if args.output:
        _save_json({
            "pass_rate": suite.pass_rate,
            "total_passed": suite.total_passed,
            "total_failed": suite.total_failed,
            "summary_stats": suite.summary_stats,
            "results": [_result_to_dict(r) for r in results],
        }, args.output)


def cmd_monte_carlo(args: argparse.Namespace) -> None:
    scenario = _get_scenario(args.scenario)
    seed = args.seed
    num_runs = args.runs
    print(_header(f"Monte Carlo Analysis: {scenario.name}"))
    print(f"  Runs: {num_runs}  |  Seed: {seed}")
    print(_hr("-"))

    rng = np.random.default_rng(seed)
    harness = _make_harness(seed=seed)
    results: List[TestResult] = []
    failure_modes: Dict[str, int] = {}

    for i in range(1, num_runs + 1):
        if i % max(1, num_runs // 20) == 0 or i == num_runs:
            print(f"\r  {_progress_bar(i, num_runs)}", end="", flush=True)
        run_scenario = copy.deepcopy(scenario)
        run_scenario.name = f"{scenario.name}_mc_{i}"
        # Add random noise severity variation
        for f in run_scenario.faults:
            f["severity"] = float(np.clip(f.get("severity", 0.5) + rng.normal(0, 0.1), 0.01, 1.0))
        r = harness.run_scenario(run_scenario)
        results.append(r)
        if not r.passed and r.sim_result:
            reason = r.sim_result.termination_reason
            failure_modes[reason] = failure_modes.get(reason, 0) + 1

    print()

    total_passed = sum(1 for r in results if r.passed)
    max_errors = [max(r.sim_result.position_errors) if r.sim_result and r.sim_result.position_errors else 0.0 for r in results]
    arr = np.array(max_errors)

    mc = MonteCarloResult(
        num_runs=num_runs,
        pass_rate=total_passed / num_runs,
        mean_position_error=float(np.mean(arr)),
        std_position_error=float(np.std(arr)),
        failure_modes=failure_modes,
        results=results,
    )

    _print_monte_carlo(mc, scenario.name)
    print(_hr())

    if args.output:
        _save_json({
            "scenario": scenario.name,
            "num_runs": mc.num_runs,
            "pass_rate": mc.pass_rate,
            "mean_position_error": mc.mean_position_error,
            "std_position_error": mc.std_position_error,
            "failure_modes": mc.failure_modes,
        }, args.output)


def cmd_stress(args: argparse.Namespace) -> None:
    print(_header("Stress Test: Maximum Fault Density"))
    scenario = ScenarioLibrary.full_stress_test()
    if args.duration:
        scenario.max_duration = args.duration
        scenario.pass_criteria.max_completion_time = args.duration
    print(f"  Duration: {scenario.max_duration:.0f}s  |  Faults: {len(scenario.faults)}")
    print(f"  Obstacles: {len(scenario.world_config.get('obstacles', []))}")
    print(_hr("-"))
    print("  Running stress test", end="", flush=True)

    harness = _make_harness(seed=args.seed)
    result = harness.run_scenario(scenario)
    print(f" ... done")

    _print_test_result(result)

    if result.sim_result:
        sr = result.sim_result
        print(_subheader("Fault Activity Log"))
        if sr.fault_log:
            for entry in sr.fault_log[:20]:
                t = entry.get("time", 0)
                ft = entry.get("type", "?")
                tgt = entry.get("target", "?")
                print(f"    t={t:>7.2f}s  {ft:<25}  target={tgt}")
            if len(sr.fault_log) > 20:
                print(f"    ... and {len(sr.fault_log) - 20} more events")
        else:
            print("    No fault events logged.")

    print(_hr())
    if args.output:
        _save_json(_result_to_dict(result), args.output)


def cmd_coverage(args: argparse.Namespace) -> None:
    print(_header("Coverage Analysis"))
    scenarios = ScenarioLibrary.all_scenarios()
    harness = _make_harness()
    tracker = _build_coverage_tracker()

    print(f"  Running {len(scenarios)} scenarios for coverage tracking...")
    print(_hr("-"))

    for i, s in enumerate(scenarios, 1):
        print(f"  {_progress_bar(i, len(scenarios))}  {s.name:<35}", end="", flush=True)
        r = harness.run_scenario(s)
        fault_types = [f"{f.get('type')}:{f.get('target')}" for f in s.faults]
        tracker.record_with_tags(r, s.tags, fault_types)
        print(f"  {_status_icon(r.passed)}")

    report = tracker.get_coverage_report()
    print(_hr("-"))
    _print_coverage(report)
    print(_hr())


def cmd_report(args: argparse.Namespace) -> None:
    print(_header("V&V Evidence Report Generation"))
    scenarios = ScenarioLibrary.all_scenarios()
    harness = _make_harness()
    tracker = _build_coverage_tracker()
    all_results: List[Tuple[ScenarioDefinition, TestResult]] = []

    print(f"  Executing {len(scenarios)} scenarios...\n")

    for i, s in enumerate(scenarios, 1):
        print(f"  {_progress_bar(i, len(scenarios))}  {s.name:<35}", end="", flush=True)
        r = harness.run_scenario(s)
        fault_types = [f"{f.get('type')}:{f.get('target')}" for f in s.faults]
        tracker.record_with_tags(r, s.tags, fault_types)
        all_results.append((s, r))
        print(f"  {_status_icon(r.passed)}")

    report = tracker.get_coverage_report()

    # Generate text report
    print(f"\n{'=' * _WIDTH}")
    print(f"  ROBOTICS V&V TEST EVIDENCE REPORT")
    print(f"  Generated: {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}")
    print(f"  Framework: robotics_vv v1.0.0")
    print(f"{'=' * _WIDTH}")

    print(f"\n  1. EXECUTIVE SUMMARY")
    print(f"  {'-' * 40}")
    total = len(all_results)
    passed = sum(1 for _, r in all_results if r.passed)
    print(f"     Scenarios executed:  {total}")
    print(f"     Passed:             {passed}")
    print(f"     Failed:             {total - passed}")
    print(f"     Pass rate:          {_pct(passed / total)}")
    print(f"     Tag coverage:       {_pct(report.tag_coverage_pct)}")
    print(f"     Fault coverage:     {_pct(report.fault_coverage_pct)}")
    print(f"     Req. coverage:      {_pct(report.requirement_coverage_pct)}")

    print(f"\n  2. SCENARIO RESULTS")
    print(f"  {'-' * 40}")
    for s, r in all_results:
        sr = r.sim_result
        max_err = max(sr.position_errors) if sr and sr.position_errors else 0.0
        print(f"\n     {_status_icon(r.passed)}  {s.name}")
        print(f"           Description: {s.description[:60]}...")
        print(f"           Sim time: {sr.sim_time:.1f}s  |  Max error: {max_err:.4f}m")
        if sr:
            print(f"           WP: {sr.waypoints_reached}/{len(s.waypoints)}  |  Collisions: {sr.collisions}"
                  f"  |  Safety viol: {sr.safety_violations}")
            print(f"           Termination: {sr.termination_reason}")
        if r.criteria_evaluation:
            fails = [k for k, v in r.criteria_evaluation.items() if not v]
            if fails:
                print(f"           FAILED CRITERIA: {', '.join(fails)}")

    print(f"\n  3. REQUIREMENTS TRACEABILITY")
    print(f"  {'-' * 40}")
    if report.requirement_coverage:
        for req_id, req in sorted(report.requirement_coverage.items()):
            status_str = {"covered_pass": "VERIFIED", "covered_fail": "FAILED", "untested": "UNTESTED"}.get(req.status, "UNKNOWN")
            print(f"     [{status_str:>8}]  {req_id}  --  {req.description}")
            print(f"                  Linked scenarios: {', '.join(req.linked_scenarios)}")

    print(f"\n  4. COVERAGE GAPS")
    print(f"  {'-' * 40}")
    if report.gaps:
        for gap in report.gaps:
            print(f"     ! {gap}")
    else:
        print(f"     No coverage gaps identified.")

    print(f"\n  5. CONCLUSION")
    print(f"  {'-' * 40}")
    if passed == total:
        print(f"     ALL SCENARIOS PASSED. System meets V&V requirements.")
    else:
        print(f"     {total - passed} scenario(s) FAILED. Review required before certification.")

    print(f"\n{'=' * _WIDTH}")
    print(f"  END OF REPORT")
    print(f"{'=' * _WIDTH}\n")


def cmd_demo(args: argparse.Namespace) -> None:
    """Run a quick demonstration showcasing all framework features."""
    print()
    print("  " + "#" * (_WIDTH - 4))
    print("  " + "#" + " " * (_WIDTH - 6) + "#")
    print("  " + "#" + "   ROBOTICS V&V TEST FRAMEWORK".center(_WIDTH - 6) + "#")
    print("  " + "#" + "   Verification & Validation Demo".center(_WIDTH - 6) + "#")
    print("  " + "#" + "   v1.0.0".center(_WIDTH - 6) + "#")
    print("  " + "#" + " " * (_WIDTH - 6) + "#")
    print("  " + "#" * (_WIDTH - 4))

    # --- 1. List scenarios ---
    print(_header("1/6  Scenario Library"))
    scenarios = ScenarioLibrary.all_scenarios()
    for i, s in enumerate(scenarios, 1):
        faults = f"{len(s.faults)} fault{'s' if len(s.faults) != 1 else ''}"
        print(f"    {i:>2}. {s.name:<35}  [{faults}, {len(s.waypoints)} WP, {s.max_duration:.0f}s]")
    print(f"\n    {len(scenarios)} scenarios available")

    # --- 2. Run a quick scenario ---
    print(_header("2/6  Single Scenario Run"))
    quick = ScenarioLibrary.nominal_navigation()
    # Shorten for demo
    quick.max_duration = 30.0
    quick.pass_criteria.max_completion_time = 30.0
    print(f"    Scenario: {quick.name}")
    print(f"    {quick.description}")
    print("    Simulating", end="", flush=True)
    harness = _make_harness(seed=42)
    result = harness.run_scenario(quick)
    print(" ... done")
    _print_test_result(result)

    # --- 3. Mini suite ---
    print(_header("3/6  Mini Test Suite (3 scenarios)"))
    mini_scenarios = [
        ScenarioLibrary.nominal_navigation(),
        ScenarioLibrary.gps_denied_navigation(),
        ScenarioLibrary.emergency_stop_validation(),
    ]
    # Shorten all for demo
    for s in mini_scenarios:
        s.max_duration = min(s.max_duration, 30.0)
        s.pass_criteria.max_completion_time = min(s.pass_criteria.max_completion_time, 30.0)

    harness = _make_harness(seed=42)
    results = []
    for i, s in enumerate(mini_scenarios, 1):
        print(f"    {_progress_bar(i, len(mini_scenarios))}  {s.name:<35}", end="", flush=True)
        r = harness.run_scenario(s)
        results.append(r)
        print(f"  {_status_icon(r.passed)}")

    total_p = sum(1 for r in results if r.passed)
    print(f"\n    Results: {total_p}/{len(results)} passed")

    # --- 4. Monte Carlo (small) ---
    print(_header("4/6  Monte Carlo Analysis (10 runs)"))
    mc_scenario = ScenarioLibrary.gps_denied_navigation()
    mc_scenario.max_duration = 20.0
    mc_scenario.pass_criteria.max_completion_time = 20.0
    rng = np.random.default_rng(42)
    mc_results = []
    mc_failures: Dict[str, int] = {}
    harness = _make_harness(seed=42)
    for i in range(1, 11):
        print(f"\r    {_progress_bar(i, 10)}", end="", flush=True)
        s_copy = copy.deepcopy(mc_scenario)
        s_copy.name = f"mc_{i}"
        for f in s_copy.faults:
            f["severity"] = float(np.clip(f.get("severity", 0.5) + rng.normal(0, 0.15), 0.01, 1.0))
        r = harness.run_scenario(s_copy)
        mc_results.append(r)
        if not r.passed and r.sim_result:
            reason = r.sim_result.termination_reason
            mc_failures[reason] = mc_failures.get(reason, 0) + 1
    print()

    mc_passed = sum(1 for r in mc_results if r.passed)
    mc_errors = [max(r.sim_result.position_errors) if r.sim_result and r.sim_result.position_errors else 0.0 for r in mc_results]
    arr = np.array(mc_errors)
    print(f"\n    Pass rate:    {_pct(mc_passed / 10)}")
    print(f"    Mean error:   {np.mean(arr):.4f}m")
    print(f"    Std error:    {np.std(arr):.4f}m")
    if mc_failures:
        print(f"    Failure modes:")
        for mode, cnt in mc_failures.items():
            print(f"      - {mode}: {cnt}")

    # --- 5. Coverage snapshot ---
    print(_header("5/6  Coverage Snapshot"))
    tracker = _build_coverage_tracker()
    for s, r in zip(mini_scenarios, results):
        ft = [f"{f.get('type')}:{f.get('target')}" for f in s.faults]
        tracker.record_with_tags(r, s.tags, ft)
    cov = tracker.get_coverage_report()
    print(f"    Scenarios run:     {cov.total_scenarios_run}")
    print(f"    Overall pass rate: {_pct(cov.overall_pass_rate)}")
    print(f"    Tag coverage:      {_pct(cov.tag_coverage_pct)}")
    print(f"    Fault coverage:    {_pct(cov.fault_coverage_pct)}")
    print(f"    Req. coverage:     {_pct(cov.requirement_coverage_pct)}")
    if cov.gaps:
        print(f"    Gaps identified:   {len(cov.gaps)}")

    # --- 6. Stress teaser ---
    print(_header("6/6  Stress Test Preview"))
    stress = ScenarioLibrary.full_stress_test()
    print(f"    Scenario:   {stress.name}")
    print(f"    Obstacles:  {len(stress.world_config.get('obstacles', []))}")
    print(f"    Faults:     {len(stress.faults)}")
    print(f"    Duration:   {stress.max_duration:.0f}s")
    print(f"    Weather:    {stress.world_config.get('weather', '?')}")
    print(f"    Terrain:    {stress.world_config.get('terrain', '?')}")
    print(f"    Visibility: {stress.world_config.get('visibility_range', '?')}m")
    print(f"\n    Faults scheduled:")
    for f in stress.faults:
        onset = f.get("onset_time", 0)
        desc = f.get("description", "")
        print(f"      t={onset:>5.0f}s  {desc}")

    # Final banner
    print()
    print("  " + "#" * (_WIDTH - 4))
    print("  " + "#" + " " * (_WIDTH - 6) + "#")
    print("  " + "#" + "   Demo complete.".center(_WIDTH - 6) + "#")
    print("  " + "#" + "   Run 'python3 main.py --help' for full usage.".center(_WIDTH - 6) + "#")
    print("  " + "#" + " " * (_WIDTH - 6) + "#")
    print("  " + "#" * (_WIDTH - 4))
    print()


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="robotics-vv",
        description="Robotics V&V Test Framework -- Verification & Validation for autonomous systems",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python3 main.py demo\n"
            "  python3 main.py list\n"
            "  python3 main.py run --scenario nominal_navigation\n"
            "  python3 main.py suite --output results.json\n"
            "  python3 main.py monte-carlo --scenario gps_denied_navigation --runs 50\n"
            "  python3 main.py stress --duration 120\n"
            "  python3 main.py coverage\n"
            "  python3 main.py report\n"
        ),
    )
    sub = parser.add_subparsers(dest="command", help="Available commands")

    # demo
    sub.add_parser("demo", help="Quick showcase of all framework features")

    # list
    sub.add_parser("list", help="List all available built-in scenarios")

    # run
    p_run = sub.add_parser("run", help="Run a single scenario")
    p_run.add_argument("--scenario", required=True, help="Scenario name from the library")
    p_run.add_argument("--dt", type=float, default=0.05, help="Simulation timestep (default: 0.05)")
    p_run.add_argument("--output", type=str, default=None, help="Path to save JSON results")

    # suite
    p_suite = sub.add_parser("suite", help="Run the full built-in test suite")
    p_suite.add_argument("--output", type=str, default=None, help="Path to save JSON report")

    # monte-carlo
    p_mc = sub.add_parser("monte-carlo", help="Run Monte Carlo analysis on a scenario")
    p_mc.add_argument("--scenario", required=True, help="Scenario name")
    p_mc.add_argument("--runs", type=int, default=100, help="Number of runs (default: 100)")
    p_mc.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    p_mc.add_argument("--output", type=str, default=None, help="Path to save JSON results")

    # stress
    p_stress = sub.add_parser("stress", help="Run stress test with maximum fault density")
    p_stress.add_argument("--duration", type=float, default=None, help="Override max duration (s)")
    p_stress.add_argument("--seed", type=int, default=42, help="Random seed")
    p_stress.add_argument("--output", type=str, default=None, help="Path to save JSON results")

    # coverage
    sub.add_parser("coverage", help="Run full suite and show coverage report")

    # report
    sub.add_parser("report", help="Run full suite and generate text evidence report")

    return parser


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(0)

    commands = {
        "demo": cmd_demo,
        "list": cmd_list,
        "run": cmd_run,
        "suite": cmd_suite,
        "monte-carlo": cmd_monte_carlo,
        "stress": cmd_stress,
        "coverage": cmd_coverage,
        "report": cmd_report,
    }

    fn = commands.get(args.command)
    if fn is None:
        parser.print_help()
        sys.exit(1)

    try:
        fn(args)
    except KeyboardInterrupt:
        print("\n\n  Interrupted by user.")
        sys.exit(130)
    except Exception as exc:
        print(f"\n  ERROR: {exc}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

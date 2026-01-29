"""KPI computation and metrics collection for V&V results."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from robotics_vv.runner.sil import SimulationResult


# ---------------------------------------------------------------------------
# Metrics report
# ---------------------------------------------------------------------------

@dataclass
class PositionMetrics:
    """Position accuracy metrics.

    Attributes:
        rmse: Root mean square of position errors.
        max_error: Maximum observed position error.
        percentile_95: 95th percentile position error.
        mean_error: Mean position error.
    """

    rmse: float = 0.0
    max_error: float = 0.0
    percentile_95: float = 0.0
    mean_error: float = 0.0


@dataclass
class SafetyMetrics:
    """Safety-related metrics.

    Attributes:
        total_collisions: Number of collisions.
        total_safety_violations: Number of safety clearance violations.
        min_obstacle_clearance: Minimum distance to any obstacle (estimated).
        time_to_first_collision: Time of first collision (None if no collision).
    """

    total_collisions: int = 0
    total_safety_violations: int = 0
    min_obstacle_clearance: float = float("inf")
    time_to_first_collision: Optional[float] = None


@dataclass
class PerformanceMetrics:
    """Performance / efficiency metrics.

    Attributes:
        completion_time: Total simulation time.
        path_length: Total path length travelled.
        optimal_path_length: Straight-line sum between waypoints.
        path_efficiency: optimal / actual (1.0 = perfect).
        waypoints_reached: Count of waypoints reached.
        replanning_count: Number of times the planner re-planned.
    """

    completion_time: float = 0.0
    path_length: float = 0.0
    optimal_path_length: float = 0.0
    path_efficiency: float = 0.0
    waypoints_reached: int = 0
    replanning_count: int = 0


@dataclass
class LocalizationMetrics:
    """Localisation quality metrics.

    Attributes:
        nees: Normalised Estimation Error Squared (if available).
        innovation_consistency: Innovation consistency ratio (if available).
        covariance_trace_mean: Mean trace of the state covariance matrix.
        covariance_trace_max: Maximum trace of the state covariance matrix.
    """

    nees: float = 0.0
    innovation_consistency: float = 0.0
    covariance_trace_mean: float = 0.0
    covariance_trace_max: float = 0.0


@dataclass
class MetricsReport:
    """Aggregated metrics report for a simulation run.

    Attributes:
        scenario_name: Name of the scenario.
        position: Position accuracy metrics.
        safety: Safety metrics.
        performance: Performance metrics.
        localization: Localisation quality metrics.
        raw: Raw computed values dictionary for extensibility.
    """

    scenario_name: str = ""
    position: PositionMetrics = field(default_factory=PositionMetrics)
    safety: SafetyMetrics = field(default_factory=SafetyMetrics)
    performance: PerformanceMetrics = field(default_factory=PerformanceMetrics)
    localization: LocalizationMetrics = field(default_factory=LocalizationMetrics)
    raw: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Collector
# ---------------------------------------------------------------------------

class MetricsCollector:
    """Computes comprehensive KPIs from a simulation result.

    Usage:
        collector = MetricsCollector()
        report = collector.compute_all(sim_result)
    """

    def compute_all(self, sim_result: SimulationResult) -> MetricsReport:
        """Compute all metric categories from a simulation result.

        Args:
            sim_result: A completed SimulationResult.

        Returns:
            A MetricsReport with all categories populated.
        """
        return MetricsReport(
            scenario_name=sim_result.scenario_name,
            position=self._compute_position(sim_result),
            safety=self._compute_safety(sim_result),
            performance=self._compute_performance(sim_result),
            localization=self._compute_localization(sim_result),
        )

    # ------------------------------------------------------------------
    # Position accuracy
    # ------------------------------------------------------------------

    def _compute_position(self, sim_result: SimulationResult) -> PositionMetrics:
        """Compute position accuracy metrics."""
        errors = sim_result.position_errors
        if not errors:
            return PositionMetrics()

        arr = np.array(errors, dtype=np.float64)
        return PositionMetrics(
            rmse=float(np.sqrt(np.mean(arr ** 2))),
            max_error=float(np.max(arr)),
            percentile_95=float(np.percentile(arr, 95)),
            mean_error=float(np.mean(arr)),
        )

    # ------------------------------------------------------------------
    # Safety
    # ------------------------------------------------------------------

    def _compute_safety(self, sim_result: SimulationResult) -> SafetyMetrics:
        """Compute safety metrics."""
        first_collision_time: Optional[float] = None
        for ts in sim_result.timestep_logs:
            if ts.collision:
                first_collision_time = ts.time
                break

        # Estimate min obstacle clearance from near-miss data
        # (exact clearance requires world geometry; we approximate via
        # safety violations as a proxy)
        min_clearance = float("inf")
        if sim_result.safety_violations > 0:
            min_clearance = 0.3  # at safety clearance threshold
        elif sim_result.collisions > 0:
            min_clearance = 0.0

        return SafetyMetrics(
            total_collisions=sim_result.collisions,
            total_safety_violations=sim_result.safety_violations,
            min_obstacle_clearance=min_clearance,
            time_to_first_collision=first_collision_time,
        )

    # ------------------------------------------------------------------
    # Performance
    # ------------------------------------------------------------------

    def _compute_performance(self, sim_result: SimulationResult) -> PerformanceMetrics:
        """Compute performance and efficiency metrics."""
        trajectory = sim_result.full_trajectory
        path_length = 0.0
        if len(trajectory) > 1:
            traj = np.array(trajectory, dtype=np.float64)
            diffs = np.diff(traj[:, :2], axis=0)
            path_length = float(np.sum(np.sqrt(np.sum(diffs ** 2, axis=1))))

        # Optimal path length: sum of straight-line distances between
        # consecutive waypoints (from timestep logs we know which waypoints
        # were targeted, but we use the scenario waypoints recorded in the
        # result as a proxy via the trajectory endpoints).
        # We'll just use the trajectory start/end distance as a baseline.
        optimal = 0.0
        if len(trajectory) >= 2:
            start = np.array(trajectory[0][:2])
            end = np.array(trajectory[-1][:2])
            optimal = float(np.linalg.norm(end - start))

        efficiency = optimal / path_length if path_length > 0 else 0.0

        # Count replanning events (heuristic: check planning module outputs)
        replan_count = 0
        planning_outputs = sim_result.module_outputs.get("planning", [])
        for i in range(1, len(planning_outputs)):
            prev_plan = planning_outputs[i - 1].get("planned_path")
            curr_plan = planning_outputs[i].get("planned_path")
            if prev_plan is not None and curr_plan is not None and prev_plan != curr_plan:
                replan_count += 1

        return PerformanceMetrics(
            completion_time=sim_result.sim_time,
            path_length=path_length,
            optimal_path_length=optimal,
            path_efficiency=min(efficiency, 1.0),
            waypoints_reached=sim_result.waypoints_reached,
            replanning_count=replan_count,
        )

    # ------------------------------------------------------------------
    # Localisation
    # ------------------------------------------------------------------

    def _compute_localization(self, sim_result: SimulationResult) -> LocalizationMetrics:
        """Compute localisation quality metrics from module outputs."""
        loc_outputs = sim_result.module_outputs.get("localization", [])
        if not loc_outputs:
            return LocalizationMetrics()

        nees_values: List[float] = []
        innovation_values: List[float] = []
        cov_traces: List[float] = []

        for out in loc_outputs:
            if "nees" in out:
                nees_values.append(float(out["nees"]))
            if "innovation_norm" in out:
                innovation_values.append(float(out["innovation_norm"]))
            if "covariance_trace" in out:
                cov_traces.append(float(out["covariance_trace"]))

        return LocalizationMetrics(
            nees=float(np.mean(nees_values)) if nees_values else 0.0,
            innovation_consistency=float(np.mean(innovation_values)) if innovation_values else 0.0,
            covariance_trace_mean=float(np.mean(cov_traces)) if cov_traces else 0.0,
            covariance_trace_max=float(np.max(cov_traces)) if cov_traces else 0.0,
        )

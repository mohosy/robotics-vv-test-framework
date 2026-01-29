"""Test harness for orchestrating V&V scenario execution."""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from robotics_vv.scenarios.loader import PassCriteria, ScenarioDefinition
from robotics_vv.runner.sil import (
    FaultInjectorInterface,
    ModuleInterface,
    RobotInterface,
    SensorInterface,
    SILRunner,
    SimulationResult,
    WorldInterface,
)


# ---------------------------------------------------------------------------
# Result data classes
# ---------------------------------------------------------------------------

@dataclass
class TestResult:
    """Result of a single scenario test execution.

    Attributes:
        scenario_name: Name of the scenario that was run.
        passed: Overall pass/fail verdict.
        sim_result: The full SimulationResult from the SIL runner.
        criteria_evaluation: Mapping of criterion name to pass/fail.
        duration: Wall-clock duration in seconds.
        timestamp: Unix timestamp of test completion.
    """

    scenario_name: str = ""
    passed: bool = False
    sim_result: Optional[SimulationResult] = None
    criteria_evaluation: Dict[str, bool] = field(default_factory=dict)
    duration: float = 0.0
    timestamp: float = 0.0


@dataclass
class SuiteResult:
    """Aggregated results from running a suite of scenarios.

    Attributes:
        results: List of individual TestResult objects.
        total_passed: Count of passed tests.
        total_failed: Count of failed tests.
        pass_rate: Fraction of tests that passed.
        summary_stats: Additional summary statistics.
    """

    results: List[TestResult] = field(default_factory=list)
    total_passed: int = 0
    total_failed: int = 0
    pass_rate: float = 0.0
    summary_stats: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MonteCarloResult:
    """Results from a Monte Carlo analysis of a single scenario.

    Attributes:
        num_runs: Total number of runs performed.
        pass_rate: Fraction of runs that passed.
        mean_position_error: Mean of maximum position errors across runs.
        std_position_error: Standard deviation of maximum position errors.
        failure_modes: Mapping of termination reason to occurrence count.
        results: Full list of individual TestResult objects.
    """

    num_runs: int = 0
    pass_rate: float = 0.0
    mean_position_error: float = 0.0
    std_position_error: float = 0.0
    failure_modes: Dict[str, int] = field(default_factory=dict)
    results: List[TestResult] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Factory type for constructing simulation components from a scenario
# ---------------------------------------------------------------------------

class ComponentFactory:
    """Builds simulation components from a ScenarioDefinition.

    Users should subclass this or provide an instance that constructs
    the concrete Robot, World, Sensors, Modules, and FaultInjector
    appropriate for their system.
    """

    def build_robot(self, scenario: ScenarioDefinition) -> RobotInterface:
        """Construct a robot model positioned at the first waypoint."""
        raise NotImplementedError

    def build_world(self, scenario: ScenarioDefinition) -> WorldInterface:
        """Construct the simulated world from the scenario's world_config."""
        raise NotImplementedError

    def build_sensors(self, scenario: ScenarioDefinition) -> List[SensorInterface]:
        """Construct the sensor suite."""
        raise NotImplementedError

    def build_modules(self, scenario: ScenarioDefinition) -> Dict[str, ModuleInterface]:
        """Construct perception, localisation, planning, and control modules."""
        raise NotImplementedError

    def build_fault_injector(self, scenario: ScenarioDefinition) -> FaultInjectorInterface:
        """Construct the fault injection engine from the scenario's fault list."""
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Test Harness
# ---------------------------------------------------------------------------

class TestHarness:
    """Orchestrates V&V test execution.

    Provides methods to run individual scenarios, full suites, and
    Monte Carlo analyses.

    Args:
        factory: A ComponentFactory used to build simulation components.
        dt: Simulation timestep (default 0.05 s).
    """

    def __init__(self, factory: ComponentFactory, dt: float = 0.05) -> None:
        self.factory = factory
        self.dt = dt

    # ------------------------------------------------------------------
    # Criteria evaluation
    # ------------------------------------------------------------------

    @staticmethod
    def _evaluate_criteria(
        sim_result: SimulationResult,
        criteria: PassCriteria,
    ) -> Dict[str, bool]:
        """Evaluate each pass criterion individually.

        Returns:
            Dictionary mapping criterion name to True (met) / False (failed).
        """
        max_err = max(sim_result.position_errors) if sim_result.position_errors else 0.0
        evaluation: Dict[str, bool] = {
            "max_position_error": max_err <= criteria.max_position_error,
            "max_completion_time": sim_result.sim_time <= criteria.max_completion_time,
            "min_waypoints_reached": sim_result.waypoints_reached >= criteria.min_waypoints_reached,
            "max_collisions": sim_result.collisions <= criteria.max_collisions,
            "max_safety_violations": sim_result.safety_violations <= criteria.max_safety_violations,
        }

        for i, check in enumerate(criteria.custom_checks):
            try:
                evaluation[f"custom_check_{i}"] = check(sim_result)
            except Exception:
                evaluation[f"custom_check_{i}"] = False

        return evaluation

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run_scenario(self, scenario_def: ScenarioDefinition) -> TestResult:
        """Set up all components from a scenario definition and run SIL.

        Args:
            scenario_def: Complete scenario definition.

        Returns:
            A TestResult containing the verdict and all details.
        """
        robot = self.factory.build_robot(scenario_def)
        world = self.factory.build_world(scenario_def)
        sensors = self.factory.build_sensors(scenario_def)
        modules = self.factory.build_modules(scenario_def)
        fault_injector = self.factory.build_fault_injector(scenario_def)

        runner = SILRunner(
            scenario=scenario_def,
            robot=robot,
            world=world,
            sensors=sensors,
            modules=modules,
            fault_injector=fault_injector,
        )

        wall_start = time.time()
        sim_result = runner.run(dt=self.dt)
        wall_end = time.time()

        criteria_eval = self._evaluate_criteria(sim_result, scenario_def.pass_criteria)
        passed = all(criteria_eval.values())
        sim_result.passed = passed

        return TestResult(
            scenario_name=scenario_def.name,
            passed=passed,
            sim_result=sim_result,
            criteria_evaluation=criteria_eval,
            duration=wall_end - wall_start,
            timestamp=wall_end,
        )

    def run_suite(self, scenarios: List[ScenarioDefinition]) -> SuiteResult:
        """Run a list of scenarios and aggregate the results.

        Args:
            scenarios: List of scenario definitions.

        Returns:
            A SuiteResult with aggregated statistics.
        """
        results: List[TestResult] = []
        for scenario in scenarios:
            result = self.run_scenario(scenario)
            results.append(result)

        total_passed = sum(1 for r in results if r.passed)
        total_failed = len(results) - total_passed
        pass_rate = total_passed / len(results) if results else 0.0

        # Summary statistics
        durations = [r.duration for r in results]
        errors: List[float] = []
        for r in results:
            if r.sim_result and r.sim_result.position_errors:
                errors.append(max(r.sim_result.position_errors))

        summary_stats: Dict[str, Any] = {
            "total_scenarios": len(results),
            "mean_duration": float(np.mean(durations)) if durations else 0.0,
            "mean_max_position_error": float(np.mean(errors)) if errors else 0.0,
            "max_position_error": float(np.max(errors)) if errors else 0.0,
        }

        return SuiteResult(
            results=results,
            total_passed=total_passed,
            total_failed=total_failed,
            pass_rate=pass_rate,
            summary_stats=summary_stats,
        )

    def run_monte_carlo(
        self,
        scenario: ScenarioDefinition,
        num_runs: int = 100,
        fault_schedules: Optional[List[List[Dict[str, Any]]]] = None,
    ) -> MonteCarloResult:
        """Run the same scenario multiple times with varying fault schedules.

        Args:
            scenario: Base scenario definition.
            num_runs: Number of runs to perform.
            fault_schedules: Optional list of fault lists, one per run.
                If None, the scenario's default faults are used for every run.

        Returns:
            A MonteCarloResult with statistical aggregations.
        """
        results: List[TestResult] = []
        failure_modes: Dict[str, int] = {}

        for i in range(num_runs):
            run_scenario = copy.deepcopy(scenario)
            run_scenario.name = f"{scenario.name}_mc_{i}"

            if fault_schedules is not None and i < len(fault_schedules):
                run_scenario.faults = fault_schedules[i]

            result = self.run_scenario(run_scenario)
            results.append(result)

            if not result.passed and result.sim_result:
                reason = result.sim_result.termination_reason
                failure_modes[reason] = failure_modes.get(reason, 0) + 1

        total_passed = sum(1 for r in results if r.passed)
        pass_rate = total_passed / num_runs if num_runs > 0 else 0.0

        max_errors: List[float] = []
        for r in results:
            if r.sim_result and r.sim_result.position_errors:
                max_errors.append(max(r.sim_result.position_errors))
            else:
                max_errors.append(0.0)

        arr = np.array(max_errors)

        return MonteCarloResult(
            num_runs=num_runs,
            pass_rate=pass_rate,
            mean_position_error=float(np.mean(arr)),
            std_position_error=float(np.std(arr)),
            failure_modes=failure_modes,
            results=results,
        )

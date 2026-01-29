"""Coverage tracking for V&V test campaigns."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from robotics_vv.runner.harness import TestResult


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class ScenarioCoverage:
    """Coverage metrics for scenario tags / categories.

    Attributes:
        tag: The scenario tag or category.
        run_count: Number of times scenarios with this tag have been run.
        pass_count: Number of passes.
        fail_count: Number of failures.
        pass_rate: Fraction of runs that passed.
    """

    tag: str = ""
    run_count: int = 0
    pass_count: int = 0
    fail_count: int = 0
    pass_rate: float = 0.0


@dataclass
class FaultCoverage:
    """Coverage metrics for a specific fault type.

    Attributes:
        fault_type: Fault type identifier (e.g. 'sensor_denial:gps').
        run_count: Number of runs that included this fault.
        pass_count: Passes with this fault active.
        fail_count: Failures with this fault active.
        pass_rate: Pass rate when this fault is active.
    """

    fault_type: str = ""
    run_count: int = 0
    pass_count: int = 0
    fail_count: int = 0
    pass_rate: float = 0.0


@dataclass
class RequirementCoverage:
    """Maps a requirement to the scenarios that test it.

    Attributes:
        requirement_id: Identifier for the requirement.
        description: Human-readable description.
        linked_scenarios: Scenario names linked to this requirement.
        run_count: Number of runs covering this requirement.
        pass_count: Passes for this requirement.
        fail_count: Failures for this requirement.
        status: 'covered_pass', 'covered_fail', or 'untested'.
    """

    requirement_id: str = ""
    description: str = ""
    linked_scenarios: List[str] = field(default_factory=list)
    run_count: int = 0
    pass_count: int = 0
    fail_count: int = 0
    status: str = "untested"


@dataclass
class CoverageReport:
    """Full coverage summary for a V&V campaign.

    Attributes:
        total_scenarios_run: Total number of scenario executions.
        unique_scenarios_run: Number of distinct scenario names run.
        scenario_coverage: Per-tag coverage data.
        fault_coverage: Per-fault-type coverage data.
        requirement_coverage: Per-requirement coverage data.
        overall_pass_rate: Global pass rate.
        tag_coverage_pct: Fraction of registered tags that have been tested.
        fault_coverage_pct: Fraction of registered fault types tested.
        requirement_coverage_pct: Fraction of requirements with at least one run.
        gaps: List of identified coverage gaps.
    """

    total_scenarios_run: int = 0
    unique_scenarios_run: int = 0
    scenario_coverage: Dict[str, ScenarioCoverage] = field(default_factory=dict)
    fault_coverage: Dict[str, FaultCoverage] = field(default_factory=dict)
    requirement_coverage: Dict[str, RequirementCoverage] = field(default_factory=dict)
    overall_pass_rate: float = 0.0
    tag_coverage_pct: float = 0.0
    fault_coverage_pct: float = 0.0
    requirement_coverage_pct: float = 0.0
    gaps: List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Tracker
# ---------------------------------------------------------------------------

class CoverageTracker:
    """Tracks scenario, fault, and requirement coverage across a test campaign.

    Usage:
        tracker = CoverageTracker()
        tracker.register_tags(["navigation", "safety", ...])
        tracker.register_fault_types(["sensor_denial:gps", ...])
        tracker.register_requirement("REQ-001", "Robot shall stop within 2m", ["emergency_stop_validation"])
        tracker.record(test_result)
        report = tracker.get_coverage_report()
    """

    def __init__(self) -> None:
        self._results: List[TestResult] = []
        self._scenario_names: Set[str] = set()

        # Registered tags and fault types (the full universe we want covered)
        self._registered_tags: Set[str] = set()
        self._registered_fault_types: Set[str] = set()

        # Tag -> counts
        self._tag_runs: Dict[str, int] = {}
        self._tag_passes: Dict[str, int] = {}

        # Fault type -> counts
        self._fault_runs: Dict[str, int] = {}
        self._fault_passes: Dict[str, int] = {}

        # Requirements
        self._requirements: Dict[str, RequirementCoverage] = {}

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def register_tags(self, tags: List[str]) -> None:
        """Register tags that should be covered by the test campaign."""
        self._registered_tags.update(tags)

    def register_fault_types(self, fault_types: List[str]) -> None:
        """Register fault type identifiers expected to be covered."""
        self._registered_fault_types.update(fault_types)

    def register_requirement(
        self,
        requirement_id: str,
        description: str,
        linked_scenarios: List[str],
    ) -> None:
        """Register a requirement and link it to scenario names."""
        self._requirements[requirement_id] = RequirementCoverage(
            requirement_id=requirement_id,
            description=description,
            linked_scenarios=linked_scenarios,
        )

    # ------------------------------------------------------------------
    # Recording
    # ------------------------------------------------------------------

    def record(self, result: TestResult) -> None:
        """Record a test result and update all coverage counters."""
        self._results.append(result)
        self._scenario_names.add(result.scenario_name)

        # Extract tags from the sim_result's scenario (if available)
        tags: List[str] = []
        if result.sim_result:
            # Tags may have been stored; we also derive from scenario name
            tags = []  # Will be populated via record_with_tags if needed

        self._update_from_result(result, tags)

    def record_with_tags(
        self,
        result: TestResult,
        tags: List[str],
        fault_types: Optional[List[str]] = None,
    ) -> None:
        """Record a result with explicit tag and fault type information.

        Args:
            result: The test result.
            tags: Scenario tags.
            fault_types: Fault type identifiers active during the run.
        """
        self._results.append(result)
        self._scenario_names.add(result.scenario_name)
        self._update_from_result(result, tags, fault_types)

    def _update_from_result(
        self,
        result: TestResult,
        tags: List[str],
        fault_types: Optional[List[str]] = None,
    ) -> None:
        """Internal: update counters from a result."""
        passed = result.passed

        for tag in tags:
            self._registered_tags.add(tag)
            self._tag_runs[tag] = self._tag_runs.get(tag, 0) + 1
            if passed:
                self._tag_passes[tag] = self._tag_passes.get(tag, 0) + 1

        if fault_types:
            for ft in fault_types:
                self._registered_fault_types.add(ft)
                self._fault_runs[ft] = self._fault_runs.get(ft, 0) + 1
                if passed:
                    self._fault_passes[ft] = self._fault_passes.get(ft, 0) + 1

        # Update requirement coverage
        for req_id, req in self._requirements.items():
            if result.scenario_name in req.linked_scenarios:
                req.run_count += 1
                if passed:
                    req.pass_count += 1
                else:
                    req.fail_count += 1
                req.status = "covered_pass" if req.pass_count > 0 and req.fail_count == 0 else "covered_fail"

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------

    def get_coverage_report(self) -> CoverageReport:
        """Generate a full coverage report from all recorded results.

        Returns:
            A CoverageReport with all metrics computed.
        """
        total = len(self._results)
        total_passed = sum(1 for r in self._results if r.passed)

        # Scenario coverage per tag
        scenario_cov: Dict[str, ScenarioCoverage] = {}
        for tag in self._registered_tags:
            runs = self._tag_runs.get(tag, 0)
            passes = self._tag_passes.get(tag, 0)
            fails = runs - passes
            scenario_cov[tag] = ScenarioCoverage(
                tag=tag,
                run_count=runs,
                pass_count=passes,
                fail_count=fails,
                pass_rate=passes / runs if runs > 0 else 0.0,
            )

        # Fault coverage
        fault_cov: Dict[str, FaultCoverage] = {}
        for ft in self._registered_fault_types:
            runs = self._fault_runs.get(ft, 0)
            passes = self._fault_passes.get(ft, 0)
            fails = runs - passes
            fault_cov[ft] = FaultCoverage(
                fault_type=ft,
                run_count=runs,
                pass_count=passes,
                fail_count=fails,
                pass_rate=passes / runs if runs > 0 else 0.0,
            )

        # Requirement coverage
        req_cov: Dict[str, RequirementCoverage] = {}
        reqs_covered = 0
        for req_id, req in self._requirements.items():
            req_cov[req_id] = req
            if req.run_count > 0:
                reqs_covered += 1

        tested_tags = sum(1 for t in self._registered_tags if self._tag_runs.get(t, 0) > 0)
        tested_faults = sum(1 for f in self._registered_fault_types if self._fault_runs.get(f, 0) > 0)

        gaps = self.get_gaps()

        return CoverageReport(
            total_scenarios_run=total,
            unique_scenarios_run=len(self._scenario_names),
            scenario_coverage=scenario_cov,
            fault_coverage=fault_cov,
            requirement_coverage=req_cov,
            overall_pass_rate=total_passed / total if total > 0 else 0.0,
            tag_coverage_pct=tested_tags / len(self._registered_tags) if self._registered_tags else 0.0,
            fault_coverage_pct=tested_faults / len(self._registered_fault_types) if self._registered_fault_types else 0.0,
            requirement_coverage_pct=reqs_covered / len(self._requirements) if self._requirements else 0.0,
            gaps=gaps,
        )

    def get_gaps(self) -> List[str]:
        """Identify untested areas in the coverage matrix.

        Returns:
            List of human-readable gap descriptions.
        """
        gaps: List[str] = []

        for tag in sorted(self._registered_tags):
            if self._tag_runs.get(tag, 0) == 0:
                gaps.append(f"Tag '{tag}' has no test runs.")

        for ft in sorted(self._registered_fault_types):
            if self._fault_runs.get(ft, 0) == 0:
                gaps.append(f"Fault type '{ft}' has not been tested.")

        for req_id, req in self._requirements.items():
            if req.run_count == 0:
                gaps.append(f"Requirement '{req_id}' ({req.description}) is untested.")

        return gaps

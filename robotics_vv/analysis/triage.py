"""Automated failure triage and root cause analysis."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from robotics_vv.runner.sil import SimulationResult


# ---------------------------------------------------------------------------
# Known failure patterns
# ---------------------------------------------------------------------------

_KNOWN_PATTERNS: List[Dict[str, Any]] = [
    {
        "id": "GPS_DENIAL_DRIFT",
        "description": "GPS denial combined with long duration causes IMU drift accumulation.",
        "fault_signature": {"sensor_denial:gps"},
        "conditions": lambda r: r.sim_time > 120.0,
        "recommendation": "Improve dead-reckoning or add loop-closure capability.",
    },
    {
        "id": "MULTI_SENSOR_BLINDNESS",
        "description": "Multiple sensor denials leave the robot with insufficient observability.",
        "fault_signature": {"sensor_denial:gps", "sensor_denial:camera"},
        "conditions": lambda r: True,
        "recommendation": "Add redundant sensing modality or safe-stop fallback.",
    },
    {
        "id": "ACTUATOR_DRIFT",
        "description": "Actuator degradation causes asymmetric motion and trajectory drift.",
        "fault_signature": {"actuator_degradation:left_motor"},
        "conditions": lambda r: True,
        "recommendation": "Implement actuator health monitoring and compensating control.",
    },
    {
        "id": "OBSTACLE_OVERLOAD",
        "description": "Dense obstacle field overwhelms planning/avoidance.",
        "fault_signature": set(),
        "conditions": lambda r: r.collisions > 0,
        "recommendation": "Increase planner horizon or switch to reactive avoidance.",
    },
    {
        "id": "GPS_SPOOFING_UNDETECTED",
        "description": "GPS spoofing was not detected, causing large localisation error.",
        "fault_signature": {"sensor_spoofing:gps"},
        "conditions": lambda r: True,
        "recommendation": "Implement innovation-based GPS spoof detection.",
    },
]


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class TimelineEvent:
    """A single event in the failure timeline.

    Attributes:
        time: Simulation time of the event.
        event_type: Category (fault_onset, collision, safety_violation,
            module_anomaly, waypoint_miss).
        description: Human-readable description.
        data: Additional structured data.
    """

    time: float
    event_type: str
    description: str
    data: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TriageReport:
    """Result of automated failure triage.

    Attributes:
        root_cause: Identified primary root cause.
        contributing_factors: Additional factors that contributed.
        failure_timeline: Chronological list of events leading to failure.
        severity: Severity rating ('low', 'medium', 'high', 'critical').
        recommendation: Suggested corrective action.
        matched_patterns: IDs of known failure patterns that matched.
    """

    root_cause: str = "unknown"
    contributing_factors: List[str] = field(default_factory=list)
    failure_timeline: List[TimelineEvent] = field(default_factory=list)
    severity: str = "medium"
    recommendation: str = ""
    matched_patterns: List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Triage engine
# ---------------------------------------------------------------------------

class FailureTriage:
    """Automated failure analysis for simulation results.

    Analyses a failed simulation run to identify root causes, build an
    event timeline, match against known failure patterns, and produce
    actionable recommendations.
    """

    def __init__(self, known_patterns: Optional[List[Dict[str, Any]]] = None) -> None:
        """Initialise with an optional custom pattern database.

        Args:
            known_patterns: List of pattern dicts. Falls back to built-in
                patterns if not provided.
        """
        self._patterns = known_patterns if known_patterns is not None else _KNOWN_PATTERNS

    def analyze(self, sim_result: SimulationResult) -> TriageReport:
        """Analyse a simulation result and produce a triage report.

        Args:
            sim_result: The SimulationResult to analyse.

        Returns:
            A TriageReport with root cause, timeline, and recommendations.
        """
        timeline = self._build_timeline(sim_result)
        root_cause, factors = self._identify_root_cause(sim_result, timeline)
        matched = self._match_patterns(sim_result)
        severity = self._assess_severity(sim_result)

        recommendations: List[str] = []
        for pattern in self._patterns:
            if pattern["id"] in matched:
                recommendations.append(pattern["recommendation"])

        if not recommendations:
            recommendations.append(
                "Review the failure timeline and consider adding targeted test coverage."
            )

        return TriageReport(
            root_cause=root_cause,
            contributing_factors=factors,
            failure_timeline=timeline,
            severity=severity,
            recommendation=" | ".join(recommendations),
            matched_patterns=matched,
        )

    # ------------------------------------------------------------------
    # Internal analysis methods
    # ------------------------------------------------------------------

    def _build_timeline(self, sim_result: SimulationResult) -> List[TimelineEvent]:
        """Reconstruct a chronological event timeline from simulation logs."""
        events: List[TimelineEvent] = []

        # Fault onsets
        for fault_entry in sim_result.fault_log:
            events.append(TimelineEvent(
                time=fault_entry.get("time", 0.0),
                event_type="fault_onset",
                description=(
                    f"{fault_entry.get('type', '?')} on {fault_entry.get('target', '?')} "
                    f"(severity={fault_entry.get('severity', '?')})"
                ),
                data=fault_entry,
            ))

        # Collisions and safety violations from timestep logs
        for ts in sim_result.timestep_logs:
            if ts.collision:
                events.append(TimelineEvent(
                    time=ts.time,
                    event_type="collision",
                    description=f"Collision detected at pose {ts.pose}",
                ))
            if ts.safety_violation:
                events.append(TimelineEvent(
                    time=ts.time,
                    event_type="safety_violation",
                    description=f"Safety clearance violation at pose {ts.pose}",
                ))
            if ts.waypoint_reached is not None:
                events.append(TimelineEvent(
                    time=ts.time,
                    event_type="waypoint_reached",
                    description=f"Reached waypoint {ts.waypoint_reached}",
                ))

        # Termination
        events.append(TimelineEvent(
            time=sim_result.sim_time,
            event_type="termination",
            description=f"Simulation terminated: {sim_result.termination_reason}",
        ))

        events.sort(key=lambda e: e.time)
        return events

    def _identify_root_cause(
        self,
        sim_result: SimulationResult,
        timeline: List[TimelineEvent],
    ) -> Tuple[str, List[str]]:
        """Identify the primary root cause and contributing factors."""
        factors: List[str] = []
        root_cause = "unknown"

        # Check termination reason
        reason = sim_result.termination_reason
        if reason == "critical_collision":
            root_cause = "Excessive collisions"
        elif reason == "critical_safety":
            root_cause = "Excessive safety violations"
        elif reason == "max_duration":
            root_cause = "Failed to reach goal within time limit"
        elif reason == "goal_reached" and not sim_result.passed:
            # Goal reached but criteria failed
            if sim_result.position_errors:
                max_err = max(sim_result.position_errors)
                root_cause = f"Position error too high (max={max_err:.3f}m)"
            else:
                root_cause = "Pass criteria not met despite goal reached"

        # Identify contributing faults
        fault_onsets = [e for e in timeline if e.event_type == "fault_onset"]
        first_bad_event = None
        for e in timeline:
            if e.event_type in ("collision", "safety_violation"):
                first_bad_event = e
                break

        if first_bad_event and fault_onsets:
            preceding_faults = [f for f in fault_onsets if f.time <= first_bad_event.time]
            if preceding_faults:
                for pf in preceding_faults:
                    factors.append(f"Fault: {pf.description}")
                if root_cause == "unknown":
                    root_cause = f"Fault-induced failure: {preceding_faults[-1].description}"

        if sim_result.collisions > 0:
            factors.append(f"Total collisions: {sim_result.collisions}")
        if sim_result.safety_violations > 0:
            factors.append(f"Total safety violations: {sim_result.safety_violations}")

        return root_cause, factors

    def _match_patterns(self, sim_result: SimulationResult) -> List[str]:
        """Match the simulation result against known failure patterns."""
        # Build set of active fault signatures
        active_sigs: set = set()
        for fault_entry in sim_result.fault_log:
            sig = f"{fault_entry.get('type', '')}:{fault_entry.get('target', '')}"
            active_sigs.add(sig)

        matched: List[str] = []
        for pattern in self._patterns:
            sig_required = pattern.get("fault_signature", set())
            if sig_required and not sig_required.issubset(active_sigs):
                continue
            cond = pattern.get("conditions", lambda r: True)
            try:
                if cond(sim_result):
                    matched.append(pattern["id"])
            except Exception:
                pass

        return matched

    def _assess_severity(self, sim_result: SimulationResult) -> str:
        """Assess the severity of the failure."""
        if sim_result.collisions > 3:
            return "critical"
        if sim_result.collisions > 0:
            return "high"
        if sim_result.safety_violations > 3:
            return "high"
        if sim_result.safety_violations > 0:
            return "medium"
        if sim_result.termination_reason == "max_duration":
            return "medium"
        if not sim_result.passed:
            return "low"
        return "low"

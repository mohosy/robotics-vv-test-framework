"""Fault scheduling utilities for automated and randomised V&V test runs.

Provides :class:`FaultScheduler` which can produce deterministic, randomised,
stress-test, progressive, and Monte-Carlo fault schedules that feed directly
into :class:`~robotics_vv.faults.injector.FaultInjector`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from robotics_vv.faults.injector import (
    FaultDefinition,
    FaultEffect,
    FaultSeverity,
)

# All injectable effects (used when generating random faults).
_ALL_EFFECTS: List[FaultEffect] = list(FaultEffect)

# Sensor names to randomly target.
_SENSOR_POOL: List[str] = [
    "gps",
    "imu",
    "camera_front",
    "camera_rear",
    "lidar",
    "radar",
    "encoder_left",
    "encoder_right",
    "steering",
    "throttle",
    "perception",
    "network",
]

# Default severity distribution (weights, not probabilities).
_DEFAULT_SEVERITY_DIST: Dict[FaultSeverity, float] = {
    FaultSeverity.MINOR: 0.3,
    FaultSeverity.MODERATE: 0.35,
    FaultSeverity.SEVERE: 0.25,
    FaultSeverity.CRITICAL: 0.1,
}


def _pick_severity(
    rng: np.random.Generator,
    distribution: Dict[FaultSeverity, float],
) -> FaultSeverity:
    """Sample a severity level according to the provided distribution."""
    severities = list(distribution.keys())
    weights = np.array(list(distribution.values()), dtype=np.float64)
    weights /= weights.sum()
    idx = rng.choice(len(severities), p=weights)
    return severities[idx]


def _random_parameters(
    rng: np.random.Generator, effect: FaultEffect
) -> Dict[str, Any]:
    """Generate sensible random parameters for a given effect."""
    if effect == FaultEffect.SENSOR_NOISE_INCREASE:
        return {"noise_multiplier": float(rng.uniform(1.5, 5.0))}
    if effect == FaultEffect.SENSOR_BIAS:
        return {"bias": float(rng.uniform(-2.0, 2.0))}
    if effect == FaultEffect.GPS_SPOOF:
        return {"spoof_offset": rng.uniform(-100, 100, size=3).tolist()}
    if effect == FaultEffect.TIME_SKEW:
        return {"skew_seconds": float(rng.uniform(0.005, 0.1))}
    if effect == FaultEffect.ACTUATOR_DEGRADATION:
        return {"degradation_factor": float(rng.uniform(0.2, 0.8))}
    if effect == FaultEffect.COMMUNICATION_DELAY:
        return {"delay_ms": float(rng.uniform(50, 500))}
    if effect == FaultEffect.PERCEPTION_FALSE_POSITIVE:
        return {"num_false_positives": int(rng.integers(1, 10))}
    if effect == FaultEffect.PERCEPTION_BLIND_SPOT:
        x, y = float(rng.uniform(0, 0.5)), float(rng.uniform(0, 0.5))
        w, h = float(rng.uniform(0.1, 0.5)), float(rng.uniform(0.1, 0.5))
        return {"blind_region": [x, y, w, h]}
    if effect == FaultEffect.IMU_DRIFT_SPIKE:
        return {"drift_vector": rng.uniform(-0.1, 0.1, size=3).tolist()}
    if effect == FaultEffect.LIDAR_OCCLUSION:
        return {"occlusion_ratio": float(rng.uniform(0.1, 0.6))}
    if effect == FaultEffect.ENCODER_SCALE_ERROR:
        return {"scale_error": float(rng.uniform(0.9, 1.15))}
    return {}


def _pick_sensor(rng: np.random.Generator, effect: FaultEffect) -> str:
    """Choose a contextually appropriate sensor for the given effect."""
    mapping: Dict[FaultEffect, List[str]] = {
        FaultEffect.GPS_DENIAL: ["gps"],
        FaultEffect.GPS_SPOOF: ["gps"],
        FaultEffect.IMU_DRIFT_SPIKE: ["imu"],
        FaultEffect.CAMERA_BLACKOUT: ["camera_front", "camera_rear"],
        FaultEffect.LIDAR_OCCLUSION: ["lidar"],
        FaultEffect.ENCODER_SCALE_ERROR: ["encoder_left", "encoder_right"],
        FaultEffect.ACTUATOR_DEGRADATION: ["steering", "throttle"],
        FaultEffect.ACTUATOR_STUCK: ["steering", "throttle"],
        FaultEffect.COMMUNICATION_DELAY: ["network"],
        FaultEffect.PERCEPTION_FALSE_POSITIVE: ["perception"],
        FaultEffect.PERCEPTION_BLIND_SPOT: ["perception"],
    }
    pool = mapping.get(effect, _SENSOR_POOL)
    return str(rng.choice(pool))


@dataclass
class Schedule:
    """An ordered collection of :class:`FaultDefinition` instances.

    Attributes:
        faults: The list of fault definitions in this schedule.
        seed: The numpy random seed used to generate this schedule (``None``
            for hand-crafted schedules).
    """

    faults: List[FaultDefinition] = field(default_factory=list)
    seed: Optional[int] = None

    def __len__(self) -> int:
        return len(self.faults)

    def __iter__(self):  # type: ignore[override]
        return iter(self.faults)


class FaultScheduler:
    """Generator of fault schedules for V&V simulation runs.

    All randomised methods accept an optional *seed* for reproducibility.
    """

    # ------------------------------------------------------------------
    # Random schedule
    # ------------------------------------------------------------------

    @staticmethod
    def random_schedule(
        duration: float,
        num_faults: int,
        severity_distribution: Optional[Dict[FaultSeverity, float]] = None,
        seed: Optional[int] = None,
    ) -> Schedule:
        """Generate a schedule with *num_faults* randomly placed faults.

        Parameters:
            duration: Total simulation duration in seconds.
            num_faults: Number of faults to generate.
            severity_distribution: Mapping of :class:`FaultSeverity` to
                relative weight.  Defaults to a balanced distribution.
            seed: Numpy random seed for reproducibility.

        Returns:
            A :class:`Schedule` containing the generated faults.
        """
        rng = np.random.default_rng(seed)
        dist = severity_distribution or _DEFAULT_SEVERITY_DIST
        faults: List[FaultDefinition] = []

        for _ in range(num_faults):
            effect = rng.choice(_ALL_EFFECTS)  # type: ignore[arg-type]
            severity = _pick_severity(rng, dist)
            start = float(rng.uniform(0, max(duration * 0.9, 0.1)))
            fault_dur = float(rng.uniform(0.5, min(duration * 0.3, 30.0)))
            probability = float(rng.uniform(0.5, 1.0))
            sensor = _pick_sensor(rng, effect)
            params = _random_parameters(rng, effect)

            faults.append(FaultDefinition(
                effect=effect,
                severity=severity,
                target_sensor=sensor,
                parameters=params,
                start_time=start,
                duration=fault_dur,
                probability=probability,
            ))

        faults.sort(key=lambda f: f.start_time)
        return Schedule(faults=faults, seed=seed)

    # ------------------------------------------------------------------
    # Stress test
    # ------------------------------------------------------------------

    @staticmethod
    def stress_test_schedule(
        duration: float,
        seed: Optional[int] = None,
    ) -> Schedule:
        """Generate a maximum-density fault schedule for stress testing.

        Every effect type is injected at CRITICAL severity with overlapping
        windows to maximise system load.

        Parameters:
            duration: Total simulation duration in seconds.
            seed: Numpy random seed for reproducibility.

        Returns:
            A :class:`Schedule` of high-density faults.
        """
        rng = np.random.default_rng(seed)
        faults: List[FaultDefinition] = []
        num_per_effect = max(1, int(duration / 5))

        for effect in _ALL_EFFECTS:
            for i in range(num_per_effect):
                start = float(rng.uniform(0, max(duration * 0.8, 0.1)))
                fault_dur = float(rng.uniform(1.0, min(duration * 0.5, 15.0)))
                sensor = _pick_sensor(rng, effect)
                params = _random_parameters(rng, effect)
                faults.append(FaultDefinition(
                    effect=effect,
                    severity=FaultSeverity.CRITICAL,
                    target_sensor=sensor,
                    parameters=params,
                    start_time=start,
                    duration=fault_dur,
                ))

        faults.sort(key=lambda f: f.start_time)
        return Schedule(faults=faults, seed=seed)

    # ------------------------------------------------------------------
    # Progressive schedule
    # ------------------------------------------------------------------

    @staticmethod
    def progressive_schedule(
        duration: float,
        seed: Optional[int] = None,
    ) -> Schedule:
        """Generate a schedule that starts clean and progressively adds faults.

        The simulation is divided into four phases of increasing severity:
        clean, minor, moderate, and severe/critical.

        Parameters:
            duration: Total simulation duration in seconds.
            seed: Numpy random seed for reproducibility.

        Returns:
            A :class:`Schedule` with progressively worsening faults.
        """
        rng = np.random.default_rng(seed)
        faults: List[FaultDefinition] = []
        quarter = duration / 4.0

        phase_config: List[tuple] = [
            # (start_offset, phase_duration, severity, count)
            (quarter, quarter, FaultSeverity.MINOR, 2),
            (2 * quarter, quarter, FaultSeverity.MODERATE, 4),
            (3 * quarter, quarter, FaultSeverity.SEVERE, 6),
        ]

        for phase_start, phase_dur, severity, count in phase_config:
            for _ in range(count):
                effect = rng.choice(_ALL_EFFECTS)  # type: ignore[arg-type]
                start = float(rng.uniform(phase_start, phase_start + phase_dur * 0.8))
                fault_dur = float(rng.uniform(0.5, phase_dur * 0.5))
                sensor = _pick_sensor(rng, effect)
                params = _random_parameters(rng, effect)
                faults.append(FaultDefinition(
                    effect=effect,
                    severity=severity,
                    target_sensor=sensor,
                    parameters=params,
                    start_time=start,
                    duration=fault_dur,
                ))

        faults.sort(key=lambda f: f.start_time)
        return Schedule(faults=faults, seed=seed)

    # ------------------------------------------------------------------
    # Monte Carlo
    # ------------------------------------------------------------------

    @staticmethod
    def monte_carlo_schedules(
        num_runs: int,
        duration: float,
        fault_config: Optional[Dict[str, Any]] = None,
        base_seed: Optional[int] = None,
    ) -> List[Schedule]:
        """Generate *num_runs* independent random schedules for Monte Carlo testing.

        Each schedule uses a unique but deterministic seed derived from
        *base_seed*, guaranteeing reproducibility.

        Parameters:
            num_runs: Number of schedules to generate.
            duration: Simulation duration for each run.
            fault_config: Optional overrides passed to
                :meth:`random_schedule`.  Supported keys:

                - ``num_faults`` (int): faults per run (default 5).
                - ``severity_distribution`` (dict): severity weights.
            base_seed: Master seed from which per-run seeds are derived.

        Returns:
            A list of :class:`Schedule` instances, one per run.
        """
        master_rng = np.random.default_rng(base_seed)
        config = fault_config or {}
        num_faults = config.get("num_faults", 5)
        severity_dist = config.get("severity_distribution", None)

        schedules: List[Schedule] = []
        for _ in range(num_runs):
            run_seed = int(master_rng.integers(0, 2**31))
            schedule = FaultScheduler.random_schedule(
                duration=duration,
                num_faults=num_faults,
                severity_distribution=severity_dist,
                seed=run_seed,
            )
            schedules.append(schedule)

        return schedules

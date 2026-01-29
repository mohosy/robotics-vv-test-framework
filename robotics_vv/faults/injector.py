"""Core fault injection engine for robotics V&V testing.

Provides mechanisms to define, schedule, activate, and apply simulated faults
to sensor readings, actuator commands, and communication channels during
verification and validation test runs.
"""

from __future__ import annotations

import copy
import enum
import time as _time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


class FaultEffect(enum.Enum):
    """Enumeration of injectable fault effects."""

    SENSOR_DROPOUT = "sensor_dropout"
    SENSOR_NOISE_INCREASE = "sensor_noise_increase"
    SENSOR_BIAS = "sensor_bias"
    GPS_DENIAL = "gps_denial"
    GPS_SPOOF = "gps_spoof"
    TIME_SKEW = "time_skew"
    ACTUATOR_DEGRADATION = "actuator_degradation"
    ACTUATOR_STUCK = "actuator_stuck"
    COMMUNICATION_DELAY = "communication_delay"
    PERCEPTION_FALSE_POSITIVE = "perception_false_positive"
    PERCEPTION_BLIND_SPOT = "perception_blind_spot"
    IMU_DRIFT_SPIKE = "imu_drift_spike"
    LIDAR_OCCLUSION = "lidar_occlusion"
    ENCODER_SCALE_ERROR = "encoder_scale_error"
    CAMERA_BLACKOUT = "camera_blackout"


class FaultSeverity(enum.Enum):
    """Severity classification for faults."""

    MINOR = "minor"
    MODERATE = "moderate"
    SEVERE = "severe"
    CRITICAL = "critical"


# Severity multipliers used to scale fault parameters.
_SEVERITY_MULTIPLIER: Dict[FaultSeverity, float] = {
    FaultSeverity.MINOR: 0.25,
    FaultSeverity.MODERATE: 0.5,
    FaultSeverity.SEVERE: 0.75,
    FaultSeverity.CRITICAL: 1.0,
}


@dataclass
class FaultDefinition:
    """Immutable specification of a fault to be injected.

    Attributes:
        effect: The type of fault effect.
        severity: How severe the fault is.
        target_sensor: Name of the sensor or subsystem to target (e.g. ``"gps"``,
            ``"imu"``, ``"camera_front"``).
        parameters: Effect-specific parameters such as bias magnitude, noise
            multiplier, spoof offset, etc.
        start_time: Simulation time (seconds) at which the fault activates.
        duration: How long the fault remains active (seconds).  Use ``float('inf')``
            for permanent faults.
        probability: Probability in ``[0, 1]`` that the fault is applied on any
            given tick.  A value of ``1.0`` means deterministic; lower values
            model intermittent faults.
    """

    effect: FaultEffect
    severity: FaultSeverity
    target_sensor: str
    parameters: Dict[str, Any] = field(default_factory=dict)
    start_time: float = 0.0
    duration: float = float("inf")
    probability: float = 1.0


@dataclass
class _FaultLogEntry:
    """Internal record of a fault activation or deactivation event."""

    timestamp: float
    event: str  # "activated" or "deactivated"
    fault_definition: FaultDefinition


class ActiveFault:
    """Tracks a fault that is currently running inside a simulation.

    Attributes:
        definition: The originating :class:`FaultDefinition`.
        time_activated: Simulation time when this fault became active.
        is_active: Whether the fault is currently active.
    """

    def __init__(self, definition: FaultDefinition, time_activated: float) -> None:
        self.definition: FaultDefinition = definition
        self.time_activated: float = time_activated
        self.is_active: bool = True
        self._rng: np.random.Generator = np.random.default_rng()
        self._last_actuator_value: Optional[np.ndarray] = None

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def apply(
        self,
        sensor_reading: Optional[np.ndarray] = None,
        robot: Optional[Any] = None,
        world: Optional[Any] = None,
    ) -> Optional[np.ndarray]:
        """Apply this fault to the provided data and return the modified result.

        Parameters:
            sensor_reading: A numpy array representing the current sensor or
                actuator reading.  May be ``None`` if the fault does not
                require a reading (e.g. perception false positives).
            robot: Optional robot state object (reserved for future use).
            world: Optional world/environment state (reserved for future use).

        Returns:
            The modified reading, or ``None`` when the fault causes a total
            signal loss (dropout / denial / blackout).
        """
        if not self.is_active:
            return sensor_reading

        # Intermittent faults: roll the dice each application.
        if self.definition.probability < 1.0:
            if self._rng.random() > self.definition.probability:
                return sensor_reading

        severity_scale = _SEVERITY_MULTIPLIER[self.definition.severity]
        effect = self.definition.effect
        params = self.definition.parameters

        # ----- Sensor faults -----
        if effect == FaultEffect.SENSOR_DROPOUT:
            return None

        if effect == FaultEffect.SENSOR_NOISE_INCREASE:
            multiplier = params.get("noise_multiplier", 2.0) * severity_scale
            if sensor_reading is not None:
                noise = self._rng.normal(0.0, multiplier, size=sensor_reading.shape)
                return sensor_reading + noise
            return sensor_reading

        if effect == FaultEffect.SENSOR_BIAS:
            bias = np.asarray(params.get("bias", 0.0)) * severity_scale
            if sensor_reading is not None:
                return sensor_reading + bias
            return sensor_reading

        # ----- GPS faults -----
        if effect == FaultEffect.GPS_DENIAL:
            return None

        if effect == FaultEffect.GPS_SPOOF:
            offset = np.asarray(params.get("spoof_offset", [0.0, 0.0, 0.0]))
            if sensor_reading is not None:
                return sensor_reading + offset * severity_scale
            return offset * severity_scale

        # ----- Timing faults -----
        if effect == FaultEffect.TIME_SKEW:
            skew = params.get("skew_seconds", 0.01) * severity_scale
            if sensor_reading is not None:
                # Append a skew element to the reading to signal downstream.
                return np.append(sensor_reading, skew)
            return np.array([skew])

        # ----- Actuator faults -----
        if effect == FaultEffect.ACTUATOR_DEGRADATION:
            factor = 1.0 - params.get("degradation_factor", 0.5) * severity_scale
            if sensor_reading is not None:
                return sensor_reading * factor
            return sensor_reading

        if effect == FaultEffect.ACTUATOR_STUCK:
            if self._last_actuator_value is not None:
                return self._last_actuator_value.copy()
            # First call: latch current value.
            if sensor_reading is not None:
                self._last_actuator_value = sensor_reading.copy()
            return sensor_reading

        # ----- Communication faults -----
        if effect == FaultEffect.COMMUNICATION_DELAY:
            delay_s = params.get("delay_ms", 100.0) / 1000.0 * severity_scale
            if sensor_reading is not None:
                return np.append(sensor_reading, delay_s)
            return np.array([delay_s])

        # ----- Perception faults -----
        if effect == FaultEffect.PERCEPTION_FALSE_POSITIVE:
            fp_count = int(params.get("num_false_positives", 3) * severity_scale)
            fp_count = max(fp_count, 1)
            # Generate random bounding-box-style false positives [x, y, w, h, confidence].
            false_positives = self._rng.uniform(0, 1, size=(fp_count, 5))
            if sensor_reading is not None:
                return np.vstack([sensor_reading, false_positives])
            return false_positives

        if effect == FaultEffect.PERCEPTION_BLIND_SPOT:
            region = params.get("blind_region", [0.0, 0.0, 0.3, 0.3])
            if sensor_reading is not None:
                masked = sensor_reading.copy()
                # Zero-out the region (works for image-like 2-D+ arrays).
                if masked.ndim >= 2:
                    h, w = masked.shape[:2]
                    r = region
                    y0, x0 = int(r[0] * h), int(r[1] * w)
                    y1, x1 = int((r[0] + r[2]) * h), int((r[1] + r[3]) * w)
                    masked[y0:y1, x0:x1] = 0
                return masked
            return sensor_reading

        # ----- IMU faults -----
        if effect == FaultEffect.IMU_DRIFT_SPIKE:
            drift = np.asarray(params.get("drift_vector", [0.0, 0.0, 0.1]))
            if sensor_reading is not None:
                return sensor_reading + drift * severity_scale
            return drift * severity_scale

        # ----- LiDAR faults -----
        if effect == FaultEffect.LIDAR_OCCLUSION:
            occlusion_ratio = params.get("occlusion_ratio", 0.3) * severity_scale
            if sensor_reading is not None:
                mask = self._rng.random(sensor_reading.shape[0]) > occlusion_ratio
                return sensor_reading[mask]
            return sensor_reading

        # ----- Encoder faults -----
        if effect == FaultEffect.ENCODER_SCALE_ERROR:
            scale = params.get("scale_error", 1.05) ** severity_scale
            if sensor_reading is not None:
                return sensor_reading * scale
            return sensor_reading

        # ----- Camera faults -----
        if effect == FaultEffect.CAMERA_BLACKOUT:
            return None

        # Fallback: no modification.
        return sensor_reading


class FaultInjector:
    """Central fault injection controller.

    Manages the lifecycle of faults: scheduling, activation based on
    simulation time, application to sensor/actuator data, and logging.

    Example::

        injector = FaultInjector()
        injector.schedule(FaultDefinition(
            effect=FaultEffect.GPS_DENIAL,
            severity=FaultSeverity.SEVERE,
            target_sensor="gps",
            start_time=10.0,
            duration=5.0,
        ))

        for t in np.arange(0, 30, 0.1):
            injector.tick(t)
            gps_reading = injector.apply_to_sensor("gps", raw_gps)
    """

    def __init__(self) -> None:
        self._scheduled: List[FaultDefinition] = []
        self._active: List[ActiveFault] = []
        self._log: List[_FaultLogEntry] = []
        self._current_time: float = 0.0

    # ------------------------------------------------------------------
    # Scheduling
    # ------------------------------------------------------------------

    def schedule(self, fault_def: FaultDefinition) -> None:
        """Add a fault definition to the scheduling queue.

        Parameters:
            fault_def: The fault to schedule.
        """
        self._scheduled.append(fault_def)

    # ------------------------------------------------------------------
    # Time progression
    # ------------------------------------------------------------------

    def tick(self, current_time: float) -> None:
        """Advance the injector clock and activate/deactivate faults.

        Parameters:
            current_time: The current simulation time in seconds.
        """
        self._current_time = current_time

        # Activate faults whose start time has arrived.
        still_scheduled: List[FaultDefinition] = []
        for fd in self._scheduled:
            if current_time >= fd.start_time:
                af = ActiveFault(fd, time_activated=current_time)
                self._active.append(af)
                self._log.append(_FaultLogEntry(
                    timestamp=current_time,
                    event="activated",
                    fault_definition=fd,
                ))
            else:
                still_scheduled.append(fd)
        self._scheduled = still_scheduled

        # Deactivate faults whose duration has elapsed.
        for af in self._active:
            if not af.is_active:
                continue
            elapsed = current_time - af.time_activated
            if elapsed >= af.definition.duration:
                af.is_active = False
                self._log.append(_FaultLogEntry(
                    timestamp=current_time,
                    event="deactivated",
                    fault_definition=af.definition,
                ))

    # ------------------------------------------------------------------
    # Application helpers
    # ------------------------------------------------------------------

    def apply_to_sensor(
        self, sensor_name: str, reading: Optional[np.ndarray]
    ) -> Optional[np.ndarray]:
        """Apply all active faults targeting *sensor_name* to *reading*.

        Parameters:
            sensor_name: Identifier of the sensor (must match
                :pyattr:`FaultDefinition.target_sensor`).
            reading: The raw sensor reading as a numpy array.

        Returns:
            The (possibly modified) reading, or ``None`` if a fault causes
            total signal loss.
        """
        result = reading
        for af in self._active:
            if not af.is_active:
                continue
            if af.definition.target_sensor != sensor_name:
                continue
            # Skip actuator-only effects.
            if af.definition.effect in (
                FaultEffect.ACTUATOR_DEGRADATION,
                FaultEffect.ACTUATOR_STUCK,
            ):
                continue
            result = af.apply(sensor_reading=result)
        return result

    def apply_to_actuator(
        self, control_output: np.ndarray
    ) -> np.ndarray:
        """Apply all active actuator faults to *control_output*.

        Parameters:
            control_output: The raw actuator command vector.

        Returns:
            The (possibly modified) control output.
        """
        result: Optional[np.ndarray] = control_output
        for af in self._active:
            if not af.is_active:
                continue
            if af.definition.effect not in (
                FaultEffect.ACTUATOR_DEGRADATION,
                FaultEffect.ACTUATOR_STUCK,
            ):
                continue
            result = af.apply(sensor_reading=result)
        if result is None:
            return np.zeros_like(control_output)
        return result

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def get_active_faults(self) -> List[ActiveFault]:
        """Return a list of currently active faults."""
        return [af for af in self._active if af.is_active]

    def get_fault_log(self) -> List[Dict[str, Any]]:
        """Return the full history of fault activations and deactivations.

        Each entry is a dictionary with keys ``timestamp``, ``event``, and
        ``fault_definition``.
        """
        return [
            {
                "timestamp": entry.timestamp,
                "event": entry.event,
                "fault_definition": entry.fault_definition,
            }
            for entry in self._log
        ]

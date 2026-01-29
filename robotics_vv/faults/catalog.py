"""Pre-built fault scenarios for common robotics V&V test cases.

Each static method on :class:`FaultCatalog` returns a list of
:class:`~robotics_vv.faults.injector.FaultDefinition` instances that can be
fed directly into a :class:`~robotics_vv.faults.injector.FaultInjector`.
"""

from __future__ import annotations

from typing import List

from robotics_vv.faults.injector import (
    FaultDefinition,
    FaultEffect,
    FaultSeverity,
)


class FaultCatalog:
    """Library of reusable fault injection scenarios."""

    @staticmethod
    def gps_denied_scenario(start: float, duration: float) -> List[FaultDefinition]:
        """GPS signal completely lost.

        Parameters:
            start: Simulation time the denial begins.
            duration: How long the denial lasts.
        """
        return [
            FaultDefinition(
                effect=FaultEffect.GPS_DENIAL,
                severity=FaultSeverity.CRITICAL,
                target_sensor="gps",
                start_time=start,
                duration=duration,
            ),
        ]

    @staticmethod
    def sensor_degradation_rain(
        start: float, duration: float
    ) -> List[FaultDefinition]:
        """Simulates rain degrading camera and lidar performance.

        Camera suffers increased noise; lidar point cloud becomes noisier.

        Parameters:
            start: Simulation time the rain begins.
            duration: How long the rain lasts.
        """
        return [
            FaultDefinition(
                effect=FaultEffect.SENSOR_NOISE_INCREASE,
                severity=FaultSeverity.MODERATE,
                target_sensor="camera_front",
                parameters={"noise_multiplier": 3.0},
                start_time=start,
                duration=duration,
            ),
            FaultDefinition(
                effect=FaultEffect.SENSOR_NOISE_INCREASE,
                severity=FaultSeverity.MODERATE,
                target_sensor="lidar",
                parameters={"noise_multiplier": 2.5},
                start_time=start,
                duration=duration,
            ),
        ]

    @staticmethod
    def imu_drift_spike(start: float, duration: float) -> List[FaultDefinition]:
        """Sudden IMU bias spike simulating gyroscope drift.

        Parameters:
            start: Simulation time the spike begins.
            duration: Duration of the drift event.
        """
        return [
            FaultDefinition(
                effect=FaultEffect.IMU_DRIFT_SPIKE,
                severity=FaultSeverity.SEVERE,
                target_sensor="imu",
                parameters={"drift_vector": [0.05, -0.03, 0.1]},
                start_time=start,
                duration=duration,
            ),
        ]

    @staticmethod
    def multi_sensor_failure(
        start: float, duration: float
    ) -> List[FaultDefinition]:
        """Cascading failure: GPS denied, camera blackout, and lidar noise.

        Parameters:
            start: Simulation time the cascade begins.
            duration: Total duration of the failure window.
        """
        return [
            FaultDefinition(
                effect=FaultEffect.GPS_DENIAL,
                severity=FaultSeverity.CRITICAL,
                target_sensor="gps",
                start_time=start,
                duration=duration,
            ),
            FaultDefinition(
                effect=FaultEffect.CAMERA_BLACKOUT,
                severity=FaultSeverity.CRITICAL,
                target_sensor="camera_front",
                start_time=start + 0.5,
                duration=duration - 0.5,
            ),
            FaultDefinition(
                effect=FaultEffect.SENSOR_NOISE_INCREASE,
                severity=FaultSeverity.SEVERE,
                target_sensor="lidar",
                parameters={"noise_multiplier": 5.0},
                start_time=start + 1.0,
                duration=duration - 1.0,
            ),
        ]

    @staticmethod
    def actuator_fault_scenario(
        start: float, duration: float
    ) -> List[FaultDefinition]:
        """Steering stuck and throttle degraded simultaneously.

        Parameters:
            start: Simulation time the actuator faults begin.
            duration: Duration of the fault window.
        """
        return [
            FaultDefinition(
                effect=FaultEffect.ACTUATOR_STUCK,
                severity=FaultSeverity.CRITICAL,
                target_sensor="steering",
                start_time=start,
                duration=duration,
            ),
            FaultDefinition(
                effect=FaultEffect.ACTUATOR_DEGRADATION,
                severity=FaultSeverity.SEVERE,
                target_sensor="throttle",
                parameters={"degradation_factor": 0.6},
                start_time=start,
                duration=duration,
            ),
        ]

    @staticmethod
    def intermittent_gps(
        start: float, duration: float, frequency: float = 0.5
    ) -> List[FaultDefinition]:
        """GPS signal dropping in and out intermittently.

        Parameters:
            start: Simulation time the intermittent behaviour begins.
            duration: Total window during which dropouts may occur.
            frequency: Probability (0-1) that GPS is denied on any given tick.
        """
        return [
            FaultDefinition(
                effect=FaultEffect.GPS_DENIAL,
                severity=FaultSeverity.SEVERE,
                target_sensor="gps",
                start_time=start,
                duration=duration,
                probability=frequency,
            ),
        ]

    @staticmethod
    def adversarial_gps_spoof(
        start: float,
        duration: float,
        spoof_offset: List[float] | None = None,
    ) -> List[FaultDefinition]:
        """GPS reports an incorrect position (spoofing attack).

        Parameters:
            start: Simulation time the spoof begins.
            duration: How long the spoof lasts.
            spoof_offset: ``[x, y, z]`` offset applied to the true position.
                Defaults to ``[50.0, -30.0, 0.0]`` metres.
        """
        if spoof_offset is None:
            spoof_offset = [50.0, -30.0, 0.0]
        return [
            FaultDefinition(
                effect=FaultEffect.GPS_SPOOF,
                severity=FaultSeverity.CRITICAL,
                target_sensor="gps",
                parameters={"spoof_offset": spoof_offset},
                start_time=start,
                duration=duration,
            ),
        ]

    @staticmethod
    def communication_delay(
        start: float, duration: float, delay_ms: float = 200.0
    ) -> List[FaultDefinition]:
        """Delayed sensor readings simulating network latency.

        Parameters:
            start: Simulation time the delay begins.
            duration: Duration of the delay event.
            delay_ms: Delay in milliseconds added to each reading.
        """
        return [
            FaultDefinition(
                effect=FaultEffect.COMMUNICATION_DELAY,
                severity=FaultSeverity.MODERATE,
                target_sensor="network",
                parameters={"delay_ms": delay_ms},
                start_time=start,
                duration=duration,
            ),
        ]

    @staticmethod
    def perception_attack(start: float, duration: float) -> List[FaultDefinition]:
        """False positive detections injected into the perception pipeline.

        Parameters:
            start: Simulation time the attack begins.
            duration: Duration of the attack.
        """
        return [
            FaultDefinition(
                effect=FaultEffect.PERCEPTION_FALSE_POSITIVE,
                severity=FaultSeverity.SEVERE,
                target_sensor="perception",
                parameters={"num_false_positives": 5},
                start_time=start,
                duration=duration,
            ),
        ]

    @staticmethod
    def cascading_failure(start: float) -> List[FaultDefinition]:
        """Progressive multi-system degradation over 30 seconds.

        Timeline from *start*:
            - ``+0 s``:  IMU drift spike (10 s)
            - ``+5 s``:  GPS denial (15 s)
            - ``+10 s``: Camera blackout (10 s)
            - ``+15 s``: Lidar occlusion (10 s)
            - ``+20 s``: Actuator degradation (10 s)

        Parameters:
            start: Simulation time the cascade begins.
        """
        return [
            FaultDefinition(
                effect=FaultEffect.IMU_DRIFT_SPIKE,
                severity=FaultSeverity.MODERATE,
                target_sensor="imu",
                parameters={"drift_vector": [0.02, -0.01, 0.05]},
                start_time=start,
                duration=10.0,
            ),
            FaultDefinition(
                effect=FaultEffect.GPS_DENIAL,
                severity=FaultSeverity.SEVERE,
                target_sensor="gps",
                start_time=start + 5.0,
                duration=15.0,
            ),
            FaultDefinition(
                effect=FaultEffect.CAMERA_BLACKOUT,
                severity=FaultSeverity.CRITICAL,
                target_sensor="camera_front",
                start_time=start + 10.0,
                duration=10.0,
            ),
            FaultDefinition(
                effect=FaultEffect.LIDAR_OCCLUSION,
                severity=FaultSeverity.SEVERE,
                target_sensor="lidar",
                parameters={"occlusion_ratio": 0.5},
                start_time=start + 15.0,
                duration=10.0,
            ),
            FaultDefinition(
                effect=FaultEffect.ACTUATOR_DEGRADATION,
                severity=FaultSeverity.SEVERE,
                target_sensor="actuator",
                parameters={"degradation_factor": 0.7},
                start_time=start + 20.0,
                duration=10.0,
            ),
        ]

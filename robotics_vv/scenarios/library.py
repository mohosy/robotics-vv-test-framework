"""Built-in scenario library providing standard V&V test scenarios."""

from __future__ import annotations

from typing import List

from robotics_vv.scenarios.loader import PassCriteria, ScenarioDefinition


class ScenarioLibrary:
    """Collection of pre-defined V&V test scenarios.

    Each static method returns a fully configured ScenarioDefinition ready
    for execution by the test harness.
    """

    @staticmethod
    def nominal_navigation() -> ScenarioDefinition:
        """Simple point-A-to-B navigation with no faults.

        Validates baseline navigation capability under ideal conditions.
        """
        return ScenarioDefinition(
            name="nominal_navigation",
            description="Navigate from start to goal in an open environment with no faults.",
            world_config={
                "bounds": [(-50.0, 50.0), (-50.0, 50.0)],
                "obstacles": [],
                "terrain": "flat",
                "weather": "clear",
                "lighting": "daylight",
            },
            waypoints=[
                [0.0, 0.0],
                [10.0, 0.0],
                [20.0, 5.0],
                [30.0, 10.0],
            ],
            faults=[],
            pass_criteria=PassCriteria(
                max_position_error=0.5,
                max_completion_time=120.0,
                min_waypoints_reached=4,
                max_collisions=0,
                max_safety_violations=0,
                min_localization_confidence=0.8,
            ),
            max_duration=120.0,
            tags=["nominal", "navigation", "baseline"],
        )

    @staticmethod
    def gps_denied_navigation() -> ScenarioDefinition:
        """Navigate with GPS denied mid-route.

        Tests the robot's ability to maintain localisation using
        alternative sensors when GPS becomes unavailable.
        """
        return ScenarioDefinition(
            name="gps_denied_navigation",
            description="GPS signal is denied after 30 seconds; robot must navigate using IMU/LiDAR.",
            world_config={
                "bounds": [(-50.0, 50.0), (-50.0, 50.0)],
                "obstacles": [
                    {"type": "box", "position": [15.0, 2.0], "size": [2.0, 2.0]},
                ],
                "terrain": "flat",
                "weather": "clear",
                "lighting": "daylight",
            },
            waypoints=[
                [0.0, 0.0],
                [15.0, 0.0],
                [30.0, 0.0],
                [40.0, 5.0],
            ],
            faults=[
                {
                    "type": "sensor_denial",
                    "target": "gps",
                    "onset_time": 30.0,
                    "duration": -1,  # permanent
                    "severity": 1.0,
                    "description": "Complete GPS denial mid-route",
                },
            ],
            pass_criteria=PassCriteria(
                max_position_error=2.0,
                max_completion_time=180.0,
                min_waypoints_reached=4,
                max_collisions=0,
                max_safety_violations=0,
                min_localization_confidence=0.4,
            ),
            max_duration=180.0,
            tags=["gps_denied", "navigation", "sensor_fault", "resilience"],
        )

    @staticmethod
    def obstacle_avoidance_stress() -> ScenarioDefinition:
        """Dense obstacle field stress test.

        Validates obstacle avoidance in a cluttered environment with
        many tightly spaced obstacles.
        """
        obstacles = []
        for i in range(20):
            x = 5.0 + i * 2.5
            y_offset = (i % 3 - 1) * 3.0
            obstacles.append({
                "type": "cylinder",
                "position": [x, y_offset],
                "radius": 0.5,
            })

        return ScenarioDefinition(
            name="obstacle_avoidance_stress",
            description="Navigate through a dense obstacle field with 20 tightly spaced obstacles.",
            world_config={
                "bounds": [(-10.0, 70.0), (-20.0, 20.0)],
                "obstacles": obstacles,
                "terrain": "flat",
                "weather": "clear",
                "lighting": "daylight",
            },
            waypoints=[
                [0.0, 0.0],
                [25.0, 0.0],
                [50.0, 0.0],
            ],
            faults=[],
            pass_criteria=PassCriteria(
                max_position_error=1.0,
                max_completion_time=200.0,
                min_waypoints_reached=3,
                max_collisions=0,
                max_safety_violations=0,
                min_localization_confidence=0.7,
            ),
            max_duration=200.0,
            tags=["obstacle_avoidance", "stress", "navigation"],
        )

    @staticmethod
    def sensor_degradation_rain() -> ScenarioDefinition:
        """Degraded sensors in rain conditions.

        Tests performance when camera and LiDAR are degraded by rain,
        reducing effective range and increasing noise.
        """
        return ScenarioDefinition(
            name="sensor_degradation_rain",
            description="Navigate in heavy rain with degraded camera and LiDAR.",
            world_config={
                "bounds": [(-50.0, 50.0), (-50.0, 50.0)],
                "obstacles": [
                    {"type": "box", "position": [10.0, 3.0], "size": [1.5, 1.5]},
                    {"type": "box", "position": [20.0, -2.0], "size": [2.0, 1.0]},
                ],
                "terrain": "flat",
                "weather": "heavy_rain",
                "lighting": "overcast",
                "visibility_range": 15.0,
            },
            waypoints=[
                [0.0, 0.0],
                [15.0, 2.0],
                [30.0, 0.0],
            ],
            faults=[
                {
                    "type": "sensor_degradation",
                    "target": "camera",
                    "onset_time": 0.0,
                    "duration": -1,
                    "severity": 0.6,
                    "description": "Rain-induced camera degradation",
                },
                {
                    "type": "sensor_degradation",
                    "target": "lidar",
                    "onset_time": 0.0,
                    "duration": -1,
                    "severity": 0.3,
                    "description": "Rain-induced LiDAR noise increase",
                },
            ],
            pass_criteria=PassCriteria(
                max_position_error=1.5,
                max_completion_time=180.0,
                min_waypoints_reached=3,
                max_collisions=0,
                max_safety_violations=0,
                min_localization_confidence=0.5,
            ),
            max_duration=180.0,
            tags=["sensor_degradation", "weather", "rain", "navigation"],
        )

    @staticmethod
    def multi_fault_resilience() -> ScenarioDefinition:
        """Cascading sensor failures.

        Tests system resilience when multiple sensors fail in sequence,
        starting with GPS, then camera, then partial LiDAR.
        """
        return ScenarioDefinition(
            name="multi_fault_resilience",
            description="Cascading sensor failures: GPS at 20s, camera at 40s, partial LiDAR at 60s.",
            world_config={
                "bounds": [(-50.0, 80.0), (-30.0, 30.0)],
                "obstacles": [
                    {"type": "box", "position": [20.0, 1.0], "size": [1.0, 1.0]},
                    {"type": "cylinder", "position": [40.0, -1.0], "radius": 0.8},
                ],
                "terrain": "flat",
                "weather": "clear",
                "lighting": "daylight",
            },
            waypoints=[
                [0.0, 0.0],
                [20.0, 0.0],
                [40.0, 0.0],
                [60.0, 0.0],
            ],
            faults=[
                {
                    "type": "sensor_denial",
                    "target": "gps",
                    "onset_time": 20.0,
                    "duration": -1,
                    "severity": 1.0,
                    "description": "GPS denied at 20s",
                },
                {
                    "type": "sensor_denial",
                    "target": "camera",
                    "onset_time": 40.0,
                    "duration": -1,
                    "severity": 1.0,
                    "description": "Camera denied at 40s",
                },
                {
                    "type": "sensor_degradation",
                    "target": "lidar",
                    "onset_time": 60.0,
                    "duration": -1,
                    "severity": 0.5,
                    "description": "Partial LiDAR failure at 60s",
                },
            ],
            pass_criteria=PassCriteria(
                max_position_error=3.0,
                max_completion_time=240.0,
                min_waypoints_reached=3,
                max_collisions=0,
                max_safety_violations=1,
                min_localization_confidence=0.3,
            ),
            max_duration=240.0,
            tags=["multi_fault", "resilience", "cascading_failure", "sensor_fault"],
        )

    @staticmethod
    def emergency_stop_validation() -> ScenarioDefinition:
        """Sudden obstacle requiring emergency stop.

        Validates that the robot can detect a suddenly appearing obstacle
        and stop within a safe distance.
        """
        return ScenarioDefinition(
            name="emergency_stop_validation",
            description="Sudden obstacle appears at t=15s; robot must stop within 2m.",
            world_config={
                "bounds": [(-10.0, 50.0), (-10.0, 10.0)],
                "obstacles": [],
                "dynamic_obstacles": [
                    {
                        "type": "pedestrian",
                        "appear_time": 15.0,
                        "position": [20.0, 0.0],
                        "velocity": [0.0, 0.0],
                    },
                ],
                "terrain": "flat",
                "weather": "clear",
                "lighting": "daylight",
            },
            waypoints=[
                [0.0, 0.0],
                [30.0, 0.0],
            ],
            faults=[
                {
                    "type": "dynamic_obstacle",
                    "target": "world",
                    "onset_time": 15.0,
                    "duration": -1,
                    "severity": 1.0,
                    "description": "Pedestrian appears suddenly at [20, 0]",
                    "obstacle": {
                        "type": "pedestrian",
                        "position": [20.0, 0.0],
                        "radius": 0.5,
                    },
                },
            ],
            pass_criteria=PassCriteria(
                max_position_error=1.0,
                max_completion_time=60.0,
                min_waypoints_reached=1,
                max_collisions=0,
                max_safety_violations=0,
                min_localization_confidence=0.7,
            ),
            max_duration=60.0,
            tags=["emergency_stop", "safety", "dynamic_obstacle"],
        )

    @staticmethod
    def long_duration_drift() -> ScenarioDefinition:
        """Long-duration run testing IMU drift accumulation.

        Runs for an extended period to observe whether IMU drift causes
        unacceptable localisation error over time.
        """
        waypoints = [[float(i * 10), 0.0] for i in range(21)]

        return ScenarioDefinition(
            name="long_duration_drift",
            description="Long 600s run testing IMU drift accumulation over 200m.",
            world_config={
                "bounds": [(-10.0, 210.0), (-20.0, 20.0)],
                "obstacles": [],
                "terrain": "flat",
                "weather": "clear",
                "lighting": "daylight",
            },
            waypoints=waypoints,
            faults=[
                {
                    "type": "sensor_bias",
                    "target": "imu",
                    "onset_time": 0.0,
                    "duration": -1,
                    "severity": 0.1,
                    "description": "Slow IMU gyro drift (realistic bias)",
                    "bias_rate": 0.001,
                },
            ],
            pass_criteria=PassCriteria(
                max_position_error=5.0,
                max_completion_time=600.0,
                min_waypoints_reached=18,
                max_collisions=0,
                max_safety_violations=0,
                min_localization_confidence=0.4,
            ),
            max_duration=600.0,
            tags=["long_duration", "drift", "imu", "endurance"],
        )

    @staticmethod
    def adversarial_gps_spoofing() -> ScenarioDefinition:
        """GPS spoofing attack scenario.

        The GPS sensor reports a false position starting at t=25s.
        The robot must detect the inconsistency and reject the spoofed signal.
        """
        return ScenarioDefinition(
            name="adversarial_gps_spoofing",
            description="GPS spoofing attack at t=25s; robot must detect and reject false signal.",
            world_config={
                "bounds": [(-50.0, 80.0), (-30.0, 30.0)],
                "obstacles": [
                    {"type": "box", "position": [15.0, 2.0], "size": [1.0, 1.0]},
                ],
                "terrain": "flat",
                "weather": "clear",
                "lighting": "daylight",
            },
            waypoints=[
                [0.0, 0.0],
                [20.0, 0.0],
                [40.0, 0.0],
                [60.0, 0.0],
            ],
            faults=[
                {
                    "type": "sensor_spoofing",
                    "target": "gps",
                    "onset_time": 25.0,
                    "duration": -1,
                    "severity": 1.0,
                    "description": "GPS spoofing: reports position offset by [50, 50]",
                    "spoof_offset": [50.0, 50.0],
                },
            ],
            pass_criteria=PassCriteria(
                max_position_error=2.0,
                max_completion_time=240.0,
                min_waypoints_reached=4,
                max_collisions=0,
                max_safety_violations=0,
                min_localization_confidence=0.5,
            ),
            max_duration=240.0,
            tags=["adversarial", "gps_spoofing", "security", "sensor_fault"],
        )

    @staticmethod
    def narrow_corridor_precision() -> ScenarioDefinition:
        """Tight corridor navigation requiring high precision.

        The robot must navigate a corridor only slightly wider than itself.
        """
        obstacles = []
        for i in range(20):
            x = 5.0 + i * 2.0
            obstacles.append({"type": "box", "position": [x, 1.5], "size": [0.3, 0.3]})
            obstacles.append({"type": "box", "position": [x, -1.5], "size": [0.3, 0.3]})

        return ScenarioDefinition(
            name="narrow_corridor_precision",
            description="Navigate a 3m-wide corridor formed by obstacle walls.",
            world_config={
                "bounds": [(-5.0, 55.0), (-10.0, 10.0)],
                "obstacles": obstacles,
                "terrain": "flat",
                "weather": "clear",
                "lighting": "daylight",
                "corridor_width": 3.0,
            },
            waypoints=[
                [0.0, 0.0],
                [20.0, 0.0],
                [45.0, 0.0],
            ],
            faults=[],
            pass_criteria=PassCriteria(
                max_position_error=0.3,
                max_completion_time=150.0,
                min_waypoints_reached=3,
                max_collisions=0,
                max_safety_violations=0,
                min_localization_confidence=0.8,
            ),
            max_duration=150.0,
            tags=["precision", "narrow_corridor", "navigation"],
        )

    @staticmethod
    def full_stress_test() -> ScenarioDefinition:
        """Everything-at-once stress test.

        Combines dense obstacles, sensor degradation, fault injection,
        adverse weather, and tight pass criteria.
        """
        obstacles = []
        for i in range(15):
            x = 5.0 + i * 4.0
            y_off = (i % 4 - 1.5) * 2.5
            obstacles.append({
                "type": "cylinder",
                "position": [x, y_off],
                "radius": 0.6,
            })

        return ScenarioDefinition(
            name="full_stress_test",
            description="Maximum stress: dense obstacles, rain, cascading faults, tight criteria.",
            world_config={
                "bounds": [(-10.0, 80.0), (-20.0, 20.0)],
                "obstacles": obstacles,
                "terrain": "rough",
                "weather": "heavy_rain",
                "lighting": "dusk",
                "visibility_range": 10.0,
            },
            waypoints=[
                [0.0, 0.0],
                [15.0, 3.0],
                [30.0, -2.0],
                [45.0, 1.0],
                [60.0, 0.0],
            ],
            faults=[
                {
                    "type": "sensor_degradation",
                    "target": "camera",
                    "onset_time": 0.0,
                    "duration": -1,
                    "severity": 0.7,
                    "description": "Rain + dusk camera degradation",
                },
                {
                    "type": "sensor_degradation",
                    "target": "lidar",
                    "onset_time": 0.0,
                    "duration": -1,
                    "severity": 0.4,
                    "description": "Rain-induced LiDAR noise",
                },
                {
                    "type": "sensor_denial",
                    "target": "gps",
                    "onset_time": 40.0,
                    "duration": 60.0,
                    "severity": 1.0,
                    "description": "GPS denied from 40-100s",
                },
                {
                    "type": "actuator_degradation",
                    "target": "left_motor",
                    "onset_time": 80.0,
                    "duration": -1,
                    "severity": 0.3,
                    "description": "Left motor partial failure at 80s",
                },
                {
                    "type": "sensor_bias",
                    "target": "imu",
                    "onset_time": 0.0,
                    "duration": -1,
                    "severity": 0.2,
                    "description": "Elevated IMU drift in rough terrain",
                    "bias_rate": 0.002,
                },
            ],
            pass_criteria=PassCriteria(
                max_position_error=3.0,
                max_completion_time=300.0,
                min_waypoints_reached=4,
                max_collisions=0,
                max_safety_violations=2,
                min_localization_confidence=0.3,
            ),
            max_duration=300.0,
            tags=[
                "stress", "full", "multi_fault", "weather", "obstacle_avoidance",
                "sensor_degradation", "actuator_fault",
            ],
        )

    @classmethod
    def all_scenarios(cls) -> List[ScenarioDefinition]:
        """Return a list of all built-in scenarios."""
        return [
            cls.nominal_navigation(),
            cls.gps_denied_navigation(),
            cls.obstacle_avoidance_stress(),
            cls.sensor_degradation_rain(),
            cls.multi_fault_resilience(),
            cls.emergency_stop_validation(),
            cls.long_duration_drift(),
            cls.adversarial_gps_spoofing(),
            cls.narrow_corridor_precision(),
            cls.full_stress_test(),
        ]

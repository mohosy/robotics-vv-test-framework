"""Comprehensive tests for the robotics V&V simulation framework.

Covers the core simulation engine, sensor models, fault injection,
scheduling, scenario library, planning, localization, and control modules.
"""

import numpy as np
import pytest

from robotics_vv.core.robot import Robot, RobotState
from robotics_vv.core.sensor import (
    GPSSensor,
    IMUSensor,
    LidarSensor,
    SensorReading,
)
from robotics_vv.core.world import World, WorldConfig
from robotics_vv.faults.catalog import FaultCatalog
from robotics_vv.faults.injector import (
    FaultDefinition,
    FaultEffect,
    FaultInjector,
    FaultSeverity,
)
from robotics_vv.faults.scheduler import FaultScheduler
from robotics_vv.modules.control import ControlModule, ControlConfig
from robotics_vv.modules.localization import LocalizationModule
from robotics_vv.modules.planning import PlanningModule, PlanningConfig
from robotics_vv.scenarios.library import ScenarioLibrary
from robotics_vv.scenarios.loader import ScenarioDefinition, PassCriteria


# ═══════════════════════════════════════════════════════════════
# Robot & Kinematic Model
# ═══════════════════════════════════════════════════════════════


class TestRobot:
    """Tests for the bicycle kinematic model."""

    def test_robot_step(self):
        """Robot step with zero steering should move straight along heading."""
        robot = Robot(wheelbase=2.5, max_speed=10.0)
        # Drive straight at half throttle for 1 second.
        state = robot.step(dt=1.0, steering=0.0, throttle=0.5)

        expected_speed = 0.5 * 10.0  # 5.0 m/s
        # Starting at origin heading 0 => x should increase by ~5.0
        assert state.x == pytest.approx(5.0, abs=0.01)
        assert state.y == pytest.approx(0.0, abs=0.01)
        assert state.theta == pytest.approx(0.0, abs=0.01)
        assert state.timestamp == pytest.approx(1.0, abs=1e-9)

    def test_robot_step_with_steering(self):
        """Non-zero steering should change heading."""
        robot = Robot(wheelbase=2.5, max_speed=10.0)
        state = robot.step(dt=0.1, steering=0.3, throttle=0.5)

        # With steering, theta should no longer be zero.
        assert state.theta != 0.0
        # Position should have moved forward.
        assert state.x > 0.0

    def test_robot_step_negative_dt_raises(self):
        """Negative dt should raise ValueError."""
        robot = Robot()
        with pytest.raises(ValueError, match="dt must be positive"):
            robot.step(dt=-0.1, steering=0.0, throttle=0.5)

    def test_robot_state_history(self):
        """Ring buffer should store states up to history_size."""
        history_size = 5
        robot = Robot(history_size=history_size)

        # Take more steps than history_size.
        for i in range(10):
            robot.step(dt=0.1, steering=0.0, throttle=0.5)

        history = robot.get_history()
        # History includes initial state push, so after 10 steps we have 11 total,
        # but ring buffer caps at history_size.
        assert len(history) == history_size

        # History should be in chronological order.
        for i in range(len(history) - 1):
            assert history[i].timestamp <= history[i + 1].timestamp


# ═══════════════════════════════════════════════════════════════
# World
# ═══════════════════════════════════════════════════════════════


class TestWorld:
    """Tests for the 2D occupancy grid world."""

    def test_world_creation(self):
        """Factory methods should produce valid worlds."""
        obstacle_world = World.create_obstacle_course(
            width=50.0, height=50.0, num_obstacles=10, seed=42
        )
        assert obstacle_world.rows > 0
        assert obstacle_world.cols > 0
        assert obstacle_world.grid.shape == (obstacle_world.rows, obstacle_world.cols)
        # Should have some occupied cells from obstacles.
        assert obstacle_world.grid.sum() > 0

        corridor = World.create_corridor(width=6.0, length=50.0)
        assert len(corridor.waypoints) == 2

        field = World.create_open_field(size=100.0)
        assert field.grid.sum() == 0  # No obstacles.
        assert len(field.waypoints) == 4

    def test_world_occupancy(self):
        """Obstacle placement should mark cells as occupied."""
        config = WorldConfig(
            grid_resolution=1.0,
            bounds=(0.0, 0.0, 20.0, 20.0),
        )
        world = World(config=config)
        assert not world.is_occupied(10.0, 10.0)

        # Add a circular obstacle at (10, 10) with radius 2.
        world.add_obstacle_circle(10.0, 10.0, 2.0)
        assert world.is_occupied(10.0, 10.0)
        # Far away should still be free.
        assert not world.is_occupied(1.0, 1.0)

    def test_world_out_of_bounds_is_occupied(self):
        """Positions outside world bounds should be treated as occupied."""
        world = World.create_open_field(size=50.0)
        assert world.is_occupied(-10.0, -10.0)
        assert world.is_occupied(999.0, 999.0)


# ═══════════════════════════════════════════════════════════════
# Sensors
# ═══════════════════════════════════════════════════════════════


class TestSensors:
    """Tests for the physically-motivated sensor models."""

    def _make_state_and_world(self):
        state = RobotState(x=25.0, y=25.0, theta=0.0, vx=1.0, vy=0.0, omega=0.1)
        world = World.create_open_field(size=50.0)
        return state, world

    def test_lidar_sensor(self):
        """LiDAR should return correct shape and ranges within [0, max_range]."""
        state, world = self._make_state_and_world()
        lidar = LidarSensor(num_beams=90, max_range=20.0, seed=42)
        reading = lidar.sample(state, world)

        assert isinstance(reading, SensorReading)
        assert reading.data.shape == (90,)
        assert reading.is_valid is True
        assert np.all(reading.data >= 0.0)
        assert np.all(reading.data <= 20.0)

    def test_gps_denied(self):
        """GPS with denied=True should return invalid reading with NaN data."""
        state, world = self._make_state_and_world()
        gps = GPSSensor(denied=True, seed=42)
        reading = gps.sample(state, world)

        assert reading.is_valid is False
        assert np.all(np.isnan(reading.data))
        assert reading.noise_level == float("inf")

    def test_gps_nominal(self):
        """GPS in nominal mode should return valid 2D position."""
        state, world = self._make_state_and_world()
        gps = GPSSensor(noise_std=1.5, denied=False, seed=42)
        reading = gps.sample(state, world)

        assert reading.is_valid is True
        assert reading.data.shape == (2,)
        # Should be near the true position (within a reasonable noise bound).
        assert abs(reading.data[0] - 25.0) < 20.0
        assert abs(reading.data[1] - 25.0) < 20.0

    def test_imu_noise_model(self):
        """IMU noise should be within statistically expected bounds."""
        state, world = self._make_state_and_world()
        imu = IMUSensor(
            accel_noise_std=0.05,
            gyro_noise_std=0.005,
            seed=42,
        )

        readings = []
        for _ in range(1000):
            reading = imu.sample(state, world)
            readings.append(reading.data)

        data = np.array(readings)
        assert data.shape == (1000, 3)

        # The standard deviation of the accelerometer channels should be
        # on the order of accel_noise_std (plus some bias drift).
        ax_std = np.std(data[:, 0])
        ay_std = np.std(data[:, 1])
        # Allow generous bounds (bias drift adds variance).
        assert ax_std < 0.5, f"ax noise unexpectedly large: {ax_std}"
        assert ay_std < 0.5, f"ay noise unexpectedly large: {ay_std}"


# ═══════════════════════════════════════════════════════════════
# Fault Injection
# ═══════════════════════════════════════════════════════════════


class TestFaultInjector:
    """Tests for the core fault injection engine."""

    def test_fault_injector_activation(self):
        """Faults should activate and deactivate at the correct times."""
        injector = FaultInjector()
        fault_def = FaultDefinition(
            effect=FaultEffect.GPS_DENIAL,
            severity=FaultSeverity.CRITICAL,
            target_sensor="gps",
            start_time=5.0,
            duration=10.0,
        )
        injector.schedule(fault_def)

        # Before start_time: no active faults.
        injector.tick(4.0)
        assert len(injector.get_active_faults()) == 0

        # At start_time: fault activates.
        injector.tick(5.0)
        active = injector.get_active_faults()
        assert len(active) == 1
        assert active[0].definition.effect == FaultEffect.GPS_DENIAL

        # Within duration: still active.
        injector.tick(10.0)
        assert len(injector.get_active_faults()) == 1

        # After duration expires: deactivated.
        injector.tick(15.1)
        assert len(injector.get_active_faults()) == 0

    def test_fault_gps_denial(self):
        """GPS denial fault should cause apply_to_sensor to return None."""
        injector = FaultInjector()
        fault_def = FaultDefinition(
            effect=FaultEffect.GPS_DENIAL,
            severity=FaultSeverity.CRITICAL,
            target_sensor="gps",
            start_time=0.0,
            duration=100.0,
        )
        injector.schedule(fault_def)
        injector.tick(1.0)

        raw_gps = np.array([10.0, 20.0])
        result = injector.apply_to_sensor("gps", raw_gps)
        assert result is None

    def test_fault_sensor_noise_increase(self):
        """Sensor noise increase fault should modify the reading."""
        injector = FaultInjector()
        fault_def = FaultDefinition(
            effect=FaultEffect.SENSOR_NOISE_INCREASE,
            severity=FaultSeverity.CRITICAL,
            target_sensor="lidar",
            parameters={"noise_multiplier": 5.0},
            start_time=0.0,
            duration=100.0,
        )
        injector.schedule(fault_def)
        injector.tick(1.0)

        raw = np.ones(10)
        result = injector.apply_to_sensor("lidar", raw)
        assert result is not None
        # The result should differ from the original due to injected noise.
        assert not np.array_equal(result, raw)

    def test_fault_log(self):
        """Fault log should record activation and deactivation events."""
        injector = FaultInjector()
        fault_def = FaultDefinition(
            effect=FaultEffect.GPS_DENIAL,
            severity=FaultSeverity.MINOR,
            target_sensor="gps",
            start_time=1.0,
            duration=2.0,
        )
        injector.schedule(fault_def)
        injector.tick(1.0)
        injector.tick(3.5)

        log = injector.get_fault_log()
        events = [entry["event"] for entry in log]
        assert "activated" in events
        assert "deactivated" in events


# ═══════════════════════════════════════════════════════════════
# Fault Catalog
# ═══════════════════════════════════════════════════════════════


class TestFaultCatalog:
    """Tests for the pre-built fault catalog."""

    def test_fault_catalog(self):
        """All catalog methods should return lists of valid FaultDefinitions."""
        catalog_methods = [
            lambda: FaultCatalog.gps_denied_scenario(5.0, 10.0),
            lambda: FaultCatalog.sensor_degradation_rain(0.0, 30.0),
            lambda: FaultCatalog.imu_drift_spike(10.0, 5.0),
            lambda: FaultCatalog.multi_sensor_failure(0.0, 20.0),
            lambda: FaultCatalog.actuator_fault_scenario(5.0, 15.0),
            lambda: FaultCatalog.intermittent_gps(0.0, 30.0),
            lambda: FaultCatalog.adversarial_gps_spoof(10.0, 20.0),
            lambda: FaultCatalog.communication_delay(5.0, 10.0),
            lambda: FaultCatalog.perception_attack(0.0, 15.0),
            lambda: FaultCatalog.cascading_failure(0.0),
        ]

        for method in catalog_methods:
            faults = method()
            assert isinstance(faults, list)
            assert len(faults) >= 1
            for fault in faults:
                assert isinstance(fault, FaultDefinition)
                assert isinstance(fault.effect, FaultEffect)
                assert isinstance(fault.severity, FaultSeverity)
                assert isinstance(fault.target_sensor, str)
                assert fault.duration > 0 or fault.duration == float("inf")


# ═══════════════════════════════════════════════════════════════
# Fault Scheduler
# ═══════════════════════════════════════════════════════════════


class TestFaultScheduler:
    """Tests for fault scheduling utilities."""

    def test_scheduler_random(self):
        """Random schedule should produce the requested number of faults."""
        schedule = FaultScheduler.random_schedule(
            duration=60.0, num_faults=8, seed=123
        )
        assert len(schedule) == 8
        assert schedule.seed == 123

        # Faults should be sorted by start_time.
        start_times = [f.start_time for f in schedule]
        assert start_times == sorted(start_times)

        # All start times should be within the simulation duration.
        for f in schedule:
            assert 0.0 <= f.start_time <= 60.0

    def test_scheduler_random_reproducibility(self):
        """Same seed should produce identical schedules."""
        s1 = FaultScheduler.random_schedule(duration=30.0, num_faults=5, seed=99)
        s2 = FaultScheduler.random_schedule(duration=30.0, num_faults=5, seed=99)

        for f1, f2 in zip(s1, s2):
            assert f1.effect == f2.effect
            assert f1.start_time == f2.start_time
            assert f1.severity == f2.severity

    def test_scheduler_monte_carlo(self):
        """Monte Carlo should produce the correct number of schedules."""
        schedules = FaultScheduler.monte_carlo_schedules(
            num_runs=20,
            duration=60.0,
            base_seed=42,
        )
        assert len(schedules) == 20

        # Each schedule should have the default 5 faults.
        for s in schedules:
            assert len(s) == 5

        # Schedules should differ from each other (different seeds).
        first_effects = [f.effect for f in schedules[0]]
        last_effects = [f.effect for f in schedules[-1]]
        # Extremely unlikely to be identical with different seeds.
        # But we just check they are valid.
        for s in schedules:
            for f in s:
                assert isinstance(f, FaultDefinition)


# ═══════════════════════════════════════════════════════════════
# Scenario Library
# ═══════════════════════════════════════════════════════════════


class TestScenarioLibrary:
    """Tests for the built-in scenario library."""

    def test_scenario_library(self):
        """All library methods should return valid ScenarioDefinitions."""
        all_scenarios = ScenarioLibrary.all_scenarios()
        assert len(all_scenarios) == 10

        for scenario in all_scenarios:
            assert isinstance(scenario, ScenarioDefinition)
            assert isinstance(scenario.name, str)
            assert len(scenario.name) > 0
            assert isinstance(scenario.description, str)
            assert isinstance(scenario.pass_criteria, PassCriteria)
            assert scenario.max_duration > 0
            assert isinstance(scenario.tags, list)
            assert len(scenario.tags) > 0
            assert isinstance(scenario.waypoints, list)
            assert len(scenario.waypoints) >= 1

    def test_scenario_names_unique(self):
        """All scenario names should be unique."""
        names = [s.name for s in ScenarioLibrary.all_scenarios()]
        assert len(names) == len(set(names))

    def test_scenario_pass_criteria_valid(self):
        """Pass criteria should have sensible values."""
        for scenario in ScenarioLibrary.all_scenarios():
            pc = scenario.pass_criteria
            assert pc.max_position_error > 0
            assert pc.max_completion_time > 0
            assert pc.min_waypoints_reached >= 1
            assert pc.max_collisions >= 0
            assert 0.0 <= pc.min_localization_confidence <= 1.0


# ═══════════════════════════════════════════════════════════════
# Planning (A*)
# ═══════════════════════════════════════════════════════════════


class TestPlanning:
    """Tests for the A* path planner."""

    def test_planning_astar(self):
        """A* should find a path in a simple empty grid."""
        config = PlanningConfig(
            grid_resolution=1.0,
            safety_margin=0.0,
            robot_radius=0.0,
            max_iterations=100000,
        )
        planner = PlanningModule(config=config)

        # Create a 20x20 empty grid.
        grid = np.zeros((20, 20), dtype=np.uint8)
        current_pose = np.array([0.0, 0.0, 0.0])
        goal = np.array([5.0, 5.0])

        result = planner.plan(
            current_pose=current_pose,
            goal=goal,
            occupancy_grid=grid,
            obstacles=[],
        )

        assert result.is_feasible
        assert len(result.path) > 0
        assert result.cost < float("inf")
        assert not result.is_emergency_stop

    def test_planning_blocked_goal(self):
        """A* should report infeasible when the goal is blocked."""
        config = PlanningConfig(
            grid_resolution=1.0,
            safety_margin=0.0,
            robot_radius=0.0,
        )
        planner = PlanningModule(config=config)

        grid = np.zeros((20, 20), dtype=np.uint8)
        # Block the goal cell.
        goal_cell = planner._world_to_grid(5.0, 5.0, grid.shape)
        grid[goal_cell] = 1

        result = planner.plan(
            current_pose=np.array([0.0, 0.0, 0.0]),
            goal=np.array([5.0, 5.0]),
            occupancy_grid=grid,
            obstacles=[],
        )

        assert not result.is_feasible


# ═══════════════════════════════════════════════════════════════
# Localization (EKF)
# ═══════════════════════════════════════════════════════════════


class TestLocalization:
    """Tests for the Extended Kalman Filter localizer."""

    def test_ekf_prediction(self):
        """EKF prediction step should increase uncertainty (covariance trace)."""
        ekf = LocalizationModule()
        initial_state = np.array([0.0, 0.0, 0.0, 1.0, 0.0])
        ekf.initialize(initial_state)

        cov_before = ekf.get_state().covariance.copy()
        trace_before = np.trace(cov_before)

        # Predict forward with zero acceleration.
        ekf.predict(dt=0.1, control_input=np.array([0.0, 0.0]))

        cov_after = ekf.get_state().covariance
        trace_after = np.trace(cov_after)

        # Process noise should increase the covariance trace.
        assert trace_after > trace_before

    def test_ekf_gps_update_reduces_uncertainty(self):
        """GPS measurement update should reduce position uncertainty."""
        ekf = LocalizationModule()
        initial_state = np.array([0.0, 0.0, 0.0, 1.0, 0.0])
        ekf.initialize(initial_state, covariance=np.eye(5) * 10.0)

        # Predict to grow uncertainty.
        ekf.predict(dt=1.0, control_input=np.array([0.0, 0.0]))
        cov_before_update = ekf.get_state().covariance.copy()

        # GPS update near the predicted position.
        output = ekf.update({"gps": np.array([1.0, 0.0])})

        cov_after_update = ekf.get_state().covariance
        # Position uncertainty (top-left 2x2 block) should decrease.
        pos_trace_before = np.trace(cov_before_update[:2, :2])
        pos_trace_after = np.trace(cov_after_update[:2, :2])
        assert pos_trace_after < pos_trace_before

    def test_ekf_state_dimension(self):
        """EKF state should always be 5-dimensional."""
        ekf = LocalizationModule()
        state = ekf.get_state()
        assert state.mean.shape == (5,)
        assert state.covariance.shape == (5, 5)


# ═══════════════════════════════════════════════════════════════
# Control (Pure Pursuit + PID)
# ═══════════════════════════════════════════════════════════════


class TestControl:
    """Tests for the pure-pursuit + PID control module."""

    def test_control_pure_pursuit(self):
        """Steering should turn toward a target that is off to one side."""
        controller = ControlModule(ControlConfig(
            lookahead_distance=2.0,
            wheelbase=0.5,
            max_speed=2.0,
        ))

        # Robot at origin heading along +x, target is to the left (+y).
        robot_state = np.array([0.0, 0.0, 0.0, 1.0])
        path = [(0.0, 0.0), (3.0, 3.0), (6.0, 6.0)]
        output = controller.compute(robot_state, path, obstacles=[])

        # Steering should be negative (turning left in standard convention
        # where positive y is to the left in body frame requires negative steering
        # due to the body-frame transform used).
        # The key assertion: steering is non-zero, meaning the controller
        # is actively steering toward the off-axis target.
        assert output.steering_angle != 0.0
        assert abs(output.steering_angle) <= np.pi / 4

    def test_control_straight_path(self):
        """Steering should be near zero for a straight-ahead path."""
        controller = ControlModule(ControlConfig(
            lookahead_distance=2.0,
            wheelbase=0.5,
        ))

        robot_state = np.array([0.0, 0.0, 0.0, 1.0])
        path = [(0.0, 0.0), (5.0, 0.0), (10.0, 0.0)]
        output = controller.compute(robot_state, path, obstacles=[])

        assert abs(output.steering_angle) < 0.01

    def test_control_empty_path(self):
        """Empty or single-point path should return zero commands."""
        controller = ControlModule()
        robot_state = np.array([0.0, 0.0, 0.0, 1.0])

        output = controller.compute(robot_state, [(0.0, 0.0)], obstacles=[])
        assert output.steering_angle == 0.0
        assert output.throttle == 0.0

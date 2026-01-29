"""
Physically-motivated sensor simulation models for V&V testing.

Each sensor model inherits from ``SensorModel`` and produces
``SensorReading`` instances that carry a numpy data payload,
a noise level estimate, and a validity flag.  Noise parameters
are drawn from the literature for typical automotive / mobile-robot
grade hardware.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from robotics_vv.core.robot import RobotState
from robotics_vv.core.world import LightingCondition, World


# ---------------------------------------------------------------------------
# Reading container
# ---------------------------------------------------------------------------

@dataclass
class SensorReading:
    """Container for a single sensor measurement.

    Attributes:
        timestamp: Simulation time of the reading (s).
        data: Numpy array holding the measurement values.
        noise_level: Scalar estimate of the RMS noise magnitude.
        is_valid: False when the sensor has detected an internal fault
                  or the measurement should be rejected.
    """
    timestamp: float
    data: np.ndarray
    noise_level: float
    is_valid: bool = True


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------

class SensorModel(abc.ABC):
    """Abstract sensor model.

    Subclasses must implement ``sample`` and ``get_noise_covariance``.
    """

    @abc.abstractmethod
    def sample(self, robot_state: RobotState, world: World) -> SensorReading:
        """Generate one sensor reading given the current state and world.

        Args:
            robot_state: Current kinematic state of the robot.
            world: The simulation world (occupancy grid, conditions, etc.).

        Returns:
            A ``SensorReading``.
        """

    @abc.abstractmethod
    def get_noise_covariance(self) -> np.ndarray:
        """Return the nominal measurement noise covariance matrix.

        The matrix size matches the dimensionality of ``SensorReading.data``.
        """


# ---------------------------------------------------------------------------
# Lidar
# ---------------------------------------------------------------------------

class LidarSensor(SensorModel):
    """2-D scanning lidar.

    Casts *num_beams* rays uniformly over *angular_fov* and returns an
    array of ranges.  Each range is corrupted by zero-mean Gaussian noise.
    Beams that exceed *max_range* are reported as *max_range*.

    Ray-casting is performed against the occupancy grid using a simple
    DDA (Digital Differential Analyser) algorithm.

    Parameters:
        num_beams: Number of lidar beams.
        max_range: Maximum measurable range (m).
        angular_fov: Total field of view (rad).  Beams span
                     [-fov/2, +fov/2] relative to the robot heading.
        range_noise_std: Standard deviation of range noise (m).
        seed: Optional RNG seed.
    """

    def __init__(
        self,
        num_beams: int = 180,
        max_range: float = 30.0,
        angular_fov: float = np.pi,
        range_noise_std: float = 0.02,
        seed: Optional[int] = None,
    ) -> None:
        self.num_beams = num_beams
        self.max_range = max_range
        self.angular_fov = angular_fov
        self.range_noise_std = range_noise_std
        self._rng = np.random.default_rng(seed)

        # Pre-compute beam angles relative to heading.
        if num_beams == 1:
            self._beam_offsets = np.array([0.0])
        else:
            self._beam_offsets = np.linspace(
                -angular_fov / 2, angular_fov / 2, num_beams
            )

    def sample(self, robot_state: RobotState, world: World) -> SensorReading:
        ranges = np.empty(self.num_beams, dtype=np.float64)
        res = world.config.grid_resolution

        for i, offset in enumerate(self._beam_offsets):
            angle = robot_state.theta + offset
            ranges[i] = self._cast_ray(
                robot_state.x, robot_state.y, angle, world, res
            )

        # Add Gaussian noise and clamp.
        noise = self._rng.normal(0.0, self.range_noise_std, size=self.num_beams)
        ranges = np.clip(ranges + noise, 0.0, self.max_range)

        return SensorReading(
            timestamp=robot_state.timestamp,
            data=ranges,
            noise_level=self.range_noise_std,
            is_valid=True,
        )

    def get_noise_covariance(self) -> np.ndarray:
        return np.eye(self.num_beams) * self.range_noise_std ** 2

    # -- internal ---------------------------------------------------------

    def _cast_ray(
        self, ox: float, oy: float, angle: float, world: World, res: float
    ) -> float:
        """DDA ray-cast against the occupancy grid.

        Returns the distance to the first occupied cell, or *max_range*.
        """
        dx = np.cos(angle)
        dy = np.sin(angle)

        # Step through grid cells.
        step = res * 0.5  # half-cell steps for accuracy
        t = 0.0
        while t < self.max_range:
            t += step
            px = ox + dx * t
            py = oy + dy * t
            if not world.in_bounds(px, py):
                return t  # hit boundary
            if world.is_occupied(px, py):
                return t
        return self.max_range


# ---------------------------------------------------------------------------
# IMU
# ---------------------------------------------------------------------------

class IMUSensor(SensorModel):
    """Inertial measurement unit (accelerometer + gyroscope).

    Returns a 3-element vector ``[ax, ay, omega]`` in the body frame.
    The model includes:

    * Additive white Gaussian noise (AWGN).
    * Slowly-drifting bias modelled as a random walk (Wiener process)
      whose increments have standard deviation ``bias_drift_std * sqrt(dt)``.

    Parameters:
        accel_noise_std: Accelerometer white-noise density (m/s^2).
        gyro_noise_std: Gyroscope white-noise density (rad/s).
        accel_bias_drift_std: Accelerometer bias instability (m/s^2 / sqrt(s)).
        gyro_bias_drift_std: Gyroscope bias instability (rad/s / sqrt(s)).
        dt: Nominal sample period used for bias random walk (s).
        seed: Optional RNG seed.
    """

    def __init__(
        self,
        accel_noise_std: float = 0.05,
        gyro_noise_std: float = 0.005,
        accel_bias_drift_std: float = 0.001,
        gyro_bias_drift_std: float = 0.0001,
        dt: float = 0.01,
        seed: Optional[int] = None,
    ) -> None:
        self.accel_noise_std = accel_noise_std
        self.gyro_noise_std = gyro_noise_std
        self.accel_bias_drift_std = accel_bias_drift_std
        self.gyro_bias_drift_std = gyro_bias_drift_std
        self.dt = dt
        self._rng = np.random.default_rng(seed)

        # Running bias state.
        self._accel_bias = np.zeros(2)
        self._gyro_bias = 0.0

    def sample(self, robot_state: RobotState, world: World) -> SensorReading:
        # Update bias random walk.
        sqrt_dt = np.sqrt(self.dt)
        self._accel_bias += self._rng.normal(
            0.0, self.accel_bias_drift_std * sqrt_dt, size=2
        )
        self._gyro_bias += self._rng.normal(
            0.0, self.gyro_bias_drift_std * sqrt_dt
        )

        # True values in body frame (simplified: assume vx,vy ~ body).
        # For a non-slipping bicycle model the lateral acceleration is
        # centripetal: a_y = v * omega.  Longitudinal accel is approximated
        # as zero (constant speed between steps).
        speed = robot_state.speed()
        true_ax = 0.0
        true_ay = speed * robot_state.omega
        true_omega = robot_state.omega

        ax = true_ax + self._accel_bias[0] + self._rng.normal(0.0, self.accel_noise_std)
        ay = true_ay + self._accel_bias[1] + self._rng.normal(0.0, self.accel_noise_std)
        omega = true_omega + self._gyro_bias + self._rng.normal(0.0, self.gyro_noise_std)

        data = np.array([ax, ay, omega])
        noise_level = float(np.sqrt(self.accel_noise_std ** 2 + self.gyro_noise_std ** 2))

        return SensorReading(
            timestamp=robot_state.timestamp,
            data=data,
            noise_level=noise_level,
            is_valid=True,
        )

    def get_noise_covariance(self) -> np.ndarray:
        return np.diag([
            self.accel_noise_std ** 2,
            self.accel_noise_std ** 2,
            self.gyro_noise_std ** 2,
        ])


# ---------------------------------------------------------------------------
# GPS
# ---------------------------------------------------------------------------

class GPSSensor(SensorModel):
    """Global positioning sensor with multipath error model.

    Returns a 2-element vector ``[x, y]`` in the world frame.

    The noise model combines:

    * Baseline Gaussian noise with standard deviation *noise_std*.
    * Occasional multipath errors: with probability *multipath_prob*
      a large offset (drawn from a uniform distribution up to
      *multipath_magnitude*) is added to the position.

    The sensor can be globally disabled via the ``denied`` flag to
    simulate GPS-denied environments (tunnels, indoor, jamming).

    Parameters:
        noise_std: Baseline position noise (m).
        multipath_prob: Per-sample probability of a multipath event.
        multipath_magnitude: Maximum multipath offset (m).
        denied: If True, all readings are marked invalid.
        seed: Optional RNG seed.
    """

    def __init__(
        self,
        noise_std: float = 1.5,
        multipath_prob: float = 0.02,
        multipath_magnitude: float = 15.0,
        denied: bool = False,
        seed: Optional[int] = None,
    ) -> None:
        self.noise_std = noise_std
        self.multipath_prob = multipath_prob
        self.multipath_magnitude = multipath_magnitude
        self.denied = denied
        self._rng = np.random.default_rng(seed)

    def sample(self, robot_state: RobotState, world: World) -> SensorReading:
        if self.denied:
            return SensorReading(
                timestamp=robot_state.timestamp,
                data=np.array([np.nan, np.nan]),
                noise_level=float("inf"),
                is_valid=False,
            )

        pos = np.array([robot_state.x, robot_state.y])

        # Baseline noise.
        noise = self._rng.normal(0.0, self.noise_std, size=2)

        # Multipath.
        if self._rng.random() < self.multipath_prob:
            angle = self._rng.uniform(0.0, 2 * np.pi)
            magnitude = self._rng.uniform(0.0, self.multipath_magnitude)
            noise += magnitude * np.array([np.cos(angle), np.sin(angle)])

        data = pos + noise
        return SensorReading(
            timestamp=robot_state.timestamp,
            data=data,
            noise_level=self.noise_std,
            is_valid=True,
        )

    def get_noise_covariance(self) -> np.ndarray:
        return np.eye(2) * self.noise_std ** 2


# ---------------------------------------------------------------------------
# Camera (object detection)
# ---------------------------------------------------------------------------

class CameraSensor(SensorModel):
    """Simulated monocular camera producing object detections.

    Each obstacle cell within *max_range* that is visible (unoccluded)
    is reported as a ``(bearing, range)`` pair.  The model adds:

    * Bearing noise and range noise.
    * False negatives whose rate increases in poor lighting.
    * False positive detections at a configurable rate.

    The ``data`` field of the returned ``SensorReading`` is a 2-D array
    of shape ``(N, 2)`` where each row is ``[bearing_rad, range_m]``.
    If there are no detections the array has shape ``(0, 2)``.

    Parameters:
        max_range: Maximum detection range (m).
        bearing_noise_std: Bearing noise standard deviation (rad).
        range_noise_std: Range noise standard deviation (m).
        false_positive_rate: Expected number of false positives per frame.
        base_false_negative_rate: Miss rate under ideal (DAY) lighting.
        angular_fov: Horizontal field of view (rad).
        seed: Optional RNG seed.
    """

    # Lighting multipliers for the false-negative rate.
    _LIGHTING_FN_MULTIPLIER = {
        LightingCondition.DAY: 1.0,
        LightingCondition.DUSK: 2.0,
        LightingCondition.NIGHT: 4.0,
    }

    def __init__(
        self,
        max_range: float = 40.0,
        bearing_noise_std: float = 0.02,
        range_noise_std: float = 1.0,
        false_positive_rate: float = 0.1,
        base_false_negative_rate: float = 0.05,
        angular_fov: float = np.pi / 2,
        seed: Optional[int] = None,
    ) -> None:
        self.max_range = max_range
        self.bearing_noise_std = bearing_noise_std
        self.range_noise_std = range_noise_std
        self.false_positive_rate = false_positive_rate
        self.base_false_negative_rate = base_false_negative_rate
        self.angular_fov = angular_fov
        self._rng = np.random.default_rng(seed)

    def sample(self, robot_state: RobotState, world: World) -> SensorReading:
        fn_mult = self._LIGHTING_FN_MULTIPLIER.get(
            world.config.lighting, 1.0
        )
        fn_rate = min(self.base_false_negative_rate * fn_mult, 0.95)

        detections: List[Tuple[float, float]] = []
        res = world.config.grid_resolution
        rx, ry, theta = robot_state.x, robot_state.y, robot_state.theta

        # Scan obstacle cells within range.
        half_fov = self.angular_fov / 2
        search_cells = int(np.ceil(self.max_range / res))
        r0, c0 = world.world_to_grid(rx, ry)

        for dr in range(-search_cells, search_cells + 1):
            for dc in range(-search_cells, search_cells + 1):
                r, c = r0 + dr, c0 + dc
                if r < 0 or r >= world.rows or c < 0 or c >= world.cols:
                    continue
                if world.grid[r, c] == 0:
                    continue

                ox, oy = world.grid_to_world(r, c)
                dx, dy = ox - rx, oy - ry
                dist = np.hypot(dx, dy)
                if dist > self.max_range or dist < 0.1:
                    continue

                bearing = np.arctan2(dy, dx) - theta
                # Normalise to (-pi, pi].
                bearing = (bearing + np.pi) % (2 * np.pi) - np.pi
                if abs(bearing) > half_fov:
                    continue

                # False negative check.
                if self._rng.random() < fn_rate:
                    continue

                noisy_bearing = bearing + self._rng.normal(0.0, self.bearing_noise_std)
                noisy_range = dist + self._rng.normal(0.0, self.range_noise_std)
                detections.append((noisy_bearing, max(noisy_range, 0.0)))

        # False positives (Poisson-distributed count).
        num_fp = self._rng.poisson(self.false_positive_rate)
        for _ in range(num_fp):
            fp_bearing = self._rng.uniform(-half_fov, half_fov)
            fp_range = self._rng.uniform(1.0, self.max_range)
            detections.append((fp_bearing, fp_range))

        if detections:
            data = np.array(detections, dtype=np.float64)
        else:
            data = np.empty((0, 2), dtype=np.float64)

        return SensorReading(
            timestamp=robot_state.timestamp,
            data=data,
            noise_level=float(np.sqrt(
                self.bearing_noise_std ** 2 + self.range_noise_std ** 2
            )),
            is_valid=True,
        )

    def get_noise_covariance(self) -> np.ndarray:
        return np.diag([self.bearing_noise_std ** 2, self.range_noise_std ** 2])


# ---------------------------------------------------------------------------
# Wheel encoder
# ---------------------------------------------------------------------------

class EncoderSensor(SensorModel):
    """Differential wheel encoder (left / right).

    Returns a 2-element vector ``[v_left, v_right]`` in m/s.
    The model includes:

    * Per-wheel scale factor error (systematic, constant per instance)
      drawn from ``1 + N(0, scale_factor_std)``.
    * Additive white Gaussian noise.

    Parameters:
        track_width: Distance between left and right wheels (m).
        ticks_per_rev: Encoder resolution (used only for quantisation
                       noise estimate; actual output is continuous).
        wheel_radius: Nominal wheel radius (m).
        noise_std: Additive velocity noise (m/s).
        scale_factor_std: 1-sigma of the per-wheel scale factor error.
        seed: Optional RNG seed.
    """

    def __init__(
        self,
        track_width: float = 1.2,
        ticks_per_rev: int = 4096,
        wheel_radius: float = 0.3,
        noise_std: float = 0.01,
        scale_factor_std: float = 0.005,
        seed: Optional[int] = None,
    ) -> None:
        self.track_width = track_width
        self.ticks_per_rev = ticks_per_rev
        self.wheel_radius = wheel_radius
        self.noise_std = noise_std
        self.scale_factor_std = scale_factor_std
        self._rng = np.random.default_rng(seed)

        # Draw per-wheel scale factors once at construction.
        self._scale_left = 1.0 + self._rng.normal(0.0, scale_factor_std)
        self._scale_right = 1.0 + self._rng.normal(0.0, scale_factor_std)

    def sample(self, robot_state: RobotState, world: World) -> SensorReading:
        speed = robot_state.speed()
        omega = robot_state.omega

        # Differential drive kinematics:
        #   v = (v_r + v_l) / 2
        #   omega = (v_r - v_l) / track_width
        true_v_left = speed - omega * self.track_width / 2
        true_v_right = speed + omega * self.track_width / 2

        v_left = (
            true_v_left * self._scale_left
            + self._rng.normal(0.0, self.noise_std)
        )
        v_right = (
            true_v_right * self._scale_right
            + self._rng.normal(0.0, self.noise_std)
        )

        data = np.array([v_left, v_right])
        return SensorReading(
            timestamp=robot_state.timestamp,
            data=data,
            noise_level=self.noise_std,
            is_valid=True,
        )

    def get_noise_covariance(self) -> np.ndarray:
        return np.eye(2) * self.noise_std ** 2

"""
Robot state and kinematic model for V&V simulation.

Provides a bicycle-model robot with subsystem health tracking
and a ring-buffer state history for trajectory analysis.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np


class SubsystemStatus(enum.Enum):
    """Health status of a robot subsystem."""
    NOMINAL = "nominal"
    DEGRADED = "degraded"
    FAILED = "failed"


@dataclass
class RobotState:
    """Snapshot of a robot's kinematic state at a point in time.

    Attributes:
        x: Position x in metres (world frame).
        y: Position y in metres (world frame).
        theta: Heading angle in radians, measured counter-clockwise from +x.
        vx: Velocity component along x in m/s (world frame).
        vy: Velocity component along y in m/s (world frame).
        omega: Yaw rate in rad/s.
        timestamp: Simulation time in seconds.
    """
    x: float = 0.0
    y: float = 0.0
    theta: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    omega: float = 0.0
    timestamp: float = 0.0

    def position(self) -> np.ndarray:
        """Return position as a 2-element numpy array."""
        return np.array([self.x, self.y])

    def speed(self) -> float:
        """Return scalar speed."""
        return float(np.hypot(self.vx, self.vy))

    def copy(self) -> RobotState:
        """Return a shallow copy."""
        return RobotState(
            x=self.x, y=self.y, theta=self.theta,
            vx=self.vx, vy=self.vy, omega=self.omega,
            timestamp=self.timestamp,
        )


class Robot:
    """Bicycle-model robot with subsystem health tracking.

    The kinematic bicycle model assumes rear-axle reference and
    no-slip conditions.  The state is integrated with forward Euler.

    Parameters:
        wheelbase: Distance between front and rear axles (m).
        max_speed: Maximum linear speed (m/s).
        max_steering_angle: Maximum absolute steering angle (rad).
        collision_radius: Bounding circle radius for collision checks (m).
        history_size: Number of past states to keep in the ring buffer.
        initial_state: Optional starting state.
    """

    def __init__(
        self,
        wheelbase: float = 2.5,
        max_speed: float = 15.0,
        max_steering_angle: float = np.pi / 4,
        collision_radius: float = 1.5,
        history_size: int = 1000,
        initial_state: Optional[RobotState] = None,
    ) -> None:
        self.wheelbase = wheelbase
        self.max_speed = max_speed
        self.max_steering_angle = max_steering_angle
        self.collision_radius = collision_radius

        self.state = initial_state.copy() if initial_state else RobotState()

        # Ring buffer for state history.
        self._history_size = history_size
        self._history: List[RobotState] = []
        self._history_index: int = 0
        self._history_full: bool = False

        # Subsystem health map.
        self.health: Dict[str, SubsystemStatus] = {
            "perception": SubsystemStatus.NOMINAL,
            "localization": SubsystemStatus.NOMINAL,
            "planning": SubsystemStatus.NOMINAL,
            "control": SubsystemStatus.NOMINAL,
        }

        # Push initial state into history.
        self._push_state(self.state.copy())

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def step(self, dt: float, steering: float, throttle: float) -> RobotState:
        """Advance the robot one time-step using the bicycle model.

        Args:
            dt: Time-step duration in seconds (must be > 0).
            steering: Desired steering angle in radians.  Clamped to
                      [-max_steering_angle, max_steering_angle].
            throttle: Desired longitudinal speed as a fraction of
                      ``max_speed`` in [-1, 1].  Negative values
                      correspond to reverse.

        Returns:
            The updated ``RobotState`` after integration.
        """
        if dt <= 0:
            raise ValueError(f"dt must be positive, got {dt}")

        # Clamp inputs.
        steering = float(np.clip(steering, -self.max_steering_angle, self.max_steering_angle))
        throttle = float(np.clip(throttle, -1.0, 1.0))

        speed = throttle * self.max_speed

        # Bicycle model kinematics (rear-axle reference).
        theta = self.state.theta
        omega = speed * np.tan(steering) / self.wheelbase

        # Forward Euler integration.
        self.state.x += speed * np.cos(theta) * dt
        self.state.y += speed * np.sin(theta) * dt
        self.state.theta += omega * dt

        # Normalise heading to (-pi, pi].
        self.state.theta = float(
            (self.state.theta + np.pi) % (2 * np.pi) - np.pi
        )

        self.state.vx = speed * np.cos(self.state.theta)
        self.state.vy = speed * np.sin(self.state.theta)
        self.state.omega = omega
        self.state.timestamp += dt

        self._push_state(self.state.copy())
        return self.state.copy()

    def get_history(self) -> List[RobotState]:
        """Return the state history in chronological order.

        Returns:
            List of ``RobotState`` from oldest to newest, up to
            ``history_size`` entries.
        """
        if self._history_full:
            return (
                self._history[self._history_index:]
                + self._history[: self._history_index]
            )
        return list(self._history)

    def set_subsystem_status(
        self, subsystem: str, status: SubsystemStatus
    ) -> None:
        """Set the health status of a named subsystem.

        Args:
            subsystem: One of 'perception', 'localization', 'planning',
                       'control'.
            status: New ``SubsystemStatus`` value.

        Raises:
            KeyError: If *subsystem* is not a known subsystem name.
        """
        if subsystem not in self.health:
            raise KeyError(
                f"Unknown subsystem '{subsystem}'. "
                f"Valid names: {list(self.health.keys())}"
            )
        self.health[subsystem] = status

    def is_operational(self) -> bool:
        """Return True if no subsystem is in FAILED state."""
        return all(s != SubsystemStatus.FAILED for s in self.health.values())

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _push_state(self, state: RobotState) -> None:
        """Append a state to the ring buffer."""
        if len(self._history) < self._history_size:
            self._history.append(state)
        else:
            self._history[self._history_index] = state
            self._history_full = True
        self._history_index = (self._history_index + 1) % self._history_size

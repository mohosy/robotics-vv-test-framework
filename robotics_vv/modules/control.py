"""Control module with pure-pursuit path tracking and PID speed control."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np


@dataclass
class PIDGains:
    """PID controller gains."""

    kp: float = 1.0
    ki: float = 0.1
    kd: float = 0.05


@dataclass
class SlowdownFactors:
    """Multiplicative speed reduction factors (0-1)."""

    obstacle_proximity: float = 0.3
    curvature: float = 0.5
    goal_approach: float = 0.4


@dataclass
class ControlConfig:
    """Tunable parameters for the control module."""

    lookahead_distance: float = 2.0
    max_speed: float = 2.0
    min_speed: float = 0.1
    max_steering_angle: float = np.pi / 4
    wheelbase: float = 0.5
    pid_gains: PIDGains = field(default_factory=PIDGains)
    slowdown_factors: SlowdownFactors = field(default_factory=SlowdownFactors)
    obstacle_slowdown_distance: float = 3.0
    goal_slowdown_distance: float = 2.0
    curvature_window: int = 5
    anti_windup_limit: float = 5.0
    dt: float = 0.05


@dataclass
class ControlOutput:
    """Output of one control cycle."""

    steering_angle: float
    throttle: float
    is_emergency_stop: bool
    tracking_error: float


class ControlModule:
    """Pure-pursuit path follower combined with a PID speed controller.

    The module computes a steering angle via geometric pure-pursuit and a
    throttle command via PID control with anti-windup.  Speed is profiled to
    slow down near obstacles, tight curves, and the goal.
    """

    def __init__(self, config: Optional[ControlConfig] = None) -> None:
        self.config = config or ControlConfig()
        self._integral_error: float = 0.0
        self._prev_speed_error: float = 0.0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def compute(
        self,
        robot_state: np.ndarray,
        path: List[Tuple[float, float]],
        obstacles: List[Tuple[float, float, float]],
    ) -> ControlOutput:
        """Compute steering and throttle commands.

        Args:
            robot_state: ``[x, y, theta, v]`` current robot state.
            path: Ordered list of ``(x, y)`` waypoints to follow.
            obstacles: ``(x, y, radius)`` detected obstacles.

        Returns:
            ``ControlOutput`` with steering, throttle, and diagnostics.
        """
        cfg = self.config

        if len(path) < 2:
            return ControlOutput(
                steering_angle=0.0,
                throttle=0.0,
                is_emergency_stop=False,
                tracking_error=0.0,
            )

        x, y, theta, v = robot_state[0], robot_state[1], robot_state[2], robot_state[3]
        position = np.array([x, y])

        # Find closest point on path for tracking error
        path_arr = np.array(path)
        dists = np.linalg.norm(path_arr - position, axis=1)
        closest_idx = int(np.argmin(dists))
        tracking_error = float(dists[closest_idx])

        # Pure pursuit: find lookahead point
        lookahead_pt, la_idx = self._find_lookahead(position, path_arr, closest_idx)

        # Steering via pure pursuit geometry
        steering = self._pure_pursuit_steering(x, y, theta, lookahead_pt)

        # Desired speed profile
        desired_speed = self._compute_desired_speed(
            position, path_arr, la_idx, obstacles
        )

        # PID throttle
        throttle = self._pid_speed(v, desired_speed)

        return ControlOutput(
            steering_angle=steering,
            throttle=throttle,
            is_emergency_stop=False,
            tracking_error=tracking_error,
        )

    def reset(self) -> None:
        """Reset integrator state."""
        self._integral_error = 0.0
        self._prev_speed_error = 0.0

    # ------------------------------------------------------------------
    # Pure pursuit
    # ------------------------------------------------------------------

    def _find_lookahead(
        self,
        position: np.ndarray,
        path: np.ndarray,
        closest_idx: int,
    ) -> Tuple[np.ndarray, int]:
        """Walk along the path from ``closest_idx`` to find the lookahead point."""
        la = self.config.lookahead_distance
        for i in range(closest_idx, len(path)):
            if np.linalg.norm(path[i] - position) >= la:
                return path[i], i
        return path[-1], len(path) - 1

    def _pure_pursuit_steering(
        self, x: float, y: float, theta: float, target: np.ndarray
    ) -> float:
        """Compute steering angle using the pure-pursuit arc geometry."""
        cfg = self.config
        dx = target[0] - x
        dy = target[1] - y
        # Transform to robot frame
        local_x = dx * np.cos(theta) + dy * np.sin(theta)
        local_y = -dx * np.sin(theta) + dy * np.cos(theta)

        ld_sq = local_x ** 2 + local_y ** 2
        if ld_sq < 1e-9:
            return 0.0

        curvature = 2.0 * local_y / ld_sq
        steering = np.arctan(curvature * cfg.wheelbase)
        return float(np.clip(steering, -cfg.max_steering_angle, cfg.max_steering_angle))

    # ------------------------------------------------------------------
    # Speed profiling
    # ------------------------------------------------------------------

    def _compute_desired_speed(
        self,
        position: np.ndarray,
        path: np.ndarray,
        lookahead_idx: int,
        obstacles: List[Tuple[float, float, float]],
    ) -> float:
        cfg = self.config
        sf = cfg.slowdown_factors
        speed = cfg.max_speed

        # Obstacle proximity slowdown
        for ox, oy, orad in obstacles:
            dist = float(np.hypot(position[0] - ox, position[1] - oy)) - orad
            if dist < cfg.obstacle_slowdown_distance:
                factor = max(dist / cfg.obstacle_slowdown_distance, sf.obstacle_proximity)
                speed = min(speed, cfg.max_speed * factor)

        # Curvature slowdown
        w = cfg.curvature_window
        if lookahead_idx + w < len(path) and lookahead_idx >= w:
            segment = path[lookahead_idx - w : lookahead_idx + w]
            if len(segment) >= 3:
                diffs = np.diff(segment, axis=0)
                angles = np.arctan2(diffs[:, 1], diffs[:, 0])
                angle_changes = np.abs(np.diff(angles))
                max_curvature = float(np.max(angle_changes)) if len(angle_changes) > 0 else 0.0
                if max_curvature > 0.1:
                    factor = max(1.0 - max_curvature, sf.curvature)
                    speed = min(speed, cfg.max_speed * factor)

        # Goal approach slowdown
        goal_dist = float(np.linalg.norm(path[-1] - position))
        if goal_dist < cfg.goal_slowdown_distance:
            factor = max(goal_dist / cfg.goal_slowdown_distance, sf.goal_approach)
            speed = min(speed, cfg.max_speed * factor)

        return max(speed, cfg.min_speed)

    # ------------------------------------------------------------------
    # PID speed controller
    # ------------------------------------------------------------------

    def _pid_speed(self, current_speed: float, desired_speed: float) -> float:
        cfg = self.config
        g = cfg.pid_gains
        error = desired_speed - current_speed

        self._integral_error += error * cfg.dt
        # Anti-windup clamp
        self._integral_error = float(
            np.clip(self._integral_error, -cfg.anti_windup_limit, cfg.anti_windup_limit)
        )

        derivative = (error - self._prev_speed_error) / cfg.dt if cfg.dt > 0 else 0.0
        self._prev_speed_error = error

        output = g.kp * error + g.ki * self._integral_error + g.kd * derivative
        return float(np.clip(output, -1.0, 1.0))

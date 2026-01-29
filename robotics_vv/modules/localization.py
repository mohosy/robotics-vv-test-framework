"""Localization module implementing an Extended Kalman Filter for robot pose estimation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class EKFState:
    """Internal EKF state representation."""

    mean: np.ndarray  # [x, y, theta, v, omega]
    covariance: np.ndarray  # 5x5
    mahalanobis_distance: float = 0.0
    nees: float = 0.0


@dataclass
class LocalizationOutput:
    """Output of one localization cycle."""

    estimated_pose: np.ndarray  # [x, y, theta]
    velocity: np.ndarray  # [v, omega]
    covariance: np.ndarray  # 5x5
    is_gps_denied: bool
    confidence: float
    mahalanobis_distance: float
    nees: float


@dataclass
class LocalizationConfig:
    """Tunable parameters for the EKF localizer."""

    process_noise_pos: float = 0.01
    process_noise_theta: float = 0.005
    process_noise_v: float = 0.1
    process_noise_omega: float = 0.05

    gps_noise_xy: float = 0.5
    imu_noise_theta: float = 0.02
    imu_noise_omega: float = 0.01
    encoder_noise_v: float = 0.05

    innovation_gate_sigma: float = 5.0
    gps_timeout: float = 2.0
    gps_denied_inflation: float = 5.0

    min_covariance: float = 1e-6
    max_covariance: float = 1e4


class LocalizationModule:
    """Extended Kalman Filter for 2-D robot localization.

    State vector: ``[x, y, theta, v, omega]``

    Supports GPS, IMU, and wheel-encoder measurements.  Automatically detects
    GPS-denied conditions and falls back to dead reckoning with inflated
    uncertainty.
    """

    STATE_DIM = 5

    def __init__(self, config: Optional[LocalizationConfig] = None) -> None:
        self.config = config or LocalizationConfig()
        self._state = EKFState(
            mean=np.zeros(self.STATE_DIM),
            covariance=np.eye(self.STATE_DIM) * 1.0,
        )
        self._last_gps_time: Optional[float] = None
        self._current_time: float = 0.0
        self._is_gps_denied: bool = False
        self._innovation_history: List[float] = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def initialize(self, state: np.ndarray, covariance: Optional[np.ndarray] = None) -> None:
        """Set the initial EKF state."""
        assert state.shape == (self.STATE_DIM,)
        cov = covariance if covariance is not None else np.eye(self.STATE_DIM) * 0.1
        self._state = EKFState(mean=state.copy(), covariance=cov.copy())

    def predict(self, dt: float, control_input: np.ndarray) -> EKFState:
        """Propagate the state forward using the kinematic motion model.

        Args:
            dt: Time step in seconds.
            control_input: ``[a, alpha]`` — linear acceleration and angular
                acceleration commands.

        Returns:
            Updated ``EKFState`` after prediction.
        """
        if dt <= 0:
            return self._state

        x, y, theta, v, omega = self._state.mean
        a, alpha = control_input[0], control_input[1]

        # Predicted state
        x_pred = x + v * np.cos(theta) * dt
        y_pred = y + v * np.sin(theta) * dt
        theta_pred = theta + omega * dt
        v_pred = v + a * dt
        omega_pred = omega + alpha * dt
        theta_pred = self._wrap_angle(theta_pred)

        self._state.mean = np.array([x_pred, y_pred, theta_pred, v_pred, omega_pred])

        # Jacobian of motion model w.r.t. state
        F = np.eye(self.STATE_DIM)
        F[0, 2] = -v * np.sin(theta) * dt
        F[0, 3] = np.cos(theta) * dt
        F[1, 2] = v * np.cos(theta) * dt
        F[1, 3] = np.sin(theta) * dt
        F[2, 4] = dt

        Q = self._process_noise(dt)

        self._state.covariance = F @ self._state.covariance @ F.T + Q
        self._enforce_covariance()

        # Inflate covariance when GPS-denied
        if self._is_gps_denied:
            c = self.config
            inflate = np.diag([c.gps_denied_inflation, c.gps_denied_inflation, 0, 0, 0])
            self._state.covariance += inflate * dt

        self._current_time += dt
        return self._state

    def update(self, sensor_readings: Dict[str, np.ndarray]) -> LocalizationOutput:
        """Incorporate sensor measurements.

        Args:
            sensor_readings: Dictionary that may contain:
                - ``"gps"``: ``[x, y]``
                - ``"imu"``: ``[theta, omega]``
                - ``"encoder"``: ``[v]``

        Returns:
            ``LocalizationOutput`` with the fused estimate.
        """
        if "gps" in sensor_readings:
            self._update_gps(sensor_readings["gps"])
            self._last_gps_time = self._current_time
            self._is_gps_denied = False
        else:
            self._check_gps_denied()

        if "imu" in sensor_readings:
            self._update_imu(sensor_readings["imu"])

        if "encoder" in sensor_readings:
            self._update_encoder(sensor_readings["encoder"])

        self._enforce_covariance()
        self._compute_consistency()

        confidence = self._compute_confidence()

        return LocalizationOutput(
            estimated_pose=self._state.mean[:3].copy(),
            velocity=self._state.mean[3:].copy(),
            covariance=self._state.covariance.copy(),
            is_gps_denied=self._is_gps_denied,
            confidence=confidence,
            mahalanobis_distance=self._state.mahalanobis_distance,
            nees=self._state.nees,
        )

    def get_state(self) -> EKFState:
        """Return a copy of the current internal state."""
        return EKFState(
            mean=self._state.mean.copy(),
            covariance=self._state.covariance.copy(),
            mahalanobis_distance=self._state.mahalanobis_distance,
            nees=self._state.nees,
        )

    # ------------------------------------------------------------------
    # Measurement updates
    # ------------------------------------------------------------------

    def _update_gps(self, z: np.ndarray) -> None:
        """GPS provides [x, y]."""
        H = np.zeros((2, self.STATE_DIM))
        H[0, 0] = 1.0
        H[1, 1] = 1.0
        R = np.eye(2) * self.config.gps_noise_xy ** 2
        self._ekf_update(z, H, R)

    def _update_imu(self, z: np.ndarray) -> None:
        """IMU provides [theta, omega]."""
        H = np.zeros((2, self.STATE_DIM))
        H[0, 2] = 1.0
        H[1, 4] = 1.0
        R = np.diag([self.config.imu_noise_theta ** 2, self.config.imu_noise_omega ** 2])

        innovation = z - H @ self._state.mean
        innovation[0] = self._wrap_angle(innovation[0])
        self._ekf_update_with_innovation(innovation, H, R)

    def _update_encoder(self, z: np.ndarray) -> None:
        """Encoder provides [v]."""
        H = np.zeros((1, self.STATE_DIM))
        H[0, 3] = 1.0
        R = np.array([[self.config.encoder_noise_v ** 2]])
        self._ekf_update(z, H, R)

    # ------------------------------------------------------------------
    # Core EKF math
    # ------------------------------------------------------------------

    def _ekf_update(self, z: np.ndarray, H: np.ndarray, R: np.ndarray) -> None:
        innovation = z - H @ self._state.mean
        self._ekf_update_with_innovation(innovation, H, R)

    def _ekf_update_with_innovation(
        self, innovation: np.ndarray, H: np.ndarray, R: np.ndarray
    ) -> None:
        S = H @ self._state.covariance @ H.T + R

        # Innovation gating
        try:
            S_inv = np.linalg.inv(S)
        except np.linalg.LinAlgError:
            return
        maha_sq = float(innovation @ S_inv @ innovation)
        gate = self.config.innovation_gate_sigma ** 2 * len(innovation)
        if maha_sq > gate:
            return

        K = self._state.covariance @ H.T @ S_inv
        self._state.mean = self._state.mean + K @ innovation
        self._state.mean[2] = self._wrap_angle(self._state.mean[2])
        I_KH = np.eye(self.STATE_DIM) - K @ H
        # Joseph form for numerical stability
        self._state.covariance = (
            I_KH @ self._state.covariance @ I_KH.T + K @ R @ K.T
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _process_noise(self, dt: float) -> np.ndarray:
        c = self.config
        return np.diag([
            c.process_noise_pos * dt ** 2,
            c.process_noise_pos * dt ** 2,
            c.process_noise_theta * dt ** 2,
            c.process_noise_v * dt,
            c.process_noise_omega * dt,
        ])

    def _check_gps_denied(self) -> None:
        if self._last_gps_time is None:
            self._is_gps_denied = True
            return
        if (self._current_time - self._last_gps_time) > self.config.gps_timeout:
            self._is_gps_denied = True

    def _enforce_covariance(self) -> None:
        """Ensure the covariance matrix stays symmetric and positive-definite."""
        P = self._state.covariance
        P = 0.5 * (P + P.T)
        eigvals, eigvecs = np.linalg.eigh(P)
        eigvals = np.clip(eigvals, self.config.min_covariance, self.config.max_covariance)
        self._state.covariance = eigvecs @ np.diag(eigvals) @ eigvecs.T

    def _compute_consistency(self) -> None:
        P = self._state.covariance
        try:
            P_inv = np.linalg.inv(P)
            self._state.nees = float(self._state.mean @ P_inv @ self._state.mean)
        except np.linalg.LinAlgError:
            self._state.nees = float("inf")
        self._state.mahalanobis_distance = np.sqrt(max(self._state.nees, 0.0))

    def _compute_confidence(self) -> float:
        trace = float(np.trace(self._state.covariance[:2, :2]))
        position_uncertainty = np.sqrt(trace)
        conf = float(np.exp(-0.5 * position_uncertainty))
        if self._is_gps_denied:
            conf *= 0.5
        return float(np.clip(conf, 0.0, 1.0))

    @staticmethod
    def _wrap_angle(angle: float) -> float:
        return float((angle + np.pi) % (2 * np.pi) - np.pi)

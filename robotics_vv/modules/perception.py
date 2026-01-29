"""Perception module for fusing lidar and camera sensor data into obstacle detections."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np


@dataclass
class PerceptionConfig:
    """Configuration for the perception pipeline."""

    detection_threshold: float = 0.6
    max_range: float = 50.0
    grid_resolution: float = 0.5
    grid_size: int = 200
    decay_rate: float = 0.05
    obstacle_min_log_odds: float = 1.0
    free_log_odds_update: float = -0.4
    occupied_log_odds_update: float = 0.85
    cluster_distance: float = 1.5
    min_cluster_size: int = 2
    history_horizon: float = 2.0


@dataclass
class PerceptionOutput:
    """Output produced by the perception module."""

    detected_obstacles: List[Tuple[float, float, float]]
    drivable_area_mask: np.ndarray
    confidence_score: float
    latency_ms: float
    timestamp: float


@dataclass
class _TrackedObstacle:
    x: float
    y: float
    radius: float
    last_seen: float
    hit_count: int = 1


class PerceptionModule:
    """Fuses lidar range data and camera detections using a log-odds occupancy grid.

    The module maintains an internal occupancy grid that is updated with every
    call to ``process``.  Obstacles are extracted by clustering occupied cells
    and tracking them over time with temporal decay.
    """

    def __init__(self, config: Optional[PerceptionConfig] = None) -> None:
        self.config = config or PerceptionConfig()
        c = self.config
        self._log_odds: np.ndarray = np.zeros(
            (c.grid_size, c.grid_size), dtype=np.float64
        )
        self._origin = np.array(
            [c.grid_size * c.grid_resolution / 2.0,
             c.grid_size * c.grid_resolution / 2.0]
        )
        self._obstacle_history: List[_TrackedObstacle] = []
        self._last_timestamp: float = 0.0
        self._latency_history: List[float] = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def process(
        self,
        lidar_reading: np.ndarray,
        camera_reading: List[Tuple[float, float, float]],
        robot_state: np.ndarray,
    ) -> PerceptionOutput:
        """Run one perception cycle.

        Args:
            lidar_reading: 1-D array of range values (metres) at uniformly
                spaced angles ``[0, 2*pi)``.
            camera_reading: List of ``(bearing_rad, distance, confidence)``
                tuples for each detected object from the camera pipeline.
            robot_state: ``[x, y, theta]`` of the robot in the world frame.

        Returns:
            A ``PerceptionOutput`` with detected obstacles, drivable area mask,
            and metadata.
        """
        t_start = time.perf_counter()
        now = time.time()

        self._apply_decay()
        self._integrate_lidar(lidar_reading, robot_state)
        self._integrate_camera(camera_reading, robot_state)

        obstacles = self._extract_obstacles(robot_state)
        self._update_history(obstacles, now)

        drivable = self._compute_drivable_mask()
        confidence = self._compute_confidence(lidar_reading, camera_reading)

        latency_ms = (time.perf_counter() - t_start) * 1000.0
        self._latency_history.append(latency_ms)
        self._last_timestamp = now

        return PerceptionOutput(
            detected_obstacles=[(o.x, o.y, o.radius) for o in self._obstacle_history],
            drivable_area_mask=drivable,
            confidence_score=confidence,
            latency_ms=latency_ms,
            timestamp=now,
        )

    def reset(self) -> None:
        """Clear internal state."""
        c = self.config
        self._log_odds = np.zeros((c.grid_size, c.grid_size), dtype=np.float64)
        self._obstacle_history.clear()
        self._latency_history.clear()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _world_to_grid(self, x: float, y: float) -> Tuple[int, int]:
        c = self.config
        gx = int((x + self._origin[0]) / c.grid_resolution)
        gy = int((y + self._origin[1]) / c.grid_resolution)
        gx = np.clip(gx, 0, c.grid_size - 1)
        gy = np.clip(gy, 0, c.grid_size - 1)
        return int(gx), int(gy)

    def _grid_to_world(self, gx: int, gy: int) -> Tuple[float, float]:
        c = self.config
        x = gx * c.grid_resolution - self._origin[0]
        y = gy * c.grid_resolution - self._origin[1]
        return float(x), float(y)

    def _apply_decay(self) -> None:
        self._log_odds *= (1.0 - self.config.decay_rate)

    def _integrate_lidar(self, ranges: np.ndarray, state: np.ndarray) -> None:
        c = self.config
        n_beams = len(ranges)
        if n_beams == 0:
            return
        angles = np.linspace(0.0, 2.0 * np.pi, n_beams, endpoint=False)
        rx, ry, rtheta = state[0], state[1], state[2]

        for i, (r, a) in enumerate(zip(ranges, angles)):
            if r <= 0 or r > c.max_range:
                continue
            world_angle = rtheta + a
            # Mark cells along the ray as free
            n_steps = max(int(r / c.grid_resolution), 1)
            for step in range(n_steps):
                d = step * c.grid_resolution
                wx = rx + d * np.cos(world_angle)
                wy = ry + d * np.sin(world_angle)
                gx, gy = self._world_to_grid(wx, wy)
                self._log_odds[gx, gy] += c.free_log_odds_update
            # Mark endpoint as occupied
            ex = rx + r * np.cos(world_angle)
            ey = ry + r * np.sin(world_angle)
            gx, gy = self._world_to_grid(ex, ey)
            self._log_odds[gx, gy] += c.occupied_log_odds_update

    def _integrate_camera(
        self,
        detections: List[Tuple[float, float, float]],
        state: np.ndarray,
    ) -> None:
        c = self.config
        rx, ry, rtheta = state[0], state[1], state[2]
        for bearing, distance, conf in detections:
            if distance <= 0 or distance > c.max_range or conf < 0.1:
                continue
            world_angle = rtheta + bearing
            wx = rx + distance * np.cos(world_angle)
            wy = ry + distance * np.sin(world_angle)
            gx, gy = self._world_to_grid(wx, wy)
            self._log_odds[gx, gy] += c.occupied_log_odds_update * conf

    def _extract_obstacles(
        self, robot_state: np.ndarray
    ) -> List[_TrackedObstacle]:
        """Cluster occupied cells into obstacles."""
        c = self.config
        occupied_mask = self._log_odds > c.obstacle_min_log_odds
        coords = np.argwhere(occupied_mask)
        if len(coords) == 0:
            return []

        # Simple greedy distance-based clustering
        visited = np.zeros(len(coords), dtype=bool)
        clusters: List[List[int]] = []
        threshold_cells = c.cluster_distance / c.grid_resolution

        for i in range(len(coords)):
            if visited[i]:
                continue
            cluster = [i]
            visited[i] = True
            queue = [i]
            while queue:
                ci = queue.pop()
                diffs = np.linalg.norm(
                    coords - coords[ci].astype(float), axis=1
                )
                neighbours = np.where((diffs < threshold_cells) & ~visited)[0]
                for ni in neighbours:
                    visited[ni] = True
                    cluster.append(int(ni))
                    queue.append(int(ni))
            clusters.append(cluster)

        obstacles: List[_TrackedObstacle] = []
        now = time.time()
        for cluster in clusters:
            if len(cluster) < c.min_cluster_size:
                continue
            cells = coords[cluster]
            world_pts = np.array(
                [self._grid_to_world(int(g[0]), int(g[1])) for g in cells]
            )
            cx, cy = float(world_pts[:, 0].mean()), float(world_pts[:, 1].mean())
            radius = float(np.max(np.linalg.norm(world_pts - [cx, cy], axis=1)))
            radius = max(radius, c.grid_resolution)
            obstacles.append(_TrackedObstacle(cx, cy, radius, now))
        return obstacles

    def _update_history(
        self, new_obstacles: List[_TrackedObstacle], now: float
    ) -> None:
        """Merge new detections into the tracked obstacle list and prune old ones."""
        c = self.config
        for obs in new_obstacles:
            matched = False
            for tracked in self._obstacle_history:
                dist = np.hypot(obs.x - tracked.x, obs.y - tracked.y)
                if dist < c.cluster_distance:
                    alpha = 0.7
                    tracked.x = alpha * obs.x + (1 - alpha) * tracked.x
                    tracked.y = alpha * obs.y + (1 - alpha) * tracked.y
                    tracked.radius = max(tracked.radius, obs.radius)
                    tracked.last_seen = now
                    tracked.hit_count += 1
                    matched = True
                    break
            if not matched:
                self._obstacle_history.append(obs)

        self._obstacle_history = [
            o for o in self._obstacle_history
            if (now - o.last_seen) < c.history_horizon
        ]

    def _compute_drivable_mask(self) -> np.ndarray:
        prob = 1.0 - 1.0 / (1.0 + np.exp(-self._log_odds))
        return (prob < (1.0 - self.config.detection_threshold)).astype(np.uint8)

    def _compute_confidence(
        self,
        lidar: np.ndarray,
        camera: List[Tuple[float, float, float]],
    ) -> float:
        lidar_valid = float(np.sum((lidar > 0) & (lidar <= self.config.max_range)))
        lidar_frac = lidar_valid / max(len(lidar), 1)
        cam_conf = (
            float(np.mean([c for _, _, c in camera])) if camera else 0.0
        )
        return float(np.clip(0.6 * lidar_frac + 0.4 * cam_conf, 0.0, 1.0))

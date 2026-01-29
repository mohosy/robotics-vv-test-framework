"""Planning module with A* path planning, safety corridors, and dynamic replanning."""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np


@dataclass
class PlanningConfig:
    """Tunable parameters for the path planner."""

    safety_margin: float = 0.5
    robot_radius: float = 0.3
    replan_threshold: float = 0.5
    stuck_steps: int = 10
    emergency_stop_distance: float = 1.0
    grid_resolution: float = 0.5
    path_smoothing_density: int = 5
    max_iterations: int = 50000


@dataclass
class PlanningOutput:
    """Result of one planning cycle."""

    path: List[Tuple[float, float]]
    cost: float
    replanning_count: int
    is_feasible: bool
    is_emergency_stop: bool = False


class PlanningModule:
    """A* path planner on an occupancy grid with dynamic replanning.

    Features:
    - Obstacle inflation by ``robot_radius + safety_margin``.
    - Stuck detection triggers automatic replanning.
    - Emergency stop when any obstacle is within ``emergency_stop_distance``.
    - Post-planning cubic path smoothing.
    """

    def __init__(self, config: Optional[PlanningConfig] = None) -> None:
        self.config = config or PlanningConfig()
        self._replan_count: int = 0
        self._position_history: List[np.ndarray] = []
        self._last_path: List[Tuple[float, float]] = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def plan(
        self,
        current_pose: np.ndarray,
        goal: np.ndarray,
        occupancy_grid: np.ndarray,
        obstacles: List[Tuple[float, float, float]],
    ) -> PlanningOutput:
        """Compute a path from the current pose to the goal.

        Args:
            current_pose: ``[x, y, theta]`` robot pose.
            goal: ``[x, y]`` goal position in world coordinates.
            occupancy_grid: 2-D binary array (1 = occupied, 0 = free).
            obstacles: List of ``(x, y, radius)`` detected obstacles in world
                coordinates.

        Returns:
            ``PlanningOutput`` with the computed or replanned path.
        """
        cfg = self.config

        # Emergency stop check
        if self._check_emergency(current_pose[:2], obstacles):
            return PlanningOutput(
                path=[],
                cost=float("inf"),
                replanning_count=self._replan_count,
                is_feasible=False,
                is_emergency_stop=True,
            )

        # Stuck detection
        self._position_history.append(current_pose[:2].copy())
        needs_replan = self._detect_stuck()

        # Inflate obstacles onto grid
        inflated = self._inflate_grid(occupancy_grid, obstacles)

        # Convert world to grid
        start_cell = self._world_to_grid(current_pose[0], current_pose[1], inflated.shape)
        goal_cell = self._world_to_grid(goal[0], goal[1], inflated.shape)

        # Check start/goal validity
        if inflated[start_cell] == 1 or inflated[goal_cell] == 1:
            return PlanningOutput(
                path=self._last_path,
                cost=float("inf"),
                replanning_count=self._replan_count,
                is_feasible=False,
            )

        path_cells, cost = self._astar(inflated, start_cell, goal_cell)

        if path_cells is None:
            return PlanningOutput(
                path=self._last_path,
                cost=float("inf"),
                replanning_count=self._replan_count,
                is_feasible=False,
            )

        if needs_replan:
            self._replan_count += 1

        world_path = [self._grid_to_world(c[0], c[1], inflated.shape) for c in path_cells]
        smoothed = self._smooth_path(world_path)
        self._last_path = smoothed

        return PlanningOutput(
            path=smoothed,
            cost=cost * self.config.grid_resolution,
            replanning_count=self._replan_count,
            is_feasible=True,
        )

    def reset(self) -> None:
        """Clear planning history."""
        self._replan_count = 0
        self._position_history.clear()
        self._last_path.clear()

    # ------------------------------------------------------------------
    # A* search
    # ------------------------------------------------------------------

    def _astar(
        self,
        grid: np.ndarray,
        start: Tuple[int, int],
        goal: Tuple[int, int],
    ) -> Tuple[Optional[List[Tuple[int, int]]], float]:
        rows, cols = grid.shape
        open_set: List[Tuple[float, int, Tuple[int, int]]] = []
        counter = 0
        heapq.heappush(open_set, (0.0, counter, start))
        came_from: dict[Tuple[int, int], Tuple[int, int]] = {}
        g_score: dict[Tuple[int, int], float] = {start: 0.0}

        neighbours = [(-1, 0), (1, 0), (0, -1), (0, 1),
                       (-1, -1), (-1, 1), (1, -1), (1, 1)]
        diag_cost = np.sqrt(2.0)

        iterations = 0
        max_iter = self.config.max_iterations

        while open_set and iterations < max_iter:
            iterations += 1
            _, _, current = heapq.heappop(open_set)

            if current == goal:
                return self._reconstruct(came_from, current), g_score[current]

            for dr, dc in neighbours:
                nr, nc = current[0] + dr, current[1] + dc
                if 0 <= nr < rows and 0 <= nc < cols and grid[nr, nc] == 0:
                    move_cost = diag_cost if (dr != 0 and dc != 0) else 1.0
                    tentative = g_score[current] + move_cost
                    neighbour = (nr, nc)
                    if tentative < g_score.get(neighbour, float("inf")):
                        g_score[neighbour] = tentative
                        h = np.hypot(goal[0] - nr, goal[1] - nc)
                        counter += 1
                        heapq.heappush(open_set, (tentative + h, counter, neighbour))
                        came_from[neighbour] = current

        return None, float("inf")

    @staticmethod
    def _reconstruct(
        came_from: dict[Tuple[int, int], Tuple[int, int]],
        current: Tuple[int, int],
    ) -> List[Tuple[int, int]]:
        path = [current]
        while current in came_from:
            current = came_from[current]
            path.append(current)
        path.reverse()
        return path

    # ------------------------------------------------------------------
    # Grid helpers
    # ------------------------------------------------------------------

    def _world_to_grid(
        self, x: float, y: float, shape: Tuple[int, ...]
    ) -> Tuple[int, int]:
        r = self.config.grid_resolution
        gx = int(x / r + shape[0] / 2)
        gy = int(y / r + shape[1] / 2)
        gx = int(np.clip(gx, 0, shape[0] - 1))
        gy = int(np.clip(gy, 0, shape[1] - 1))
        return gx, gy

    def _grid_to_world(
        self, gx: int, gy: int, shape: Tuple[int, ...]
    ) -> Tuple[float, float]:
        r = self.config.grid_resolution
        x = (gx - shape[0] / 2) * r
        y = (gy - shape[1] / 2) * r
        return (float(x), float(y))

    def _inflate_grid(
        self,
        grid: np.ndarray,
        obstacles: List[Tuple[float, float, float]],
    ) -> np.ndarray:
        cfg = self.config
        inflated = grid.copy()
        inflate_cells = int(
            np.ceil((cfg.robot_radius + cfg.safety_margin) / cfg.grid_resolution)
        )
        occupied = np.argwhere(grid == 1)
        for r, c in occupied:
            r_lo = max(r - inflate_cells, 0)
            r_hi = min(r + inflate_cells + 1, grid.shape[0])
            c_lo = max(c - inflate_cells, 0)
            c_hi = min(c + inflate_cells + 1, grid.shape[1])
            inflated[r_lo:r_hi, c_lo:c_hi] = 1

        # Also inflate explicit obstacle list
        for ox, oy, orad in obstacles:
            gc = self._world_to_grid(ox, oy, grid.shape)
            total_r = int(np.ceil((orad + cfg.robot_radius + cfg.safety_margin) / cfg.grid_resolution))
            r_lo = max(gc[0] - total_r, 0)
            r_hi = min(gc[0] + total_r + 1, grid.shape[0])
            c_lo = max(gc[1] - total_r, 0)
            c_hi = min(gc[1] + total_r + 1, grid.shape[1])
            inflated[r_lo:r_hi, c_lo:c_hi] = 1

        return inflated

    # ------------------------------------------------------------------
    # Safety / replanning helpers
    # ------------------------------------------------------------------

    def _check_emergency(
        self, position: np.ndarray, obstacles: List[Tuple[float, float, float]]
    ) -> bool:
        for ox, oy, orad in obstacles:
            dist = float(np.hypot(position[0] - ox, position[1] - oy)) - orad
            if dist < self.config.emergency_stop_distance:
                return True
        return False

    def _detect_stuck(self) -> bool:
        n = self.config.stuck_steps
        if len(self._position_history) < n:
            return False
        recent = np.array(self._position_history[-n:])
        displacement = float(np.linalg.norm(recent[-1] - recent[0]))
        if displacement < self.config.replan_threshold:
            self._position_history.clear()
            return True
        return False

    # ------------------------------------------------------------------
    # Path smoothing
    # ------------------------------------------------------------------

    def _smooth_path(
        self, path: List[Tuple[float, float]]
    ) -> List[Tuple[float, float]]:
        """Cubic interpolation to produce a denser, smoother path."""
        if len(path) < 3:
            return path

        pts = np.array(path)
        t = np.linspace(0, 1, len(pts))
        t_dense = np.linspace(0, 1, len(pts) * self.config.path_smoothing_density)

        xs = np.interp(t_dense, t, pts[:, 0])
        ys = np.interp(t_dense, t, pts[:, 1])

        # Apply simple moving-average smoothing
        kernel = 3
        if len(xs) > kernel:
            xs = np.convolve(xs, np.ones(kernel) / kernel, mode="same")
            ys = np.convolve(ys, np.ones(kernel) / kernel, mode="same")

        return [(float(x), float(y)) for x, y in zip(xs, ys)]

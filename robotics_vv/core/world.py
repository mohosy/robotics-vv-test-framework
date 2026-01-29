"""
2-D simulation world with occupancy grid, waypoints, and environmental conditions.

Provides factory methods for common test environments such as obstacle courses,
corridors, and open fields.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Environmental enums
# ---------------------------------------------------------------------------

class WeatherCondition(enum.Enum):
    """Weather affecting sensor performance."""
    CLEAR = "clear"
    RAIN = "rain"
    FOG = "fog"
    DUST = "dust"
    SNOW = "snow"


class LightingCondition(enum.Enum):
    """Ambient lighting level."""
    DAY = "day"
    DUSK = "dusk"
    NIGHT = "night"


class TerrainType(enum.Enum):
    """Ground surface type affecting traction and vibration."""
    PAVED = "paved"
    GRAVEL = "gravel"
    MUD = "mud"
    SAND = "sand"
    ROCKY = "rocky"


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class Waypoint:
    """A labelled point along a planned route.

    Attributes:
        x: World-frame x coordinate (m).
        y: World-frame y coordinate (m).
        id: Unique string identifier.
    """
    x: float
    y: float
    id: str


@dataclass
class WorldConfig:
    """Immutable description of world parameters.

    Attributes:
        grid_resolution: Side length of each grid cell (m).
        bounds: (x_min, y_min, x_max, y_max) in metres.
        weather: Current weather condition.
        lighting: Current lighting condition.
        terrain: Dominant terrain type.
    """
    grid_resolution: float = 0.5
    bounds: Tuple[float, float, float, float] = (0.0, 0.0, 100.0, 100.0)
    weather: WeatherCondition = WeatherCondition.CLEAR
    lighting: LightingCondition = LightingCondition.DAY
    terrain: TerrainType = TerrainType.PAVED


# ---------------------------------------------------------------------------
# World class
# ---------------------------------------------------------------------------

class World:
    """2-D simulation world backed by an occupancy grid.

    Parameters:
        config: A ``WorldConfig`` describing environment parameters.
        grid: Optional pre-built occupancy grid (numpy 2-D uint8 array).
              If *None*, an empty grid is created from *config.bounds* and
              *config.grid_resolution*.
        waypoints: Optional route waypoints.
    """

    def __init__(
        self,
        config: Optional[WorldConfig] = None,
        grid: Optional[np.ndarray] = None,
        waypoints: Optional[List[Waypoint]] = None,
    ) -> None:
        self.config = config or WorldConfig()

        x_min, y_min, x_max, y_max = self.config.bounds
        self._cols = int(np.ceil((x_max - x_min) / self.config.grid_resolution))
        self._rows = int(np.ceil((y_max - y_min) / self.config.grid_resolution))

        if grid is not None:
            if grid.shape != (self._rows, self._cols):
                raise ValueError(
                    f"Grid shape {grid.shape} does not match expected "
                    f"({self._rows}, {self._cols}) from bounds and resolution."
                )
            self.grid: np.ndarray = grid.astype(np.uint8)
        else:
            self.grid = np.zeros((self._rows, self._cols), dtype=np.uint8)

        self.waypoints: List[Waypoint] = list(waypoints) if waypoints else []

    # ------------------------------------------------------------------
    # Coordinate helpers
    # ------------------------------------------------------------------

    def world_to_grid(self, x: float, y: float) -> Tuple[int, int]:
        """Convert world coordinates to grid (row, col) indices.

        Returns:
            (row, col) — may be outside the grid bounds.
        """
        x_min, y_min, _, _ = self.config.bounds
        col = int((x - x_min) / self.config.grid_resolution)
        row = int((y - y_min) / self.config.grid_resolution)
        return row, col

    def grid_to_world(self, row: int, col: int) -> Tuple[float, float]:
        """Convert grid (row, col) to the centre of that cell in world coords."""
        x_min, y_min, _, _ = self.config.bounds
        x = x_min + (col + 0.5) * self.config.grid_resolution
        y = y_min + (row + 0.5) * self.config.grid_resolution
        return x, y

    def is_occupied(self, x: float, y: float) -> bool:
        """Return True if the world position lies inside an obstacle cell."""
        row, col = self.world_to_grid(x, y)
        if 0 <= row < self._rows and 0 <= col < self._cols:
            return bool(self.grid[row, col] != 0)
        # Out-of-bounds is treated as occupied (boundary wall).
        return True

    def in_bounds(self, x: float, y: float) -> bool:
        """Return True if (x, y) is inside the world boundary."""
        x_min, y_min, x_max, y_max = self.config.bounds
        return x_min <= x <= x_max and y_min <= y <= y_max

    @property
    def rows(self) -> int:
        return self._rows

    @property
    def cols(self) -> int:
        return self._cols

    # ------------------------------------------------------------------
    # Mutators
    # ------------------------------------------------------------------

    def add_obstacle_circle(self, cx: float, cy: float, radius: float) -> None:
        """Fill grid cells inside a circle centred at (cx, cy)."""
        for r in range(self._rows):
            for c in range(self._cols):
                wx, wy = self.grid_to_world(r, c)
                if (wx - cx) ** 2 + (wy - cy) ** 2 <= radius ** 2:
                    self.grid[r, c] = 1

    def add_obstacle_rect(
        self, x_min: float, y_min: float, x_max: float, y_max: float
    ) -> None:
        """Fill grid cells inside an axis-aligned rectangle."""
        r_min, c_min = self.world_to_grid(x_min, y_min)
        r_max, c_max = self.world_to_grid(x_max, y_max)
        r_lo, r_hi = max(0, min(r_min, r_max)), min(self._rows, max(r_min, r_max) + 1)
        c_lo, c_hi = max(0, min(c_min, c_max)), min(self._cols, max(c_min, c_max) + 1)
        self.grid[r_lo:r_hi, c_lo:c_hi] = 1

    def add_waypoint(self, x: float, y: float, wp_id: str) -> None:
        """Append a waypoint to the route."""
        self.waypoints.append(Waypoint(x=x, y=y, id=wp_id))

    # ------------------------------------------------------------------
    # Factory methods
    # ------------------------------------------------------------------

    @classmethod
    def create_obstacle_course(
        cls,
        width: float = 100.0,
        height: float = 100.0,
        num_obstacles: int = 20,
        resolution: float = 0.5,
        seed: Optional[int] = None,
    ) -> World:
        """Generate a world populated with random circular obstacles.

        Obstacles are placed with random centres and radii inside the
        bounds, leaving a 10 % margin near the edges.

        Args:
            width: World width in metres.
            height: World height in metres.
            num_obstacles: Number of circular obstacles.
            resolution: Grid cell size (m).
            seed: Optional RNG seed for reproducibility.

        Returns:
            A new ``World`` instance.
        """
        rng = np.random.default_rng(seed)
        config = WorldConfig(
            grid_resolution=resolution,
            bounds=(0.0, 0.0, width, height),
        )
        world = cls(config=config)

        margin_x = width * 0.1
        margin_y = height * 0.1
        for _ in range(num_obstacles):
            cx = rng.uniform(margin_x, width - margin_x)
            cy = rng.uniform(margin_y, height - margin_y)
            radius = rng.uniform(1.0, min(width, height) * 0.08)
            world.add_obstacle_circle(cx, cy, radius)

        return world

    @classmethod
    def create_corridor(
        cls,
        width: float = 6.0,
        length: float = 100.0,
        resolution: float = 0.5,
    ) -> World:
        """Create a straight corridor with walls on both sides.

        The corridor runs along the x-axis centred at y = width / 2.
        Walls are 1 m thick on the top and bottom edges.

        Args:
            width: Total width including walls (m).
            length: Corridor length (m).
            resolution: Grid cell size (m).

        Returns:
            A new ``World`` with wall obstacles and entry/exit waypoints.
        """
        config = WorldConfig(
            grid_resolution=resolution,
            bounds=(0.0, 0.0, length, width),
        )
        world = cls(config=config)

        wall_thickness = 1.0
        world.add_obstacle_rect(0.0, 0.0, length, wall_thickness)
        world.add_obstacle_rect(0.0, width - wall_thickness, length, width)

        world.add_waypoint(2.0, width / 2, "start")
        world.add_waypoint(length - 2.0, width / 2, "end")

        return world

    @classmethod
    def create_open_field(
        cls,
        size: float = 100.0,
        resolution: float = 0.5,
    ) -> World:
        """Create an obstacle-free square field.

        Args:
            size: Side length in metres.
            resolution: Grid cell size (m).

        Returns:
            A new ``World`` with corner waypoints.
        """
        config = WorldConfig(
            grid_resolution=resolution,
            bounds=(0.0, 0.0, size, size),
        )
        world = cls(config=config)

        margin = size * 0.05
        world.add_waypoint(margin, margin, "sw")
        world.add_waypoint(size - margin, margin, "se")
        world.add_waypoint(size - margin, size - margin, "ne")
        world.add_waypoint(margin, size - margin, "nw")

        return world

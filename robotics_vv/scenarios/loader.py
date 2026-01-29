"""Scenario definition and loading system for robotics V&V testing."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional


@dataclass
class PassCriteria:
    """Defines pass/fail criteria for a test scenario.

    Attributes:
        max_position_error: Maximum allowable position error in meters.
        max_completion_time: Maximum allowable completion time in seconds.
        min_waypoints_reached: Minimum number of waypoints that must be reached.
        max_collisions: Maximum number of collisions before failure.
        max_safety_violations: Maximum number of safety violations before failure.
        min_localization_confidence: Minimum localization confidence (0-1).
        custom_checks: List of callable checks that accept a simulation result
            and return True if the criterion is met.
    """

    max_position_error: float = 1.0
    max_completion_time: float = 300.0
    min_waypoints_reached: int = 1
    max_collisions: int = 0
    max_safety_violations: int = 0
    min_localization_confidence: float = 0.5
    custom_checks: List[Callable] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary (excluding custom_checks)."""
        return {
            "max_position_error": self.max_position_error,
            "max_completion_time": self.max_completion_time,
            "min_waypoints_reached": self.min_waypoints_reached,
            "max_collisions": self.max_collisions,
            "max_safety_violations": self.max_safety_violations,
            "min_localization_confidence": self.min_localization_confidence,
        }

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> PassCriteria:
        """Construct PassCriteria from a dictionary."""
        return PassCriteria(
            max_position_error=d.get("max_position_error", 1.0),
            max_completion_time=d.get("max_completion_time", 300.0),
            min_waypoints_reached=d.get("min_waypoints_reached", 1),
            max_collisions=d.get("max_collisions", 0),
            max_safety_violations=d.get("max_safety_violations", 0),
            min_localization_confidence=d.get("min_localization_confidence", 0.5),
            custom_checks=[],
        )


@dataclass
class ScenarioDefinition:
    """Complete definition of a V&V test scenario.

    Attributes:
        name: Unique scenario identifier.
        description: Human-readable description of the scenario purpose.
        world_config: Dictionary defining the simulated world (obstacles,
            boundaries, terrain, weather, etc.).
        waypoints: Ordered list of [x, y] or [x, y, theta] waypoints.
        faults: List of fault injection dictionaries, each specifying type,
            target, onset_time, duration, and severity.
        pass_criteria: Criteria that must be met for the scenario to pass.
        max_duration: Maximum simulation duration in seconds.
        tags: Tags for categorisation and coverage tracking.
    """

    name: str
    description: str = ""
    world_config: Dict[str, Any] = field(default_factory=dict)
    waypoints: List[List[float]] = field(default_factory=list)
    faults: List[Dict[str, Any]] = field(default_factory=list)
    pass_criteria: PassCriteria = field(default_factory=PassCriteria)
    max_duration: float = 300.0
    tags: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the scenario to a plain dictionary."""
        return {
            "name": self.name,
            "description": self.description,
            "world_config": self.world_config,
            "waypoints": self.waypoints,
            "faults": self.faults,
            "pass_criteria": self.pass_criteria.to_dict(),
            "max_duration": self.max_duration,
            "tags": self.tags,
        }


class ScenarioLoader:
    """Loads scenario definitions from dictionaries, JSON files, or directories."""

    @staticmethod
    def load_from_dict(d: Dict[str, Any]) -> ScenarioDefinition:
        """Create a ScenarioDefinition from a plain dictionary.

        Args:
            d: Dictionary with scenario fields.

        Returns:
            A fully constructed ScenarioDefinition.

        Raises:
            KeyError: If the required 'name' field is missing.
        """
        if "name" not in d:
            raise KeyError("Scenario dictionary must contain a 'name' field.")

        criteria_data = d.get("pass_criteria", {})
        if isinstance(criteria_data, dict):
            pass_criteria = PassCriteria.from_dict(criteria_data)
        elif isinstance(criteria_data, PassCriteria):
            pass_criteria = criteria_data
        else:
            pass_criteria = PassCriteria()

        return ScenarioDefinition(
            name=d["name"],
            description=d.get("description", ""),
            world_config=d.get("world_config", {}),
            waypoints=d.get("waypoints", []),
            faults=d.get("faults", []),
            pass_criteria=pass_criteria,
            max_duration=d.get("max_duration", 300.0),
            tags=d.get("tags", []),
        )

    @staticmethod
    def load_from_json(path: str) -> ScenarioDefinition:
        """Load a scenario definition from a JSON file.

        Args:
            path: Filesystem path to the JSON file.

        Returns:
            A fully constructed ScenarioDefinition.

        Raises:
            FileNotFoundError: If the file does not exist.
            json.JSONDecodeError: If the file is not valid JSON.
        """
        with open(path, "r") as fh:
            data = json.load(fh)
        return ScenarioLoader.load_from_dict(data)

    @staticmethod
    def load_all_from_directory(dir_path: str) -> List[ScenarioDefinition]:
        """Load all JSON scenario files from a directory.

        Args:
            dir_path: Path to the directory containing JSON scenario files.

        Returns:
            List of ScenarioDefinition objects, sorted by name.

        Raises:
            NotADirectoryError: If dir_path is not a directory.
        """
        if not os.path.isdir(dir_path):
            raise NotADirectoryError(f"{dir_path} is not a directory.")

        scenarios: List[ScenarioDefinition] = []
        for filename in sorted(os.listdir(dir_path)):
            if filename.endswith(".json"):
                filepath = os.path.join(dir_path, filename)
                try:
                    scenarios.append(ScenarioLoader.load_from_json(filepath))
                except (json.JSONDecodeError, KeyError) as exc:
                    # Skip malformed files but log the issue
                    print(f"WARNING: Skipping {filepath}: {exc}")
        return scenarios

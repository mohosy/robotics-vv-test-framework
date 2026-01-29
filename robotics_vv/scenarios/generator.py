"""Adversarial and randomised scenario generation for V&V testing."""

from __future__ import annotations

import copy
import math
import random
from typing import Any, Dict, List, Optional, Tuple

from robotics_vv.scenarios.loader import PassCriteria, ScenarioDefinition


class ScenarioGenerator:
    """Generates randomised, adversarial, and mutated test scenarios.

    Provides methods to create scenarios that stress-test specific aspects
    of a robotic system based on difficulty parameters, historical failure
    data, or mutations of existing scenarios.
    """

    # Fault type catalogue used for random generation
    FAULT_TYPES: List[Dict[str, Any]] = [
        {"type": "sensor_denial", "target": "gps"},
        {"type": "sensor_denial", "target": "camera"},
        {"type": "sensor_denial", "target": "lidar"},
        {"type": "sensor_degradation", "target": "gps", "severity_range": (0.1, 0.8)},
        {"type": "sensor_degradation", "target": "camera", "severity_range": (0.1, 0.9)},
        {"type": "sensor_degradation", "target": "lidar", "severity_range": (0.1, 0.6)},
        {"type": "sensor_bias", "target": "imu", "severity_range": (0.05, 0.5)},
        {"type": "sensor_spoofing", "target": "gps"},
        {"type": "actuator_degradation", "target": "left_motor", "severity_range": (0.1, 0.5)},
        {"type": "actuator_degradation", "target": "right_motor", "severity_range": (0.1, 0.5)},
    ]

    WEATHER_OPTIONS = ["clear", "light_rain", "heavy_rain", "fog", "snow"]
    TERRAIN_OPTIONS = ["flat", "rough", "gravel", "mud"]
    LIGHTING_OPTIONS = ["daylight", "overcast", "dusk", "night"]

    CATEGORIES = [
        "navigation", "obstacle_avoidance", "sensor_fault", "actuator_fault",
        "weather", "precision", "endurance", "adversarial", "safety",
    ]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @staticmethod
    def generate_random(
        difficulty: float = 0.5,
        seed: Optional[int] = None,
    ) -> ScenarioDefinition:
        """Generate a random scenario with tunable difficulty.

        Args:
            difficulty: Float in [0, 1]. Controls obstacle density, fault
                frequency, corridor width, and strictness of pass criteria.
            seed: Optional RNG seed for reproducibility.

        Returns:
            A randomly generated ScenarioDefinition.
        """
        difficulty = max(0.0, min(1.0, difficulty))
        rng = random.Random(seed)

        # World size scales with difficulty
        world_half = 30.0 + difficulty * 50.0

        # Obstacles: count and spacing inversely related to difficulty
        num_obstacles = int(2 + difficulty * 25)
        obstacles = []
        for _ in range(num_obstacles):
            obs_type = rng.choice(["box", "cylinder"])
            pos = [
                rng.uniform(5.0, world_half * 0.9),
                rng.uniform(-world_half * 0.3, world_half * 0.3),
            ]
            if obs_type == "box":
                size_val = rng.uniform(0.3, 0.5 + difficulty * 1.5)
                obstacles.append({"type": "box", "position": pos, "size": [size_val, size_val]})
            else:
                obstacles.append({"type": "cylinder", "position": pos, "radius": rng.uniform(0.2, 0.4 + difficulty)})

        # Waypoints
        num_waypoints = rng.randint(3, 3 + int(difficulty * 7))
        waypoints: List[List[float]] = [[0.0, 0.0]]
        for i in range(1, num_waypoints):
            prev = waypoints[-1]
            waypoints.append([
                prev[0] + rng.uniform(5.0, 15.0),
                prev[1] + rng.uniform(-5.0 * difficulty, 5.0 * difficulty),
            ])

        # Faults
        num_faults = int(difficulty * 5)
        max_time = 60.0 + difficulty * 240.0
        faults = ScenarioGenerator._random_faults(rng, num_faults, max_time, difficulty)

        # Weather / terrain / lighting
        weather_idx = min(int(difficulty * len(ScenarioGenerator.WEATHER_OPTIONS)),
                         len(ScenarioGenerator.WEATHER_OPTIONS) - 1)
        weather = rng.choice(ScenarioGenerator.WEATHER_OPTIONS[: weather_idx + 1])
        terrain = rng.choice(ScenarioGenerator.TERRAIN_OPTIONS[: min(int(1 + difficulty * 4), 4)])
        lighting = rng.choice(ScenarioGenerator.LIGHTING_OPTIONS)

        # Pass criteria tighten with lower difficulty
        criteria = PassCriteria(
            max_position_error=max(0.3, 3.0 - difficulty * 2.5),
            max_completion_time=max_time,
            min_waypoints_reached=max(1, num_waypoints - int(difficulty * 2)),
            max_collisions=0,
            max_safety_violations=int(difficulty * 3),
            min_localization_confidence=max(0.2, 0.8 - difficulty * 0.5),
        )

        tags = ["generated", f"difficulty_{difficulty:.1f}"]
        if num_faults > 0:
            tags.append("sensor_fault")
        if num_obstacles > 10:
            tags.append("obstacle_avoidance")

        return ScenarioDefinition(
            name=f"random_{seed if seed is not None else rng.randint(0, 99999):05d}_d{difficulty:.1f}",
            description=f"Randomly generated scenario (difficulty={difficulty:.2f}, seed={seed}).",
            world_config={
                "bounds": [(-10.0, world_half), (-world_half * 0.4, world_half * 0.4)],
                "obstacles": obstacles,
                "terrain": terrain,
                "weather": weather,
                "lighting": lighting,
            },
            waypoints=waypoints,
            faults=faults,
            pass_criteria=criteria,
            max_duration=max_time,
            tags=tags,
        )

    @staticmethod
    def generate_adversarial(
        failure_history: List[Dict[str, Any]],
    ) -> ScenarioDefinition:
        """Generate a scenario targeting previously observed weak points.

        Analyses past failure data to identify the most common failure
        modes and constructs a scenario that specifically stresses those
        areas.

        Args:
            failure_history: List of dicts, each with keys such as
                'failure_mode', 'fault_types', 'position_error',
                'module_failed', 'scenario_tags'.

        Returns:
            An adversarially crafted ScenarioDefinition.
        """
        # Tally failure modes and contributing faults
        mode_counts: Dict[str, int] = {}
        fault_type_counts: Dict[str, int] = {}
        module_counts: Dict[str, int] = {}
        avg_error = 0.0

        for entry in failure_history:
            mode = entry.get("failure_mode", "unknown")
            mode_counts[mode] = mode_counts.get(mode, 0) + 1

            for ft in entry.get("fault_types", []):
                fault_type_counts[ft] = fault_type_counts.get(ft, 0) + 1

            mod = entry.get("module_failed", "unknown")
            module_counts[mod] = module_counts.get(mod, 0) + 1

            avg_error += entry.get("position_error", 0.0)

        if failure_history:
            avg_error /= len(failure_history)

        # Pick the top fault types to inject
        sorted_faults = sorted(fault_type_counts.items(), key=lambda x: -x[1])
        faults: List[Dict[str, Any]] = []
        rng = random.Random(42)
        for fault_key, _ in sorted_faults[:4]:
            parts = fault_key.split(":")
            ftype = parts[0] if parts else "sensor_degradation"
            target = parts[1] if len(parts) > 1 else "gps"
            faults.append({
                "type": ftype,
                "target": target,
                "onset_time": rng.uniform(10.0, 60.0),
                "duration": rng.choice([-1, 30.0, 60.0]),
                "severity": rng.uniform(0.5, 1.0),
                "description": f"Adversarial fault targeting historical weakness: {fault_key}",
            })

        # Dense obstacles if obstacle_avoidance failures are common
        num_obstacles = 5
        if mode_counts.get("collision", 0) > 0 or mode_counts.get("obstacle_avoidance", 0) > 0:
            num_obstacles = 20

        obstacles = []
        for i in range(num_obstacles):
            obstacles.append({
                "type": "cylinder",
                "position": [5.0 + i * 3.0, rng.uniform(-3.0, 3.0)],
                "radius": rng.uniform(0.3, 0.8),
            })

        waypoints = [
            [0.0, 0.0],
            [20.0, rng.uniform(-3.0, 3.0)],
            [40.0, rng.uniform(-3.0, 3.0)],
            [60.0, 0.0],
        ]

        criteria = PassCriteria(
            max_position_error=max(0.5, avg_error * 0.8),
            max_completion_time=240.0,
            min_waypoints_reached=4,
            max_collisions=0,
            max_safety_violations=0,
            min_localization_confidence=0.4,
        )

        top_mode = max(mode_counts, key=mode_counts.get) if mode_counts else "unknown"

        return ScenarioDefinition(
            name=f"adversarial_targeting_{top_mode}",
            description=(
                f"Adversarial scenario generated from {len(failure_history)} failure records. "
                f"Primary target: {top_mode}."
            ),
            world_config={
                "bounds": [(-10.0, 80.0), (-20.0, 20.0)],
                "obstacles": obstacles,
                "terrain": "rough",
                "weather": "heavy_rain",
                "lighting": "dusk",
            },
            waypoints=waypoints,
            faults=faults,
            pass_criteria=criteria,
            max_duration=240.0,
            tags=["adversarial", "generated", f"target_{top_mode}"],
        )

    @staticmethod
    def generate_suite(
        num_scenarios: int = 10,
        difficulty_range: Tuple[float, float] = (0.2, 0.9),
        categories: Optional[List[str]] = None,
    ) -> List[ScenarioDefinition]:
        """Generate a suite of scenarios spanning a difficulty range.

        Args:
            num_scenarios: Number of scenarios to generate.
            difficulty_range: (min_difficulty, max_difficulty) tuple.
            categories: Optional list of category tags to include.

        Returns:
            List of generated ScenarioDefinition objects.
        """
        if categories is None:
            categories = ScenarioGenerator.CATEGORIES

        lo, hi = difficulty_range
        scenarios: List[ScenarioDefinition] = []
        for i in range(num_scenarios):
            frac = i / max(1, num_scenarios - 1)
            difficulty = lo + frac * (hi - lo)
            seed = 1000 + i
            scenario = ScenarioGenerator.generate_random(difficulty=difficulty, seed=seed)
            # Tag with a random category
            rng = random.Random(seed)
            cat = rng.choice(categories)
            scenario.tags.append(cat)
            scenarios.append(scenario)

        return scenarios

    @staticmethod
    def mutate(
        scenario: ScenarioDefinition,
        mutation_rate: float = 0.3,
        seed: Optional[int] = None,
    ) -> ScenarioDefinition:
        """Create a mutated copy of an existing scenario.

        Mutations include: moving obstacles, altering fault timing/severity,
        shifting waypoints, and adjusting pass criteria.

        Args:
            scenario: The base scenario to mutate.
            mutation_rate: Probability in [0, 1] that each element is mutated.
            seed: Optional RNG seed.

        Returns:
            A new ScenarioDefinition with mutations applied.
        """
        rng = random.Random(seed)
        mutation_rate = max(0.0, min(1.0, mutation_rate))

        new = copy.deepcopy(scenario)
        new.name = f"{scenario.name}_mutated_{seed if seed is not None else rng.randint(0,99999)}"
        new.description = f"Mutated from '{scenario.name}' (rate={mutation_rate:.2f})."
        new.tags = list(scenario.tags) + ["mutated"]

        # Mutate waypoints
        for wp in new.waypoints:
            if rng.random() < mutation_rate:
                wp[0] += rng.gauss(0, 2.0)
                wp[1] += rng.gauss(0, 2.0)

        # Mutate obstacles
        for obs in new.world_config.get("obstacles", []):
            if rng.random() < mutation_rate:
                pos = obs.get("position", [0.0, 0.0])
                pos[0] += rng.gauss(0, 1.5)
                pos[1] += rng.gauss(0, 1.5)

        # Mutate faults
        for fault in new.faults:
            if rng.random() < mutation_rate:
                fault["onset_time"] = max(0.0, fault.get("onset_time", 10.0) + rng.gauss(0, 10.0))
            if rng.random() < mutation_rate:
                fault["severity"] = max(0.0, min(1.0, fault.get("severity", 0.5) + rng.gauss(0, 0.2)))
            dur = fault.get("duration", -1)
            if dur > 0 and rng.random() < mutation_rate:
                fault["duration"] = max(1.0, dur + rng.gauss(0, 10.0))

        # Mutate pass criteria
        c = new.pass_criteria
        if rng.random() < mutation_rate:
            c.max_position_error = max(0.1, c.max_position_error + rng.gauss(0, 0.5))
        if rng.random() < mutation_rate:
            c.max_completion_time = max(10.0, c.max_completion_time + rng.gauss(0, 30.0))

        return new

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _random_faults(
        rng: random.Random,
        count: int,
        max_time: float,
        difficulty: float,
    ) -> List[Dict[str, Any]]:
        """Generate a list of random fault injections."""
        faults: List[Dict[str, Any]] = []
        catalogue = ScenarioGenerator.FAULT_TYPES
        for _ in range(count):
            template = rng.choice(catalogue)
            sev_lo, sev_hi = template.get("severity_range", (0.5, 1.0))
            severity = sev_lo + (sev_hi - sev_lo) * difficulty
            onset = rng.uniform(5.0, max_time * 0.7)
            duration = rng.choice([-1, rng.uniform(10.0, max_time * 0.4)])
            faults.append({
                "type": template["type"],
                "target": template["target"],
                "onset_time": round(onset, 2),
                "duration": round(duration, 2) if isinstance(duration, float) else duration,
                "severity": round(severity, 3),
                "description": f"Random {template['type']} on {template['target']}",
            })
        return faults

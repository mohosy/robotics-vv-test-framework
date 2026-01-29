![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Only_Dependency-013243?logo=numpy)
![License](https://img.shields.io/badge/License-MIT-green)
![Tests](https://img.shields.io/badge/Tests-Passing-brightgreen)
![Coverage](https://img.shields.io/badge/V%26V_Scenarios-10_Built--in-blue)

# robotics-vv-test-framework

**Verification & Validation Simulation Framework for Autonomous Robotics**

---

## Overview

A comprehensive V&V framework that simulates an autonomous robot navigating through 2D environments with physically realistic sensor models, then systematically tests the full autonomy stack through fault injection, scenario-based testing, and Monte Carlo analysis. Every component -- from EKF localization to A* planning to pure-pursuit control -- runs inside a deterministic software-in-the-loop (SIL) harness that can inject 15 distinct fault types at four severity levels, evaluate pass/fail criteria, and produce structured evidence reports.

This is the kind of tooling used at companies building safety-critical autonomous systems: autonomous vehicles, field robots, drones, and humanoid robots. The framework is designed to answer the question every V&V engineer cares about: *"Does the autonomy stack degrade gracefully when sensors lie, actuators jam, or GPS disappears?"*

Built with **only NumPy** as an external dependency -- no ROS, no Gazebo, no heavy simulation engines. The entire framework is pure Python, making it trivially portable, easy to audit, and fast to iterate on.

---

## Key Features

### Simulation Engine
- **5 sensor models** with physically realistic noise: LiDAR (DDA ray-casting), IMU (bias-drift random walk), GPS (multipath error model), Camera (lighting-dependent false negatives), Wheel Encoder (per-wheel scale factor error)
- **Bicycle kinematic model** with rear-axle reference, forward Euler integration, heading normalisation, and configurable wheelbase/speed limits
- **2D occupancy grid world** with factory methods for obstacle courses, corridors, and open fields; supports weather, lighting, and terrain conditions

### Autonomy Stack
- **EKF localization** -- 5-state `[x, y, theta, v, omega]` with full Jacobian computation, innovation gating (Mahalanobis distance), Joseph-form covariance update, and automatic GPS-denied dead reckoning with inflated uncertainty
- **A* path planning** with obstacle inflation by robot radius + safety margin, 8-connected grid search, dynamic replanning on stuck detection, and post-planning path smoothing
- **Pure pursuit + PID control** with geometric lookahead steering, curvature-aware speed profiling, obstacle proximity slowdown, goal approach deceleration, and anti-windup integrator clamping
- **Log-odds perception fusion** from camera and LiDAR readings into the occupancy grid

### Fault Injection Engine
- **15 fault types**: GPS denial, GPS spoofing, sensor dropout, sensor noise increase, sensor bias, IMU drift spike, LiDAR occlusion, camera blackout, encoder scale error, actuator degradation, actuator stuck, communication delay, perception false positive, perception blind spot, time skew
- **4 severity levels**: Minor (0.25x), Moderate (0.5x), Severe (0.75x), Critical (1.0x) -- parameters scale continuously with severity
- **10 pre-built fault scenarios** in the catalog: GPS denied, rain degradation, IMU drift spike, multi-sensor failure, actuator fault, intermittent GPS, adversarial GPS spoofing, communication delay, perception attack, cascading failure
- **Monte Carlo scheduling** with deterministic seed derivation for reproducible randomised testing across hundreds of runs

### V&V Infrastructure
- **Software-in-the-loop (SIL) test runner** executing the full sense-plan-act loop at configurable time steps
- **Test harness** with structured pass/fail criteria: position error, completion time, waypoints reached, collision count, safety violations, localization confidence
- **Scenario coverage tracking** with tag-based categorisation across 10 built-in scenarios
- **Requirement traceability** linking scenarios to system requirements via tags
- **Automated failure triage** with root cause analysis correlating fault injection events to performance degradation
- **Evidence report generation** for audit and review

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    Test Harness                          │
│  ┌──────────┐  ┌────────────┐  ┌────────────────────┐  │
│  │ Scenario │  │   Fault    │  │    Coverage         │  │
│  │ Library  │  │ Scheduler  │  │    Tracker          │  │
│  └────┬─────┘  └─────┬──────┘  └────────┬───────────┘  │
│       │              │                    │              │
│  ┌────▼──────────────▼────────────────────▼───────────┐ │
│  │              SIL Runner (main loop)                 │ │
│  │  ┌─────────┐ ┌──────────┐ ┌──────────┐ ┌────────┐ │ │
│  │  │ Sensors │→│Perception│→│ Planning │→│Control │ │ │
│  │  └────┬────┘ └──────────┘ └──────────┘ └───┬────┘ │ │
│  │       │      ┌──────────┐                  │      │ │
│  │       └─────→│Localizer │←─────────────────┘      │ │
│  │              │  (EKF)   │                         │ │
│  │              └──────────┘                         │ │
│  │  ┌──────────────────────────────────────────────┐ │ │
│  │  │         Fault Injector (active)              │ │ │
│  │  └──────────────────────────────────────────────┘ │ │
│  └───────────────────────────────────────────────────┘ │
│  ┌─────────────────────────────────────────────────┐   │
│  │  Analysis: Metrics │ Triage │ Report Generator  │   │
│  └─────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────┘
```

---

## Demo Output

```
$ python -m robotics_vv.runner.sil --scenario all --monte-carlo 50 --seed 42

╔══════════════════════════════════════════════════════════════╗
║        robotics-vv-test-framework  v1.0.0                   ║
║        Verification & Validation Simulation Engine           ║
╚══════════════════════════════════════════════════════════════╝

Loading 10 built-in scenarios...
Generating 50 Monte Carlo fault schedules (seed=42)...

────────────────────────────────────────────────────────────────
 SCENARIO 1/10: nominal_navigation
────────────────────────────────────────────────────────────────
  Duration: 120.0s | Faults: 0 | Waypoints: 4
  [████████████████████████████████████████] 100% (2400 steps)
  Position error:  0.23m (max 0.50m)     ✓ PASS
  Completion time: 87.4s (max 120.0s)    ✓ PASS
  Waypoints:       4/4 (min 4)           ✓ PASS
  Collisions:      0 (max 0)             ✓ PASS
  Confidence:      0.94 (min 0.80)       ✓ PASS
  Result: PASS

────────────────────────────────────────────────────────────────
 SCENARIO 2/10: gps_denied_navigation
────────────────────────────────────────────────────────────────
  Duration: 180.0s | Faults: 1 (GPS denial @ 30.0s) | Waypoints: 4
  [████████████████████████████████████████] 100% (3600 steps)
  Position error:  1.47m (max 2.00m)     ✓ PASS
  Completion time: 142.8s (max 180.0s)   ✓ PASS
  Waypoints:       4/4 (min 4)           ✓ PASS
  Collisions:      0 (max 0)             ✓ PASS
  Confidence:      0.52 (min 0.40)       ✓ PASS
  EKF switched to dead-reckoning at t=32.0s
  Result: PASS

────────────────────────────────────────────────────────────────
 SCENARIO 5/10: multi_fault_resilience
────────────────────────────────────────────────────────────────
  Duration: 240.0s | Faults: 3 (cascading) | Waypoints: 4
  [████████████████████████████████████████] 100% (4800 steps)
  Position error:  2.81m (max 3.00m)     ✓ PASS
  Completion time: 198.3s (max 240.0s)   ✓ PASS
  Waypoints:       3/4 (min 3)           ✓ PASS
  Collisions:      0 (max 0)             ✓ PASS
  Confidence:      0.31 (min 0.30)       ✓ PASS
  Result: PASS

────────────────────────────────────────────────────────────────
 SCENARIO 10/10: full_stress_test
────────────────────────────────────────────────────────────────
  Duration: 300.0s | Faults: 5 (multi-fault) | Waypoints: 5
  [████████████████████████████████████████] 100% (6000 steps)
  Position error:  3.74m (max 3.00m)     ✗ FAIL
  Completion time: 287.1s (max 300.0s)   ✓ PASS
  Waypoints:       4/5 (min 4)           ✓ PASS
  Collisions:      0 (max 0)             ✓ PASS
  Safety violations: 1 (max 2)           ✓ PASS
  Confidence:      0.22 (min 0.30)       ✗ FAIL
  Triage: position error spike correlated with GPS denial @ t=40s
          + camera degradation onset. Root cause: dual-sensor loss.
  Result: FAIL

════════════════════════════════════════════════════════════════
                     COVERAGE REPORT
════════════════════════════════════════════════════════════════
  Scenarios executed:    10 / 10     (100.0%)
  Scenarios passed:       8 / 10     ( 80.0%)
  Scenarios failed:       2 / 10     ( 20.0%)

  Monte Carlo runs:      50
  MC pass rate:          84.0%  (42/50)
  MC worst position err: 4.12m  (run #37, seed=1948201)

  Tag Coverage:
    navigation .............. 6/6   (100%)
    sensor_fault ............ 3/3   (100%)
    resilience .............. 2/2   (100%)
    safety .................. 1/1   (100%)
    stress .................. 2/2   (100%)
    adversarial ............. 1/1   (100%)
    weather ................. 2/2   (100%)

  Fault types exercised:   12 / 15  ( 80.0%)
  Severity levels tested:   4 / 4   (100.0%)

  Total simulation time: 23.4s (wall clock)
════════════════════════════════════════════════════════════════
```

---

## Technical Highlights

### EKF Localization
Full 5-state Extended Kalman Filter with analytically computed Jacobians for the bicycle kinematic motion model. Innovation gating rejects outlier measurements using the Mahalanobis distance against a configurable sigma threshold. When GPS is denied (no GPS update for longer than `gps_timeout`), the filter automatically inflates position covariance to reflect growing dead-reckoning uncertainty. The Joseph form is used for the covariance update to maintain numerical stability, and eigenvalue clamping prevents covariance collapse or explosion.

### A* Pathfinding
Grid-based A* search on an 8-connected occupancy grid with obstacle inflation by `robot_radius + safety_margin`. The heuristic uses Euclidean distance (admissible and consistent). Stuck detection monitors position displacement over a sliding window and triggers automatic replanning. Emergency stop is activated when any obstacle is within `emergency_stop_distance`. Post-planning path smoothing uses linear interpolation followed by a moving-average kernel.

### Physically-Motivated Sensor Models
- **IMU**: Additive white Gaussian noise plus a slowly-drifting bias modelled as a Wiener process (random walk) with increments scaled by `sqrt(dt)`.
- **GPS**: Baseline Gaussian noise with stochastic multipath events -- with probability `multipath_prob`, a large offset drawn from a uniform distribution is injected.
- **Camera**: Lighting-dependent false negative rate (1x day, 2x dusk, 4x night) with Poisson-distributed false positives.
- **LiDAR**: DDA ray-casting against the occupancy grid with per-beam Gaussian range noise and max-range clamping.
- **Encoder**: Per-wheel scale factor error (drawn once at construction) plus additive velocity noise.

### Fault Injection
15 fault types with severity-scaled parameters. Each `ActiveFault` can be deterministic (`probability=1.0`) or intermittent (lower probability models flickering failures). Faults are composable -- multiple faults can target the same sensor simultaneously, and the injector applies them in sequence. The `FaultScheduler` generates random, stress-test, progressive, and Monte Carlo schedules with deterministic seeds for full reproducibility.

### Monte Carlo Statistical Testing
The `monte_carlo_schedules` method generates N independent fault schedules from a master seed, ensuring each run is unique but the entire batch is reproducible. This enables statistical analysis of system robustness: pass rate distributions, worst-case identification, and confidence interval estimation across hundreds of randomised fault scenarios.

### Automated Failure Triage
When a scenario fails, the triage engine correlates the timing of fault injection events with performance metric degradation to identify the most likely root cause. This accelerates debugging by pointing engineers directly to the fault-sensor-time combination that triggered the failure.

---

## Usage

### Installation

```bash
git clone https://github.com/mohosy/robotics-vv-test-framework.git
cd robotics-vv-test-framework
pip install -e .
```

### Run All Built-in Scenarios

```bash
python -m robotics_vv.runner.sil --scenario all
```

### Run a Specific Scenario

```bash
python -m robotics_vv.runner.sil --scenario gps_denied_navigation
```

### Monte Carlo Testing

```bash
python -m robotics_vv.runner.sil --scenario all --monte-carlo 100 --seed 42
```

### Run Tests

```bash
pytest tests/ -v
```

---

## Project Structure

```
robotics-vv-test-framework/
├── robotics_vv/
│   ├── __init__.py
│   ├── core/
│   │   ├── __init__.py
│   │   ├── robot.py              # Bicycle kinematic model + ring buffer state history
│   │   ├── sensor.py             # LiDAR, IMU, GPS, Camera, Encoder sensor models
│   │   └── world.py              # 2D occupancy grid, factory methods, environment conditions
│   ├── modules/
│   │   ├── __init__.py
│   │   ├── localization.py       # 5-state EKF with GPS-denied fallback
│   │   ├── planning.py           # A* path planner with inflation + replanning
│   │   ├── perception.py         # Log-odds occupancy grid fusion
│   │   └── control.py            # Pure pursuit steering + PID speed control
│   ├── faults/
│   │   ├── __init__.py
│   │   ├── injector.py           # FaultInjector, ActiveFault, 15 FaultEffects
│   │   ├── catalog.py            # Pre-built fault scenarios (FaultCatalog)
│   │   └── scheduler.py          # Random, stress, progressive, Monte Carlo scheduling
│   ├── scenarios/
│   │   ├── __init__.py
│   │   ├── loader.py             # ScenarioDefinition, PassCriteria, JSON loading
│   │   ├── library.py            # 10 built-in V&V scenarios (ScenarioLibrary)
│   │   └── generator.py          # Procedural scenario generation
│   ├── runner/
│   │   ├── __init__.py
│   │   ├── sil.py                # Software-in-the-loop main loop
│   │   ├── harness.py            # Test harness with pass/fail evaluation
│   │   └── coverage.py           # Scenario and tag coverage tracking
│   ├── analysis/
│   │   ├── __init__.py
│   │   ├── metrics.py            # Performance metric computation
│   │   ├── triage.py             # Automated failure root cause analysis
│   │   └── log_capture.py        # Ring buffer log capture for post-run analysis
│   └── visualization/            # Optional plotting utilities
├── scenarios/                    # User-defined scenario JSON files
├── tests/
│   ├── __init__.py
│   └── test_framework.py         # Comprehensive pytest suite
└── README.md
```

---

## Technical Concepts

| Component | Complexity | Notes |
|---|---|---|
| A* path planning | O(V log V) | Priority queue with heapq; V = grid cells explored |
| EKF predict/update | O(n^3) | n=5 states; matrix inverse and multiplication dominate |
| Ring buffer (state history) | O(1) insert | Fixed-size circular buffer avoids list reallocation |
| Occupancy grid lookup | O(1) | Direct array indexing via `world_to_grid` coordinate transform |
| LiDAR ray-casting | O(B * R/r) | B beams, R max range, r grid resolution (DDA stepping) |
| Fault injection apply | O(F) | F = number of active faults targeting the sensor |

---

## Built By

**Mo Shirmohammadi** -- Computer Science @ USC

[github.com/mohosy](https://github.com/mohosy)

---

## License

MIT License. See [LICENSE](LICENSE) for details.

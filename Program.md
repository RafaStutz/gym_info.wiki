# Program

This page explains, at a high level, how `gym_info` works internally.

---

## Overview

`gym_info` sits **around** a Gymnasium environment:

1. You wrap an environment with `attach`.
2. The wrapper logs observations, actions and episode boundaries while your usual RL code runs.
3. After the run, the logged data is **discretized** and converted into a discrete trajectory.
4. Histogram-based entropy measures are computed from this trajectory.
5. Reporting helpers turn these measures into tables and plots.

The core logic lives in the `gym_info/` package; one level above we have:

- `tests/` – automated tests for the main pieces of behavior.
- `examples/` – small scripts showing end-to-end usage.

---

## Data flow

1. **Wrapping and logging**

   - `attach` (in `api.py`) returns an `InfoMeasureWrapper` (in `wrappers/info_wrapper.py`).
   - The wrapper exposes the same interface as the original environment.
   - On every `reset` / `step`, it records:
     - raw observations,
     - actions,
     - episode start and end indices.

2. **Discretization**

   - The raw trajectory buffers are turned into a `DiscreteTrajectory` in  
     `discretization/trajectory.py`.
   - `discretization/core.py` and `discretization/envs.py` define how to:
     - build binning schemes for observation and action spaces,
     - map continuous values to integer indices (bins).

3. **Entropy computation**

   - `measures/histogram.py` defines:
     - `HistogramEntropies` (state, action and conditional entropies),
     - functions like `histogram_entropies` and `episode_histogram_entropies`.
   - These functions take the discrete trajectory and compute:
     - counts for states, actions and state–action pairs,
     - empirical probabilities,
     - entropy values in bits.

4. **Public API and reporting**

   - `api.py` exposes the main user-level functions:
     - `attach`, `entropies`, `entropies_per_episode`,
     - helpers to build a `Summary` of the run.
   - `report/models.py` builds an `EntropyReport` from the summary and entropies.
   - `report/text.py` and `report/style.py` provide:
     - text output (`print_entropy_report`),
     - basic HTML styling for richer reports (e.g., in notebooks).


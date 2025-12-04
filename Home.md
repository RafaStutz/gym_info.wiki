# gym_info Wiki

This wiki serves as a user guide and extended documentation for **gym_info**, a small library for information–theoretic diagnostics in Gymnasium reinforcement learning environments. Furthermore, it serves as the final report for the INF2102 class of the PUC-Rio Department of Informatics.

---

## Description

This repository provides a lightweight toolkit to:

- Discretize continuous observations and actions into bins.
- Track visitation counts over an entire run or per episode.
- Compute histogram-based entropies such as:
  - State entropy H(S)
  - Action entropy H(A)
  - Conditional entropy H(A|S)
- Produce simple tables and plots that help you reason about exploration, stochasticity and policy behavior.

The main design goal is: drop-in diagnostics for Classic Control Gymnasium environments, with very little friction for RL practitioners.

---

## Features

- **Environment wrapper**  
  - `attach(env, preset=..., run_id=...)` wraps any Gymnasium environment and transparently logs trajectories.

- **Entropy metrics in bits**  
  - `entropies(env)` for run-level metrics.  
  - `entropies_per_episode(env)` for per-episode metrics.

- **Episode-level views**  
  - `episode_entropy_series(env)`  
  - `episode_entropy_dataframe(env)`

- **Reporting helpers**  
  - `summary(env)` to build a high-level summary.  
  - `print_table(summary)` for a text table.  
  - `plot_entropies(summary)` for a matplotlib figure.

- **Discretization presets**  
  - Binning of observations and actions via presets (e.g. `classic_control` for CartPole, MountainCar, etc.).  
  - Ability to override `obs_bins` and `action_bins` when attaching the environment.

- **Minimal coupling to your RL code**  
  - You keep your own training loop, policies and logging; `gym_info` only observes the interaction with the environment.

---

## Wiki Index

- **[Instructions](Instructions)** – Installation, basic usage and running the examples.
- **[Concepts](Concepts)** – Entropy definitions, discretization and what the metrics mean.
- **[Pre-Development](Pre-Development)** - Goals, functional requirements, and non-functional requirements. 
- **[Program](Program)** – How the code works internally (wrappers, collectors, metrics, plotting).
- **[Structure](Structure)** – Repository layout and where to find things.
- **[Use Cases](Use-Cases)** – Example scenarios of how to use `gym_info` in real RL projects.
- **[References](References)** – Bibliography on entropy in RL and related work that motivated this project.

---

## Quick Links

- GitHub repository: https://github.com/RafaStutz/gym_info
- PyPI (installation): `pip install gym_info`

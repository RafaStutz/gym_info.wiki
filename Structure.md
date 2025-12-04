# Project structure

- **Root**
  - `README.md` – overview, installation, quick start.
  - `pyproject.toml` – package metadata, dependencies, build config.
  - `uv.lock` – dependency lockfile (uv).
  - `LICENSE` – MIT license.
  - `.pre-commit-config.yaml` – pre-commit hooks configuration.
  - `.gitignore` – git ignore rules.

- **`.github/workflows/`**
  - GitHub Actions workflows for tests, linting and releases.

- **`gym_info/`**
  - Main library package.
  - Public API (`attach`, entropy/report functions, plotting).
  - Internal code for environment wrapping, discretization, logging and metrics.

- **`examples/`**
  - Example notebooks showing how to wrap environments, run policies and generate reports/plots.

- **`tests/`**
  - Automated tests for the core behavior and API of `gym_info`.

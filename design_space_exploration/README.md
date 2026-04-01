# Phase-wise Multi-Objective DSE Framework

## Overview

This package contains the optimization runtime for the repository's phase-wise multi-objective design space exploration workflow.
It is a refactored and extended variant of **MultiObjectiveDSE**, adapted to work with the repository's agent-driven orchestration flow and the reduced public demo datasets shipped in this branch.

For the original project documentation, see [ORIGINAL_README.md](ORIGINAL_README.md).

## Internal Structure

The package is organized by runtime responsibility.

- **`phase_wise_dse_runner.py`**
  Main entrypoint for the phase-wise BO flow. It wires together evaluation initialization, optimizer setup, and result persistence.

- **`phase_wise_optimizer.py`**
  Repository-level orchestration around the modified `skopt` optimizer. It handles ask/tell iterations, evaluation dispatch, Pareto tracking, and persistence.

- **`run_optuna_dse.py`**
  Optuna-based alternative runtime for the same design space and evaluation stack.

- **`io.py`**
  DSE result-file initialization plus lookup-table construction from prior result files.

- **`evaluation_runtime.py`**
  Runtime state for `lookup_only` and `online` evaluation modes.
  This module handles lookup-table loading, online evaluator initialization, and point dispatch.

- **`design_point_evaluator.py`**
  Shared point-evaluation helpers for lookup and online execution paths.
  In the public branch, lookup evaluation is supported and online evaluation raises an explicit unsupported-mode error.

- **`optimizer_support.py`**
  BO-specific helper functions such as Pareto updates, hypervolume utilities, estimator configuration, and training-error helpers.

- **`config/`**
  Split configuration modules for:
  - canonical overall design space,
  - blackbox backend defaults,
  - Optuna backend defaults,
  - evaluation settings,
  - agentic-flow defaults.
  The package-level `build_dse_config()` assembles a fresh runtime config dictionary from these modules.

- **`skopt/`**
  Vendored and modified `scikit-optimize` code used by the phase-wise BO path.
  The main custom optimizer implementation lives in `skopt/optimizer/optimizer_multiobj.py`.

## Evaluation Modes

The runtime supports two evaluation modes.

- **`lookup_only`**
  Uses a precomputed design-space result file as a lookup table.

- **`online`**
  Not supported in the public branch. The retained helper functions raise a clear runtime error if this mode is requested.

## Relationship to Other Top-Level Packages

- `arch_simulation/` is retained only for public-safe helpers and static config files.
- `dse_analysis/` provides result-history analysis and prompt-support tooling, but is not part of the core runtime loop.

## Usage

Typical entrypoints are provided outside this package under `scripts/`, for example:

```bash
python -m scripts.dse.run_optuna_dse --help
```

# Multi-Agent DSE Framework

## Overview

This repository implements _AgenticDSE_: A Multi-Agent Design Space Exploration (DSE) Framework with Multi-Phase Bayesian Optimization for Chiplet Accelerators.
It combines:

- agent-driven iteration and prompt construction,
- phase-wise Bayesian optimization and Optuna-based DSE,
- result analysis, warm-start sampling, and history querying.

The Bayesian optimization-based DSE is on [MultiObjectiveDSE](https://github.com/multiobjectiveDSE) for the optimization core.

## Requirements

### Recommended System

- Ubuntu 20.04 or later
- Python 3.12
- Conda for environment management
- (Optional) Ollama for local model serving

### Environment Setup

1. **Create a virtual environment**
   It is recommended to use Conda to manage the environment.
   ```bash
   conda create -n agentic_dse python=3.12
   conda activate agentic_dse
   ```

2. **Install Python dependencies from `pyproject.toml`**
   ```bash
   pip install -e .
   ```

3. **(Optional) Install Ollama for local model serving**
   Follow the instructions at [Ollama's website](https://ollama.com/download/linux) to set up Ollama on your machine.

### Model Serving

`scripts/dev/env.sh` provides a simple source-able block that activates the `agentic_dse` Conda env and exports provider/model names.

Example minimal block:

```bash
export OPENAI_API_KEY="YOUR-OPENAI-API-KEY-HERE"
export ORCH_PROVIDER="openai"
export ANALYST_PROVIDER="openai"
export ENGINEER_PROVIDER="openai"
export ORCH_MODEL="gpt-4o"
export ANALYST_MODEL="gpt-4o"
export ENGINEER_MODEL="gpt-4o"
```

Source the script before running the agent entrypoint:

```bash
source scripts/dev/env.sh
python run_AgenticDSE.py
```

For local Ollama serving, flip the provider exports to `ollama` and point `OLLAMA_API_BASE_URL` (the script already includes that section commented out).

## Run _AgenticDSE_

```bash
python run_AgenticDSE.py
```

### DSE Configurations

We use config files in `./design_space_exploration/configs/` to specify DSE parameters, which are loaded by the main entrypoint.

## Project Structure

The repository is organized by responsibility rather than by a single `src/` bucket.

- **`run_AgenticDSE.py`**
  Main multi-agent orchestration entrypoint.

- **`agents/`**
  Agent factories and model-client setup for the orchestrator, analyst, and optimization engineer.

- **`prompts/`**
  System prompts and prompt/context construction helpers.

- **`agent_tools/`**
  Tool wrappers exposed to agents, including the DSE execution tool and history query tool.

- **`dse_analysis/`**
  Post-processing and history utilities used by agents and offline analysis.
  This package contains result-history analysis, visualization, diversity metrics, and initial-sampling helpers.

- **`design_space_exploration/`**
  The optimization runtime itself.
  This package contains the phase-wise BO runner, Optuna runner, DSE I/O helpers, point evaluation runtime, and the vendored `skopt` fork.
  See [`design_space_exploration/README.md`](design_space_exploration/README.md) for the internal layout.

- **`arch_simulation/`**
  Public-safe helper/config layer retained for DSE utilities.
  In this public branch, real online architecture evaluation is intentionally unsupported.

- **`scripts/`**
  Operational and offline CLI scripts, grouped by purpose.
  These are intended to be run from the repository root, typically via `python -m scripts.<group>.<name>` or the provided shell scripts.
  - `scripts/dse/`: DSE entrypoints and wrappers

- **`input_data/`**
  Lookup-based design-space data and precomputed exploration inputs.
  The public branch defaults to:
  - `input_data/demo_design_space.json`
  - `input_data/demo_initial_samples.json`

- **`iteration_data/`**
  Generated runtime outputs such as logs, result files, temporary config artifacts, and evaluation histories.

## Citation

If you find this repository useful, please consider citing our paper: Zhantong Zhu, Zhuolin Li, Kangbo Bai, Hongou Li, Tianyu Jia*, AgenticDSE: A Multi-Agent Design Space Exploration Framework with Multi-Phase Bayesian Optimization for Chiplet Accelerators, _63rd ACM/IEEE Design Automation Conference (DAC '26)_, July 2026.

```bibtex
@inproceedings{zhu_2026_agenticdse,
  title={{AgenticDSE}: A {Multi}-{Agent} {Design} {Space} {Exploration} {Framework} with {Multi}-{Phase} {Bayesian} {Optimization} for {Chiplet} {Accelerators}},
  author={Zhantong Zhu and Zhuolin Li and Kangbo Bai and Hongou Li and Tianyu Jia},
  booktitle={63rd ACM/IEEE Design Automation Conference (DAC '26)},
  year={2026},
  month={July},
}
```

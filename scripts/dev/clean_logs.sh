#!/bin/bash
# -----------------------------------------------------------------------------
# Script:      clean_logs.sh
# Description: Removes generated runtime logs and result artifacts.
# -----------------------------------------------------------------------------

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(realpath "${SCRIPT_DIR}/../..")"

rm -rf "${PROJECT_ROOT}/iteration_data/dse_logs"/*
rm -rf "${PROJECT_ROOT}/iteration_data/dse_results"/*
rm -rf "${PROJECT_ROOT}/iteration_data/optuna_logs"/*
rm -rf "${PROJECT_ROOT}/iteration_data/astrasim_results"/*
rm -rf "${PROJECT_ROOT}/iteration_data/agent_logs"/*
rm -rf "${PROJECT_ROOT}/iteration_data/iteration_counter.txt"
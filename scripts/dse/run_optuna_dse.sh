#!/bin/bash
# -----------------------------------------------------------------------------
# Script:      run_optuna_dse.sh
# Description: Runs Optuna DSE with preset arguments.
# -----------------------------------------------------------------------------

SCRIPT_DIR=$(dirname "$(realpath "$0")")
PROJECT_ROOT="$(realpath "${SCRIPT_DIR}/../..")"

cd "${PROJECT_ROOT}" || exit 1
python -m design_space_exploration.run_optuna_dse --num_chiplets "[4,8,12,16]" --num_arrays "[4,8,12,16]" --num_DRAM_dies "[2,3,4,6]" --array_width "[16,32,64,128]" --array_height "[16,32,64,128]" --sram_size_MB "[64]" --dram_type "['HBM3']" --d2d_type "['Standard']" --pp "[1]" --dp "[1]" --sampling_algo "TPE" --n_trials 70 --n_startup_trials 10 --n_ei_candidates 20 --seed 30 --evaluation_mode "lookup_only" --lookup_file "${PROJECT_ROOT}/input_data/demo_design_space.json"

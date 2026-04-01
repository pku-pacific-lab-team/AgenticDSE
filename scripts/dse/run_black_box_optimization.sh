#!/bin/bash
# -----------------------------------------------------------------------------
# Script:      run_black_box_optimization.sh
# Description: Runs black-box DSE optimization with preset arguments.
# -----------------------------------------------------------------------------

SCRIPT_DIR=$(dirname "$(realpath "$0")")
PROJECT_ROOT="$(realpath "${SCRIPT_DIR}/../..")"

cd "${PROJECT_ROOT}" || exit 1
python -m scripts.dse.run_black_box_optimization --num_chiplets "[4,8,12,16]" --num_arrays "[4,8,12,16]" --num_DRAM_dies "[2,3,4,6]" --array_width "[16,32,64,128]" --array_height "[16,32,64,128]" --sram_size_MB "[64]" --dram_type "['HBM3']" --d2d_type "['Standard']" --pp "[1]" --dp "[1]" --output_dir "${PROJECT_ROOT}/iteration_data/dse_results" --lookup_file_path "${PROJECT_ROOT}/input_data/demo_design_space.json"

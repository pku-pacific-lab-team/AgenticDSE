# -----------------------------------------------------------------------------
# Script:      run_black_box_optimization.py
# Description: CLI for black-box Bayesian DSE optimization.
# -----------------------------------------------------------------------------

import argparse
import os
from typing import Any, Dict, List, Optional

from design_space_exploration.phase_wise_dse_runner import run_dse_optimization
from design_space_exploration.config import build_dse_config


def run_black_box_optimization(design_space: Dict[str, Any], output_dir: str, lookup_file_path: Optional[str], warm_start_file: str):
    """
    Runs black-box optimization on the provided design space and saves results to the output directory.

    Args:
        design_space (Dict[str, Any]): The design space definition.
        output_dir (str): Directory to save optimization results.
        lookup_file_path (str | None): Optional lookup dataset path.
    """
    case_name = "black_box_optimization_case"

    # This should be a subset of the full design space
    refined_design_space = {}
    # refined_design_space = {
    #     "num_chiplets": [4],
    #     "num_arrays": [4, 8],
    #     "num_DRAM_dies": [2, 3],
    #     "array_width": [16],
    #     "array_height": [16],
    #     "sram_size_MB": [6],
    #     "dram_type": ["HBM2"],
    #     "d2d_type": ["Standard"],
    #     "pp": [1],
    #     "dp": [1]
    # }

    dse_config = build_dse_config()
    if lookup_file_path:
        dse_config['lookup_file_path'] = lookup_file_path
        dse_config['evaluation_mode'] = 'lookup_only'

    dse_config['candidate_space_pruning'] = refined_design_space

    run_dse_optimization(
        case_name=case_name, design_space=design_space, dse_config=dse_config, output_dir=output_dir, warm_start_file=warm_start_file
    )


def parse_list_arg(arg_str: str) -> List[Any]:
    """Parse a string like '[1,2,3]' or "['a','b']" into a list of values."""
    arg_str = arg_str.strip().strip('[]')
    items = [item.strip() for item in arg_str.split(',')]

    # Try to convert to int, then float, otherwise keep as string
    result = []
    for item in items:
        # Clean quotes from string items like "'HBM2'" to "HBM2"
        clean_item = item.strip("'\"")
        try:
            result.append(int(clean_item))
        except ValueError:
            try:
                result.append(float(clean_item))
            except ValueError:
                result.append(clean_item)
    return result


def main():
    """
    Main function to parse command-line arguments and run the black-box optimization.
    """
    parser = argparse.ArgumentParser(
        description="Run black-box optimization on a given design space. Deprecated helper script.", formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--output_dir", type=str, help="Directory to save optimization results.")
    parser.add_argument("--lookup_file_path", type=str, default=None, help="Optional lookup dataset file path.")
    parser.add_argument("--warm_start_file", type=str, default="", help="Path to warm-start file for model selection.")
    parser.add_argument("--num_chiplets", type=str, default="[4,8,12,16]", help="List of chiplet counts")
    parser.add_argument("--num_arrays", type=str, default="[4,8,12,16]", help="List of array counts")
    parser.add_argument("--num_DRAM_dies", type=str, default="[2,4,6]", help="List of DRAM die counts")
    parser.add_argument("--array_width", type=str, default="[16,32,64,128]", help="List of array widths")
    parser.add_argument("--array_height", type=str, default="[16,32,64,128]", help="List of array heights")
    parser.add_argument("--sram_size_MB", type=str, default="[64]", help="List of SRAM sizes in MB")
    parser.add_argument("--dram_type", type=str, default="['HBM3']", help="List of DRAM types")
    parser.add_argument("--d2d_type", type=str, default="['Standard']", help="Type of D2D interconnect")
    parser.add_argument("--pp", type=str, default="[1]", help="List of pipeline parallel degrees")
    parser.add_argument("--dp", type=str, default="[1]", help="List of data parallel degrees")

    args = parser.parse_args()

    # Parse design space from arguments
    design_space = {
        "num_chiplets": parse_list_arg(args.num_chiplets),
        "num_arrays": parse_list_arg(args.num_arrays),
        "num_DRAM_dies": parse_list_arg(args.num_DRAM_dies),
        "array_width": parse_list_arg(args.array_width),
        "array_height": parse_list_arg(args.array_height),
        "sram_size_MB": parse_list_arg(args.sram_size_MB),
        "dram_type": parse_list_arg(args.dram_type),
        "d2d_type": parse_list_arg(args.d2d_type),
        "pp": parse_list_arg(args.pp),
        "dp": parse_list_arg(args.dp),
    }

    run_black_box_optimization(
        design_space=design_space, output_dir=args.output_dir, lookup_file_path=args.lookup_file_path, warm_start_file=args.warm_start_file
    )


if __name__ == '__main__':
    main()

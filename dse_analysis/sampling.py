# -----------------------------------------------------------------------------
# Script:      sampling.py
# Description: Generates warm-start and initial DSE sample sets.
# -----------------------------------------------------------------------------

import argparse
import os
import sys
import json
import random
import numpy as np
from datetime import datetime
from typing import Dict, Any, List, Optional

_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def perform_initial_sampling(
    input_filepath: str,
    n_samples: int,
    sampling_mode: str = 'lhs',
    output_filepath: Optional[str] = None,
) -> str:
    """
    Performs initial sampling. Supports two modes:
    1. 'lookup': Fast random sampling from a pre-evaluated DSE results file.
    2. 'lhs': Selects well-distributed points from a pre-evaluated file using Latin Hypercube Sampling.

    Args:
        input_filepath (str): Path to the JSON file containing the design space definition and pre-evaluated points.
        n_samples (int): Number of samples to generate.
        sampling_mode (str): The sampling mode to use ('lookup' or 'lhs').

    Returns:
        str: The path to the newly created JSON file containing the sampled results.

    Raises:
        FileNotFoundError: If the input file does not exist.
        ValueError: If the input file is malformed or the mode is invalid.
    """
    # --- 1. Load Design Space Definition ---
    print(f"Loading design space definition from: {input_filepath}")
    if not os.path.exists(input_filepath):
        raise FileNotFoundError(f"Error: Input file not found at '{input_filepath}'")

    try:
        with open(input_filepath, 'r') as f:
            source_data = json.load(f)

        # For both modes, we need the design space definition
        design_space = source_data.get("design_space", source_data)  # Handle both full results and simple space files
        if not design_space:
            raise ValueError("'design_space' key not found in the input file.")

    except (json.JSONDecodeError, ValueError) as e:
        raise ValueError(f"Error processing input file '{input_filepath}': {e}")

    # --- 2. Perform Sampling Based on Mode ---
    if sampling_mode == 'lookup':
        sampled_results = _sample_from_lookup(source_data, n_samples)
        optimizer_type = "Initial Sampling (Lookup)"
        sampling_algo = "random_lookup"
    elif sampling_mode == 'lhs':
        # This now uses the custom LHS implementation to select from the lookup table
        sampled_results = _sample_with_custom_lhs(source_data, n_samples)
        optimizer_type = "Initial Sampling (LHS)"
        sampling_algo = "latin_hypercube_selection"
    else:
        raise ValueError(f"Invalid sampling_mode: '{sampling_mode}'. Must be 'lookup' or 'lhs'.")

    # --- 3. Write the Sampled Subset to a New File ---
    if output_filepath is None:
        output_filename = f'initial_sampling_{sampling_mode}_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json'
        output_filepath = os.path.join(_project_root, 'iteration_data/dse_results', output_filename)
    else:
        output_filename = os.path.basename(output_filepath)
    os.makedirs(os.path.dirname(output_filepath), exist_ok=True)

    output_data: Dict[str, Any] = {
        "dse_start_timestamp": datetime.now().isoformat(),
        "design_space": design_space,
        "optimizer_type": optimizer_type,
        "sampling_algo": sampling_algo,
        "misc_info": {
            "n_trials": len(sampled_results),
            "source_file": os.path.basename(input_filepath),
        },
        "iteration_results": sampled_results,
    }

    try:
        with open(output_filepath, 'w') as f:
            json.dump(output_data, f, indent=4)
        print(f"\nSampling complete. Results saved to '{output_filename}'")
        print(f"A total of {len(sampled_results)} design points were written.")
    except Exception as e:
        raise RuntimeError(f"Error writing output file '{output_filepath}': {e}")

    return output_filepath


def _sample_from_lookup(source_data: Dict[str, Any], n_samples: int) -> List[Dict[str, Any]]:
    """Performs random sampling from a list of pre-evaluated results."""
    all_results = source_data.get("iteration_results", [])
    if not all_results:
        raise ValueError("'iteration_results' key is empty or not found for 'lookup' mode.")

    total_available_points = len(all_results)
    print(f"Successfully loaded {total_available_points} evaluated design points for lookup.")

    num_to_sample = min(n_samples, total_available_points)
    print(f"Randomly sampling {num_to_sample} configurations from the loaded results...")

    sampled_results = random.sample(all_results, num_to_sample)
    for result in sampled_results:
        result['source'] = 'initial_sampling_lookup'
    return sampled_results


def _sample_with_custom_lhs(source_data: Dict[str, Any], n_samples: int) -> List[Dict[str, Any]]:
    """Selects well-distributed points from a lookup table using Latin Hypercube Sampling."""
    design_space = source_data.get("design_space")
    all_results = source_data.get("iteration_results", [])

    if not all_results:
        raise ValueError("'iteration_results' key is empty or not found for 'lhs' mode.")
    if not design_space:
        raise ValueError("'design_space' key not found in the input file for 'lhs' mode.")

    print(f"Generating {n_samples} configurations using LHS to select from {len(all_results)} pre-evaluated points...")

    # 1. Create a fast lookup map from the pre-evaluated results.
    # The key is a hashable tuple of the configuration's items.
    lookup_map = {tuple(sorted(res['dse_config'].items())): res for res in all_results}

    # 2. Generate ideal, well-distributed points using the custom LHS sampler.
    param_names = list(design_space.keys())
    dimensions = [design_space[p] for p in param_names]
    from design_space_exploration.skopt.sampler.lhs import Lhs

    lhs_sampler = Lhs(criterion="maximin", iterations=1000)
    generated_points = lhs_sampler.generate(dimensions=dimensions, n_samples=n_samples, random_state=42)

    # 3. Find the generated configurations in the lookup map.
    sampled_points = []
    found_count = 0
    for point_values in generated_points:
        # Convert NumPy types to native Python types for dictionary key consistency
        native_point_values = [int(v) if isinstance(v, np.integer) else v for v in point_values]
        config = dict(zip(param_names, native_point_values))

        # Create the same hashable key to search in our map
        config_key = tuple(sorted(config.items()))

        if config_key in lookup_map:
            found_point = lookup_map[config_key]
            found_point['source'] = 'initial_sampling_lhs'
            sampled_points.append(found_point)
            found_count += 1
        else:
            print(f"Warning: LHS-generated config not found in lookup table: {config}")

    if found_count < n_samples:
        print(f"Warning: Only found {found_count} of the {n_samples} LHS-generated points in the lookup table.")

    return sampled_points


if __name__ == "__main__":
    """
    Provides a command-line interface for the sampling function.
    """
    parser = argparse.ArgumentParser(description="Perform Initial Sampling from a Design Space File.")
    parser.add_argument("--input-file", type=str, required=True, help="Path to the JSON file containing the design space definition.")
    parser.add_argument("--n-samples", type=int, default=100, help="Number of samples to generate.")
    parser.add_argument(
        "--mode",
        type=str,
        default='lhs',
        choices=['lookup', 'lhs'],
        help="Sampling mode: 'lookup' for random sampling, 'lhs' for LHS-based selection.",
    )
    parser.add_argument("--output-path", "--output_path", dest="output_path", type=str, default=None, help="Optional explicit output path.")
    args = parser.parse_args()

    try:
        result_file = perform_initial_sampling(
            input_filepath=args.input_file,
            n_samples=args.n_samples,
            sampling_mode=args.mode,
            output_filepath=args.output_path,
        )
        print(f"\nSuccessfully created initial sample file: {result_file}")
    except (FileNotFoundError, ValueError, RuntimeError, ImportError) as e:
        print(f"\nAn error occurred: {e}", file=sys.stderr)
        sys.exit(1)

# -----------------------------------------------------------------------------
# Script:      history.py
# Description: Loads, queries, and summarizes DSE history data.
# -----------------------------------------------------------------------------

import argparse
import os
import json
import itertools
import numpy as np
from collections import Counter
from typing import List, Dict, Any, Tuple, Set, Optional
from datetime import datetime
from pathlib import Path

_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

from dse_analysis.visualization import plot_pareto_front, plot_design_space_heatmap, plot_objective_tradeoff


def load_design_space(json_file_path: str) -> Dict[str, List[Any]]:
    """
    Load design space from a JSON file.

    Args:
        json_file_path: Path to the JSON file containing optimization results
    Returns:
        A dictionary mapping parameter names to lists of allowed values
    """
    if not os.path.exists(json_file_path):
        raise FileNotFoundError(f"Design space file not found: {json_file_path}")

    with open(json_file_path, 'r') as f:
        data = json.load(f)

    if not isinstance(data, dict):
        raise ValueError("Invalid format for DSE result file.")

    design_space = data["design_space"]
    return design_space


def load_refined_space_from_results(json_file_path: str) -> Optional[Dict[str, Any]]:
    """
    Loads the refined design space from a previous DSE results JSON file.
    Args:
        json_file_path: Path to the JSON file from a DSE run.

    Returns:
        A dictionary representing the refined design space, or None if not found.
    """
    if not os.path.exists(json_file_path):
        return None
    with open(json_file_path, 'r') as f:
        data = json.load(f)

    # Find the refined design space from the previous exploration phase
    refined_design_space = data.get('misc_info', {}).get('candidate_space_pruning', None)

    return refined_design_space


def load_optimization_history(json_file_path: str, load_newly_added: bool = False) -> List[Dict[str, Any]]:
    """
    Load optimization history from a JSON file.
    This function can handle three formats:
    1. New format: A dictionary with an 'iteration_results' key containing a list of iterations.
    2. Old format: A simple list of iteration dictionaries.
    3. Deprecated Optuna format: A dictionary with 'all_completed_trials' or 'best_trials'.

    Args:
        json_file_path: Path to the JSON file containing optimization history

    Returns:
        List of iteration dictionaries
    """
    if not os.path.exists(json_file_path):
        raise FileNotFoundError(f"Optimization history file not found: {json_file_path}")

    with open(json_file_path, 'r') as f:
        data = json.load(f)

    # Handle different JSON structures
    if isinstance(data, dict):
        # New DSE results format with metadata
        if "iteration_results" in data and isinstance(data["iteration_results"], list):
            iteration_results = data["iteration_results"]
            if load_newly_added:
                return [record for record in iteration_results if record.get("source") == "exploration" or not record.get("source")]
            else:
                return iteration_results
        # Deprecated Optuna results file format
        elif "all_completed_trials" in data:
            return data["all_completed_trials"]
        elif "best_trials" in data:
            return data["best_trials"]
        else:
            if "iteration" in data and "objectives" in data:
                return [data]
            raise ValueError("Unrecognized dictionary format in JSON file. Expected 'iteration_results' key.")
    elif isinstance(data, list):
        return data
    else:
        raise ValueError("JSON file must contain a list or a dictionary.")


def uniquify_iterations(iterations: List[Dict[str, Any]], verbose: bool = False) -> List[Dict[str, Any]]:
    """
    Remove duplicate iterations based on design space configuration and timestamp.
    Keeps the first (oldest) iteration for each unique design space.

    Args:
        iterations: List of iteration dictionaries
        verbose: If True, print detailed information about removed duplicates

    Returns:
        List of unique iterations
    """
    seen_configs: Dict[str, Dict[str, Any]] = {}
    duplicate_count = 0
    objective_mismatches = []

    for iteration in iterations:
        # Extract design space config
        if "dse_config" in iteration:
            dse_config = iteration["dse_config"]
        else:
            raise ValueError("Iteration missing 'dse_config' field")

        # Create a hashable key from the design config
        config_key = tuple(sorted(dse_config.items()))

        # Parse timestamp
        timestamp_str = iteration.get("timestamp", "")
        try:
            timestamp = datetime.fromisoformat(timestamp_str)
        except (ValueError, AttributeError):
            timestamp = datetime.min

        # Keep the most recent iteration for this config
        if config_key not in seen_configs:
            # This is the first time we see this config, so we keep it.
            seen_configs[config_key] = iteration
        else:
            # This is a duplicate.
            duplicate_count += 1
            existing_iteration = seen_configs[config_key]

            if verbose:
                print(f"\n Found duplicate design config (keeping original):")
                print(f"   Design config: {dse_config}")
                print(f"   Existing timestamp: {existing_iteration.get('timestamp', '')}")
                print(f"   Duplicate timestamp: {timestamp_str}")

            # Check if objectives match for the same design config
            existing_objectives = existing_iteration.get("objectives")
            current_objectives = iteration.get("objectives")

            if existing_objectives and current_objectives:
                # Extract objective values
                if isinstance(existing_objectives, list) and isinstance(current_objectives, list):
                    existing_vals = (float(existing_objectives[0]), float(existing_objectives[1]))
                    current_vals = (float(current_objectives[0]), float(current_objectives[1]))
                elif isinstance(existing_objectives, dict) and isinstance(current_objectives, dict):
                    existing_vals = (float(existing_objectives.get("cycles_per_token", 0)), float(existing_objectives.get("total_cost_usd", 0)))
                    current_vals = (float(current_objectives.get("cycles_per_token", 0)), float(current_objectives.get("total_cost_usd", 0)))
                else:
                    existing_vals = None
                    current_vals = None

                # Check for mismatches (allow small floating point tolerance)
                if existing_vals and current_vals:
                    tolerance = 1e-6
                    latency_diff = abs(existing_vals[0] - current_vals[0])
                    cost_diff = abs(existing_vals[1] - current_vals[1])

                    if latency_diff > tolerance or cost_diff > tolerance:
                        objective_mismatches.append(
                            {
                                "dse_config": dse_config,
                                "existing_objectives": existing_vals,
                                "current_objectives": current_vals,
                                "existing_timestamp": existing_timestamp_str,
                                "current_timestamp": timestamp_str,
                                "latency_diff": latency_diff,
                                "cost_diff": cost_diff,
                            }
                        )

                        if verbose:
                            print(f"\nWARNING: Objective mismatch for same design config!")
                            print(f"   Design config: {dse_config}")
                            print(
                                f"   Existing objectives: latency={existing_vals[0]:.2f}, cost={existing_vals[1]:.2f} (timestamp: {existing_timestamp_str})"
                            )
                            print(f"   Current objectives:  latency={current_vals[0]:.2f}, cost={current_vals[1]:.2f} (timestamp: {timestamp_str})")
                            print(f"   Differences: latency_diff={latency_diff:.4f}, cost_diff={cost_diff:.4f}")

    # Assert that there are no objective mismatches
    if objective_mismatches:
        print(f"\nERROR: Found {len(objective_mismatches)} objective mismatches for identical design configs!")
        print("This indicates non-deterministic simulation results or data corruption.")
        print("\nMismatched entries:")
        for i, mismatch in enumerate(objective_mismatches[:5], 1):  # Show first 5
            print(f"\n{i}. Design: {mismatch['dse_config']}")
            print(f"   Existing: latency={mismatch['existing_objectives'][0]:.2f}, cost={mismatch['existing_objectives'][1]:.2f}")
            print(f"   Current:  latency={mismatch['current_objectives'][0]:.2f}, cost={mismatch['current_objectives'][1]:.2f}")
            print(f"   Diff:     latency_diff={mismatch['latency_diff']:.4f}, cost_diff={mismatch['cost_diff']:.4f}")

        if len(objective_mismatches) > 5:
            print(f"\n... and {len(objective_mismatches) - 5} more mismatches")

        raise AssertionError(
            f"Objective values do not match for {len(objective_mismatches)} identical design configurations. "
            "Please investigate data integrity or simulation determinism."
        )

    if verbose or duplicate_count > 0:
        print(f"\nUniquification Summary:")
        print(f"   Total iterations: {len(iterations)}")
        print(f"   Unique configs: {len(seen_configs)}")
        print(f"   Duplicates removed: {duplicate_count}")
        print(f"   Objective mismatches: {len(objective_mismatches)}")

    return list(seen_configs.values())


def is_dominated(point: Tuple[float, float], other_point: Tuple[float, float]) -> bool:
    """
    Check if a point is dominated by another point (for minimization).
    Point A dominates point B if A is better or equal in all objectives and strictly better in at least one.

    Args:
        point: (objective1, objective2) to check
        other_point: (objective1, objective2) to compare against

    Returns:
        True if point is dominated by other_point
    """
    better_or_equal = all(other_point[i] <= point[i] for i in range(len(point)))
    strictly_better = any(other_point[i] < point[i] for i in range(len(point)))

    return better_or_equal and strictly_better


def find_pareto_front(iterations: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Find the Pareto front from a list of optimization iterations.
    Assumes minimization for both objectives.

    Args:
        iterations: List of iteration dictionaries with 'objectives' field

    Returns:
        List of non-dominated iterations (Pareto optimal solutions)
    """
    if not iterations:
        return []

    # Filter out iterations without valid objectives
    valid_iterations = []
    for iteration in iterations:
        objectives = iteration.get("objectives")
        if objectives and len(objectives) >= 2:
            # Handle both list and dict formats
            if isinstance(objectives, dict):
                obj1 = objectives.get("cycles_per_token")
                obj2 = objectives.get("total_cost_usd")
                if obj1 is not None and obj2 is not None:
                    iteration["_parsed_objectives"] = (float(obj1), float(obj2))
                    valid_iterations.append(iteration)
            elif isinstance(objectives, list) and len(objectives) >= 2:
                iteration["_parsed_objectives"] = (float(objectives[0]), float(objectives[1]))
                valid_iterations.append(iteration)

    if not valid_iterations:
        return []

    # Find Pareto front using pairwise comparison
    pareto_front = []

    for i, iteration in enumerate(valid_iterations):
        point = iteration["_parsed_objectives"]
        is_pareto_optimal = True

        # Check if this point is dominated by any other point
        for j, other_iteration in enumerate(valid_iterations):
            if i == j:
                continue

            other_point = other_iteration["_parsed_objectives"]

            if is_dominated(point, other_point):
                is_pareto_optimal = False
                break

        if is_pareto_optimal:
            pareto_front.append(iteration)

    # Sort by first objective for easier visualization
    pareto_front.sort(key=lambda x: x["_parsed_objectives"][0])

    # Clean up temporary field
    for iteration in valid_iterations:
        if "_parsed_objectives" in iteration:
            del iteration["_parsed_objectives"]

    return pareto_front


def analyze_pareto_front_diversity(
    pareto_front: List[Dict[str, Any]],
    all_points: List[Dict[str, Any]],
    max_latency_threshold: Optional[float] = 5e6,
    max_cost_threshold: Optional[float] = 6e4,
) -> Dict[str, Any]:
    """
    Analyzes the diversity and spread of points on the Pareto front.
    Can focus analysis within user-defined thresholds for latency and cost.

    Args:
        pareto_front: A list of Pareto-optimal design points.
        all_points: A list of all evaluated design points (used as fallback for normalization).
        max_latency_threshold: The upper bound for latency for normalization and filtering.
        max_cost_threshold: The upper bound for cost for normalization and filtering.

    Returns:
        A dictionary with diversity metrics.
    """
    # Filter Pareto points to be within the specified thresholds
    if max_latency_threshold is not None or max_cost_threshold is not None:
        focused_pareto_front = []
        for p in pareto_front:
            obj = p.get("objectives")
            if isinstance(obj, list) and len(obj) >= 2:
                lat, cost = float(obj[0]), float(obj[1])
            elif isinstance(obj, dict):
                lat = float(obj.get("cycles_per_token", float('inf')))
                cost = float(obj.get("total_cost_usd", float('inf')))
            else:
                continue  # Skip points without valid objectives

            lat_ok = (max_latency_threshold is None) or (lat <= max_latency_threshold)
            cost_ok = (max_cost_threshold is None) or (cost <= max_cost_threshold)

            if lat_ok and cost_ok:
                focused_pareto_front.append(p)
        pareto_front = focused_pareto_front  # Use the filtered list for analysis

    if len(pareto_front) < 2:
        return {"error": "Not enough points in the focused region for diversity analysis."}

    # Set normalization bounds based on thresholds if provided
    if max_latency_threshold is not None and max_cost_threshold is not None:
        min_vals = np.array([0.0, 0.0])
        max_vals = np.array([max_latency_threshold, max_cost_threshold])
    else:
        # Fallback to using all points if thresholds are not fully provided
        if not all_points:
            return {"error": "No points available for normalization."}
        all_objectives = []
        for p in all_points:
            obj = p.get("objectives")
            if isinstance(obj, list) and len(obj) >= 2:
                all_objectives.append((float(obj[0]), float(obj[1])))
            elif isinstance(obj, dict):
                all_objectives.append((float(obj.get("cycles_per_token", 0)), float(obj.get("total_cost_usd", 0))))
        if not all_objectives:
            return {"error": "No objectives found in all_points for normalization."}
        all_objectives_np = np.array(all_objectives)
        min_vals = np.min(all_objectives_np, axis=0)
        max_vals = np.max(all_objectives_np, axis=0)

    ranges = max_vals - min_vals
    ranges[ranges == 0] = 1  # Avoid division by zero

    # Extract and normalize Pareto front objectives
    pareto_objectives = []
    for p in pareto_front:
        obj = p.get("objectives")
        if isinstance(obj, list) and len(obj) >= 2:
            pareto_objectives.append((float(obj[0]), float(obj[1])))
        elif isinstance(obj, dict):
            pareto_objectives.append((float(obj.get("cycles_per_token", 0)), float(obj.get("total_cost_usd", 0))))

    pareto_np = np.array(pareto_objectives)
    normalized_pareto = (pareto_np - min_vals) / ranges

    # Sort by the first objective (latency)
    sort_indices = normalized_pareto[:, 0].argsort()
    normalized_pareto = normalized_pareto[sort_indices]
    # Also sort the original pareto_np to match for denormalization
    pareto_np_sorted = pareto_np[sort_indices]

    # Calculate Euclidean distances between adjacent points
    distances = np.linalg.norm(np.diff(normalized_pareto, axis=0), axis=1)

    if distances.size == 0:
        return {"error": "Could not compute distances."}

    max_gap = np.max(distances)
    avg_gap = np.mean(distances)
    max_gap_idx = np.argmax(distances)

    # Identify the region of the largest gap
    point1_norm = normalized_pareto[max_gap_idx]
    point2_norm = normalized_pareto[max_gap_idx + 1]

    # Denormalize to provide context in original units
    point1_orig = pareto_np_sorted[max_gap_idx]
    point2_orig = pareto_np_sorted[max_gap_idx + 1]

    # Characterize the region of the largest gap
    gap_midpoint_norm = (point1_norm + point2_norm) / 2
    gap_region = "balanced"
    # Define regions based on normalized objectives (latency, cost)
    if gap_midpoint_norm[0] < 0.33:
        gap_region = "high-performance / low-latency"
    elif gap_midpoint_norm[1] < 0.33:
        gap_region = "low-cost"

    gap_summary = (
        f"The largest gap is in the **{gap_region} region**, between the point with latency={point1_orig[0]:.0f}, cost=${point1_orig[1]:.2f} "
        f"and the point with latency={point2_orig[0]:.0f}, cost=${point2_orig[1]:.2f}."
    )

    return {
        "num_pareto_points": len(pareto_front),
        "normalized_spread": np.linalg.norm(normalized_pareto[0] - normalized_pareto[-1]),
        "average_gap": avg_gap,
        "max_gap": max_gap,
        "max_gap_summary": gap_summary,
        "gap_to_average_ratio": max_gap / avg_gap if avg_gap > 0 else 0,
        "largest_gap_region": gap_region,  # Add the region for direct use
    }


def get_parameter_trend_analysis(global_pareto_front: List[Dict[str, Any]], all_unique_points: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Analyzes parameter distribution to identify trends. Analyzes three distinct groups:
    1. All points on the global Pareto front.
    2. The absolute best-performing (lowest latency) points from all evaluations.
    3. The absolute lowest-cost points from all evaluations.

    Args:
        global_pareto_front: A list of all globally optimal points.
        all_unique_points: A list of all unique points ever evaluated.

    Returns:
        A dictionary containing analysis for the three groups.
    """
    if not global_pareto_front:
        return {}

    def _analyze_subset(points: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not points:
            return {"count": 0, "param_trends": {}}

        param_value_counts = {}

        for point in points:
            config = point.get("dse_config", {})
            for param, value in config.items():
                if param not in param_value_counts:
                    param_value_counts[param] = Counter()
                # Convert list values to tuples to make them hashable for the Counter
                value_key = tuple(value) if isinstance(value, list) else value
                param_value_counts[param][value_key] += 1

        # Find the most common value for each parameter
        trends = {}
        for param, counts in param_value_counts.items():
            if counts:
                most_common_item = counts.most_common(1)[0]
                most_common_value = most_common_item[0]
                # Convert tuple back to list if it was a list originally
                if isinstance(most_common_value, tuple) and len(most_common_value) == 1:
                    most_common_value = list(most_common_value)

                occurrence_count = most_common_item[1]
                frequency = occurrence_count / len(points)
                trends[param] = {"most_common_value": most_common_value, "frequency": f"{frequency:.0%}"}
        return {"count": len(points), "param_trends": trends}

    n_points = len(all_unique_points)
    top_n = min(10, max(5, int(n_points * 0.1)))
    sorted_by_latency = sorted(all_unique_points, key=lambda p: p.get("objectives", [float('inf')])[0])
    global_top_latency_points = sorted_by_latency[:top_n]
    sorted_by_cost = sorted(all_unique_points, key=lambda p: p.get("objectives", [0, float('inf')])[1])
    global_top_cost_points = sorted_by_cost[:top_n]

    analysis_results = {
        "all_pareto_points": _analyze_subset(global_pareto_front),
        "global_best_performance": _analyze_subset(global_top_latency_points),
        "global_best_cost": _analyze_subset(global_top_cost_points),
    }

    return analysis_results


def update_and_get_pareto_fronts(
    global_history_path: str,
    current_iteration_results_path: str,
    is_initial_sampling: bool = False,
    iteration_num: int = 0,
    verbose: bool = False,
    max_latency_threshold: Optional[float] = None,
    max_cost_threshold: Optional[float] = None,
):
    """
    Updates the global optimization history with new results and identifies Pareto fronts.

    This function performs the core logic for iterative DSE:
    1. Loads the historical database of all unique points sampled so far.
    2. Loads the new points from the current DSE iteration.
    3. Combines and de-duplicates them to create an updated global set of points.
    4. Calculates the new Global Pareto Front from all points.
    5. Calculates the Local Pareto Front from only the current iteration's points.
    6. Identifies which points on the Global Pareto Front are new.
    7. Saves the updated global history.

    Args:
        global_history_path (str): Path to the JSON file storing the global history
        current_iteration_results_path (str): Path to the JSON file from the most recent DSE run.
        verbose (bool): If True, print detailed logs.
        max_latency_threshold (Optional[float]): The latency threshold for diversity analysis.
        max_cost_threshold (Optional[float]): The cost threshold for diversity analysis.

    Returns:
        Dict[str, Any]: A dictionary containing 'global_pareto_front',
                        'local_pareto_front', and 'newly_added_to_global_front'.
    """
    # Load Existing Global History
    all_past_points = []
    if os.path.exists(global_history_path):
        with open(global_history_path, 'r') as f:
            global_history = json.load(f)
            all_past_points = global_history.get("iteration_results", [])
        if verbose:
            print(f"Loaded {len(all_past_points)} points from existing global history: {global_history_path}")

    # Load Current Iteration Results
    load_newly_added = not is_initial_sampling
    current_iteration_points = load_optimization_history(current_iteration_results_path, load_newly_added=load_newly_added)
    if verbose:
        print(f"Loaded {len(current_iteration_points)} points from current iteration: {current_iteration_results_path}")

    # Calculate number of repetitice points before combining
    past_configs_set = {tuple(sorted(p['dse_config'].items())) for p in all_past_points}
    num_repetitive_points = 0
    if not is_initial_sampling:
        for p in current_iteration_points:
            current_config_key = tuple(sorted(p['dse_config'].items()))
            if current_config_key in past_configs_set:
                num_repetitive_points += 1

    if verbose and not is_initial_sampling:
        print(f"Identified {num_repetitive_points} repetitive points in current iteration already present in global history.")

    # Tag current points with their specific source
    source_tag = "initial_sampling" if is_initial_sampling else f"agent_iteration_{iteration_num-1}"
    for point in current_iteration_points:
        point["source"] = source_tag

    if verbose:
        print(f"Loaded and tagged {len(current_iteration_points)} points from current iteration with source='{source_tag}'")

    # Combine, Uniquify, and Calculate New Global State
    combined_points = all_past_points + current_iteration_points
    unique_total_points = uniquify_iterations(combined_points, verbose=verbose)

    # The new Global Pareto Front is calculated from ALL unique points ever seen
    new_global_pareto_front = find_pareto_front(unique_total_points)

    # Calculate Local Pareto Front
    # The Local Pareto Front is calculated from ONLY the points in the current iteration
    local_pareto_front = find_pareto_front(current_iteration_points)

    # Identify Newly Added Points
    past_pareto_points_set = {tuple(sorted(p['dse_config'].items())) for p in find_pareto_front(all_past_points)}
    newly_added_to_global_front = []
    for point in new_global_pareto_front:
        point_id = tuple(sorted(point['dse_config'].items()))
        if point_id not in past_pareto_points_set:
            # Mark the point as new for the orchestrator's benefit
            point_with_metadata = point.copy()
            point_with_metadata['is_new_on_global_front'] = True
            newly_added_to_global_front.append(point_with_metadata)

    # Save Updated Global History
    os.makedirs(os.path.dirname(global_history_path), exist_ok=True)
    updated_global_history = {
        "last_updated": datetime.now().isoformat(),
        "total_unique_points": len(unique_total_points),
        "global_pareto_front_size": len(new_global_pareto_front),
        "iteration_results": unique_total_points,
    }
    with open(global_history_path, 'w') as f:
        json.dump(updated_global_history, f, indent=2)
    if verbose:
        print(f"Global history updated and saved to: {global_history_path}")

    # Perform Parameter Trend Analysis
    param_trend_analysis = get_parameter_trend_analysis(new_global_pareto_front, unique_total_points)

    # Perform Diversity Analysis
    diversity_analysis = analyze_pareto_front_diversity(
        new_global_pareto_front, unique_total_points, max_latency_threshold=max_latency_threshold, max_cost_threshold=max_cost_threshold
    )

    return {
        "all_iterations": unique_total_points,  # Pass all points for other analyses
        "global_pareto_front": new_global_pareto_front,
        "local_pareto_front": local_pareto_front,
        "newly_added_to_global_front": newly_added_to_global_front,
        "parameter_trend_analysis": param_trend_analysis,
        "diversity_analysis": diversity_analysis,  # Include the new analysis
        "summary": {
            "global_front_size": len(new_global_pareto_front),
            "local_front_size": len(local_pareto_front),
            "num_newly_added_to_global": len(newly_added_to_global_front),
            "num_repetitive_points": num_repetitive_points,
        },
    }


def query_historical_data(global_history_path: str, filters: Dict[str, Any], max_results: int = 10) -> List[Dict[str, Any]]:
    """
    Queries the global DSE history database with a set of filters.

    Args:
        global_history_path: Path to the global history JSON file.
        filters: A dictionary of filters to apply.
                 Example: {"num_chiplets": 8, "cost": {"lt": 20000}}
                 Supported operators for numerical values: "lt", "gt", "lte", "gte".
                 Equality is checked for strings or numbers.
        max_results: The maximum number of results to return.

    Returns:
        A list of matching design point dictionaries, or an error message.
    """
    if not os.path.exists(global_history_path):
        return [{"error": f"History file not found at {global_history_path}"}]

    try:
        with open(global_history_path, 'r') as f:
            history = json.load(f)
    except (json.JSONDecodeError, IOError) as e:
        return [{"error": f"Failed to read or parse history file: {e}"}]

    all_points = history.get("iteration_results", [])
    if not all_points:
        return []

    matching_points = []
    for point in all_points:
        is_match = True
        for key, condition in filters.items():
            target_value = None
            if key in point.get("dse_config", {}):
                target_value = point["dse_config"][key]
            elif key == "latency":
                target_value = point.get("objectives", [None, None])[0]
            elif key == "cost":
                target_value = point.get("objectives", [None, None])[1]

            if target_value is None:
                is_match = False
                break

            if isinstance(condition, dict):  # Range query like {"lt": 10000}
                op, val = next(iter(condition.items()))
                if op == "lt" and not target_value < val:
                    is_match = False
                elif op == "gt" and not target_value > val:
                    is_match = False
                elif op == "lte" and not target_value <= val:
                    is_match = False
                elif op == "gte" and not target_value >= val:
                    is_match = False
                else:
                    is_match = False
            else:  # Equality query
                if target_value != condition:
                    is_match = False

            if not is_match:
                break

        if is_match:
            matching_points.append(point)

    # Sort by latency to return the best-performing matches first
    matching_points.sort(key=lambda p: p.get("objectives", [float('inf')])[0])

    return matching_points[:max_results]


def get_pareto_summary(pareto_front: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Generate a summary of the Pareto front.

    Args:
        pareto_front: List of Pareto optimal iterations

    Returns:
        Dictionary with summary statistics
    """
    if not pareto_front:
        return {
            "n_pareto_points": 0,
            "objectives_range": {},
        }

    # Extract objectives
    objectives_list = []
    for iteration in pareto_front:
        objectives = iteration.get("objectives")
        if isinstance(objectives, dict):
            obj1 = objectives.get("cycles_per_token")
            obj2 = objectives.get("total_cost_usd")
            if obj1 is not None and obj2 is not None:
                objectives_list.append((float(obj1), float(obj2)))
        elif isinstance(objectives, list) and len(objectives) >= 2:
            objectives_list.append((float(objectives[0]), float(objectives[1])))

    if not objectives_list:
        return {
            "n_pareto_points": len(pareto_front),
            "objectives_range": {},
        }

    latencies = [obj[0] for obj in objectives_list]
    costs = [obj[1] for obj in objectives_list]

    return {
        "n_pareto_points": len(pareto_front),
        "objectives_range": {
            "latency_cycles": {
                "min": min(latencies),
                "max": max(latencies),
                "range": max(latencies) - min(latencies),
            },
            "cost_usd": {
                "min": min(costs),
                "max": max(costs),
                "range": max(costs) - min(costs),
            },
        },
        "best_latency_config": pareto_front[latencies.index(min(latencies))].get("dse_config")
        or pareto_front[latencies.index(min(latencies))].get("params"),
        "best_cost_config": pareto_front[costs.index(min(costs))].get("dse_config") or pareto_front[costs.index(min(costs))].get("params"),
    }


def calculate_adrs(found_pareto_objectives: np.ndarray, true_pareto_objectives: np.ndarray) -> float:
    """
    Calculates the Average Distance from Reference Set (ADRS).
    This measures the average distance from each point in the true Pareto front
    to its nearest neighbor in the found Pareto front.
    Assumes objectives are already NORMALIZED.

    Args:
        found_pareto_objectives: Normalized objectives of the found Pareto front.
        true_pareto_objectives: Normalized objectives of the true Pareto front.

    Returns:
        The ADRS value. A lower value is better. Returns infinity if the found set is empty.
    """
    if found_pareto_objectives.shape[0] == 0 or true_pareto_objectives.shape[0] == 0:
        return np.inf

    total_min_distance = 0.0
    for p_true in true_pareto_objectives:
        # Calculate Euclidean distance from this true point to all found points
        distances = np.linalg.norm(found_pareto_objectives - p_true, axis=1)
        # Find the minimum distance
        total_min_distance += np.min(distances)

    return total_min_distance / true_pareto_objectives.shape[0]


def calculate_hypervolume_indicator(pareto_objectives: np.ndarray, reference_point: np.ndarray) -> float:
    """
    Calculates the 2D hypervolume indicator for a set of Pareto points.
    Assumes minimization of both objectives.

    Args:
        pareto_objectives: A 2D numpy array of shape (n_points, 2) for the Pareto front.
        reference_point: A 1D numpy array of shape (2,) representing the worst-case point.

    Returns:
        The calculated hypervolume.
    """
    if pareto_objectives.shape[0] == 0:
        return 0.0

    # Sort points by the first objective (e.g., latency)
    sorted_points = pareto_objectives[pareto_objectives[:, 0].argsort()]

    hypervolume = 0.0
    # Start with a point that is (ref_x, worst_y)
    last_y = reference_point[1]

    for i in range(sorted_points.shape[0]):
        # Width of the rectangle is the distance from the reference point in the x-dimension
        width = reference_point[0] - sorted_points[i, 0]
        # Height of the rectangle is the improvement in the y-dimension from the last point
        height = last_y - sorted_points[i, 1]

        if width > 0 and height > 0:
            hypervolume += width * height

        # Update the last_y to the current point's y-value
        last_y = sorted_points[i, 1]

    return hypervolume


def save_pareto_front(pareto_front: List[Dict[str, Any]], output_path: str) -> None:
    """
    Save the Pareto front to a JSON file.

    Args:
        pareto_front: List of Pareto optimal iterations
        output_path: Path to save the Pareto front JSON
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    output_data = {
        "timestamp": datetime.now().isoformat(),
        "n_pareto_points": len(pareto_front),
        "pareto_front": pareto_front,
        "summary": get_pareto_summary(pareto_front),
    }

    with open(output_path, 'w') as f:
        json.dump(output_data, f, indent=2)

    print(f"Pareto front saved to: {output_path}")


def analyze_optimization_history(
    json_file_path: str, output_dir: str = None, plot_pareto: bool = False, show_plot: bool = False, verbose: bool = False
) -> Dict[str, Any]:
    """
    Complete analysis pipeline for optimization history.

    Args:
        json_file_path: Path to the optimization history JSON file
        output_dir: Optional directory to save analysis results
        plot_pareto: Whether to generate Pareto front plot
        show_plot: Whether to display the plot interactively
        verbose: If True, print detailed information about duplicates

    Returns:
        Dictionary with analysis results
    """
    # Load data
    print(f"Loading optimization history from: {json_file_path}")
    iterations = load_optimization_history(json_file_path)
    print(f"Loaded {len(iterations)} iterations")

    # Uniquify
    unique_iterations = uniquify_iterations(iterations, verbose=verbose)
    print(f"Unique iterations: {len(unique_iterations)} (removed {len(iterations) - len(unique_iterations)} duplicates)")

    # Find Pareto front
    pareto_front = find_pareto_front(unique_iterations)
    print(f"Pareto front contains {len(pareto_front)} solutions")

    # Generate summary
    summary = get_pareto_summary(pareto_front)

    # Save results if output directory is provided
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

        # Save Pareto front
        pareto_path = os.path.join(output_dir, f"pareto_front_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
        save_pareto_front(pareto_front, pareto_path)

        # Save unique iterations
        unique_path = os.path.join(output_dir, f"unique_iterations_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
        with open(unique_path, 'w') as f:
            json.dump(unique_iterations, f, indent=2)
        print(f"Unique iterations saved to: {unique_path}")

        # Generate Pareto front plot if requested
        if plot_pareto and len(pareto_front) > 0:
            plot_output_path = os.path.join(output_dir, f"pareto_front_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png")
            print(f"Generating Pareto front plot...")
            plot_pareto_front(
                unique_iterations, pareto_front, output_path=plot_output_path, show_plot=show_plot, highlight_configs=["best_latency", "best_cost"]
            )

    return {
        "total_iterations": len(iterations),
        "unique_iterations": len(unique_iterations),
        "pareto_front": pareto_front,
        "summary": summary,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Manage and analyze optimization history")
    parser.add_argument("json_file", type=str, help="Path to optimization history JSON file")
    parser.add_argument("--output_dir", type=str, default=None, help="Directory to save analysis results")
    parser.add_argument("--print_summary", action="store_true", help="Print summary to console")
    parser.add_argument("--plot", action="store_true", help="Generate Pareto front plot")
    parser.add_argument("--show_plot", action="store_true", help="Display plot interactively")
    parser.add_argument("--verbose", action="store_true", help="Print detailed information about duplicates")

    args = parser.parse_args()

    # Default output directory
    if args.output_dir is None:
        args.output_dir = os.path.join(_project_root, "iteration_data", "analysis")

    # Run analysis
    results = analyze_optimization_history(args.json_file, args.output_dir, plot_pareto=args.plot, show_plot=args.show_plot, verbose=args.verbose)

    # Print summary if requested
    if args.print_summary:
        print("\n=== OPTIMIZATION HISTORY SUMMARY ===")
        print(f"Total iterations: {results['total_iterations']}")
        print(f"Unique configurations: {results['unique_iterations']}")
        print(f"Pareto optimal solutions: {len(results['pareto_front'])}")
        print("\n=== PARETO FRONT SUMMARY ===")
        print(json.dumps(results["summary"], indent=2))

# -----------------------------------------------------------------------------
# Script:      phase_wise_dse_runner.py
# Description: Runs phase-wise black-box Bayesian optimization for DSE.
# -----------------------------------------------------------------------------

from __future__ import annotations

import os
from datetime import datetime
from typing import Any, Dict

from design_space_exploration.skopt import Space
from design_space_exploration.skopt.space import Categorical
from design_space_exploration.phase_wise_optimizer import ParetoOptimizer
from design_space_exploration.io import initialize_dse_result_file
from design_space_exploration.evaluation_runtime import init_simulation


def create_problem_space(design_space_dict: Dict[str, Any]) -> Space:
    """Build a categorical skopt space from a design-space dictionary."""
    dimensions = []
    for name, categories in design_space_dict.items():
        dimensions.append(Categorical(categories, prior=None, transform="label", name=name))
    return Space(dimensions)


def run_dse_optimization(
    case_name: str,
    design_space: Dict[str, Any],
    dse_config: Dict[str, Any],
    output_dir: str,
    warm_start_file: str | None = None,
) -> str:
    """
    Run the full phase-wise DSE optimization flow and return the result file path.
    """
    print("=" * 60)
    print(f"DSE Optimization Runner: {case_name}")
    print("=" * 60)
    print(f"Config: {dse_config.get('n_init', 10)} initial points + {dse_config.get('n_iter', 40)} iterations")

    evaluation_mode = dse_config.get("evaluation_mode", "online")
    lookup_file_path = dse_config.get("lookup_file_path")

    sim_config_keys = list(design_space.keys())

    if evaluation_mode == "lookup_only":
        if not lookup_file_path:
            raise ValueError("lookup_only mode requires 'lookup_file_path'.")

        init_simulation(
            lookup_file_path=lookup_file_path,
            config_keys=sim_config_keys,
            force_reinitialize=True,
            mode="lookup_only",
            objective_caps=dse_config.get("objective_caps"),
            max_scaled_objective=dse_config.get("max_scaled_objective", 10.0),
        )
    elif evaluation_mode == "online":
        init_simulation(
            lookup_file_path=lookup_file_path,
            config_keys=sim_config_keys,
            force_reinitialize=True,
            mode="online",
            objective_caps=dse_config.get("objective_caps"),
            max_scaled_objective=dse_config.get("max_scaled_objective", 10.0),
            model_name=dse_config.get("online_model_name", "gpt-3-13b"),
            use_scalesim=dse_config.get("use_scalesim", True),
            run_single_sys=dse_config.get("run_single_sys", True),
        )
    else:
        raise ValueError(f"Unsupported evaluation_mode: {evaluation_mode}")

    os.makedirs(output_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    opt_result_file = os.path.join(output_dir, f"{case_name}_dse_results_{timestamp}.json")
    initialize_dse_result_file(
        result_file=opt_result_file,
        design_space=design_space,
        sampling_algo=dse_config.get("base_estimator", "UNKNOWN"),
        optimizer_type="skopt.MyOptimizerMultiobj",
        misc_info=dse_config,
    )

    problem_space = create_problem_space(design_space)

    optimizer = ParetoOptimizer(
        case_name=case_name,
        problem_space=problem_space,
        config=dse_config,
        opt_result_file=opt_result_file,
        warm_start_file=warm_start_file,
    )
    optimizer.run_optimization()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    evaluation_history_filename = os.path.join(output_dir, f"{case_name}_evaluation_history_{timestamp}.json")
    optimizer.save_evaluation_history(evaluation_history_filename)
    print(f"Evaluation history saved to: {evaluation_history_filename}")
    print(f"\nAll tasks for '{case_name}' complete!")

    return opt_result_file

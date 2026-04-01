# -----------------------------------------------------------------------------
# Script:      run_optuna_dse.py
# Description: Runs Optuna-based design space exploration.
# -----------------------------------------------------------------------------

from __future__ import annotations

import argparse
import os
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

import optuna
from optuna import TrialPruned

_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

from design_space_exploration.config import build_dse_config
from design_space_exploration.design_point_evaluator import (
    REQUIRED_DSE_KEYS,
    OnlineDseEvaluator,
    build_dse_config_from_point,
    evaluate_lookup_point,
    validate_design_space,
)
from arch_simulation.arch_evaluation import (
    get_process_safe_iteration_count,
    save_iteration_result,
    setup_detailed_logging,
)
from design_space_exploration.io import build_lookup_table
from design_space_exploration.io import initialize_dse_result_file


def _sample_design_point(trial: optuna.Trial, design_space: Dict[str, List[Any]]) -> Dict[str, Any]:
    sampled_point = {key: trial.suggest_categorical(key, design_space[key]) for key in REQUIRED_DSE_KEYS}
    return build_dse_config_from_point(sampled_point)


def _build_sampler(
    sampling_algo: str,
    n_startup_trials: int,
    n_ei_candidates: int,
    seed: int,
) -> optuna.samplers.BaseSampler:
    if sampling_algo == "TPE":
        return optuna.samplers.TPESampler(
            n_startup_trials=n_startup_trials,
            n_ei_candidates=n_ei_candidates,
            seed=seed,
        )
    if sampling_algo == "Random":
        return optuna.samplers.RandomSampler(seed=seed)
    if sampling_algo == "GP":
        return optuna.samplers.GPSampler(
            n_startup_trials=n_startup_trials,
            seed=seed,
        )
    raise ValueError(f"Unsupported sampling algorithm: {sampling_algo}")


def _evaluate_trial(
    trial: optuna.Trial,
    design_space: Dict[str, List[Any]],
    evaluation_mode: str,
    lookup_table: Optional[Dict[tuple, Dict[str, Any]]],
    online_evaluator: Optional[OnlineDseEvaluator],
    lookup_config_keys: List[str],
    result_file: str,
):
    dse_point = _sample_design_point(trial, design_space)

    counter_file = os.path.join(_project_root, "iteration_data", "iteration_counter.txt")
    os.makedirs(os.path.dirname(counter_file), exist_ok=True)
    current_iter = get_process_safe_iteration_count(counter_file)

    evaluation = None
    if lookup_table is not None:
        evaluation = evaluate_lookup_point(dse_point, lookup_table, config_keys=lookup_config_keys)

    if evaluation_mode == "lookup_only":
        if evaluation is None:
            raise TrialPruned(f"Configuration not found in lookup file: {dse_point}")
    elif evaluation_mode == "online":
        if evaluation is None:
            if online_evaluator is None:
                raise RuntimeError("Online mode requested without an evaluator.")
            evaluation = online_evaluator.evaluate(dse_point, current_iter=current_iter)
            if evaluation is None:
                raise TrialPruned(f"Configuration is infeasible: {dse_point}")
            evaluation["evaluation_source"] = "online"
        else:
            evaluation["evaluation_source"] = "lookup"
    else:
        raise ValueError(f"Unsupported evaluation_mode: {evaluation_mode}")

    if evaluation is None:
        raise RuntimeError("Evaluation unexpectedly returned None.")

    save_iteration_result(
        iteration_num=current_iter,
        dse_config=evaluation["dse_config"],
        arch_config=evaluation["architecture_config"],
        model_config=evaluation["model_config"],
        para_config=evaluation["parallelism_config"],
        sim_results=evaluation["simulation_results"],
        cost_results=evaluation["cost_results"],
        objectives=evaluation["objectives"],
        result_file=result_file,
        scaled_objectives=evaluation.get("scaled_objectives"),
        evaluation_source=evaluation.get("evaluation_source"),
    )

    cycles_per_token, total_cost = evaluation["objectives"]
    return cycles_per_token, total_cost


def run_optuna_dse(
    optuna_history_path: str,
    sampling_algo: str = "Random",
    plot_fig: bool = True,
    n_trials: int = 10,
    n_startup_trials: int = 10,
    n_ei_candidates: int = 20,
    seed: int = 42,
    design_space: Optional[Dict[str, List[Any]]] = None,
    return_results: bool = False,
    evaluation_mode: Optional[str] = None,
    lookup_file_path: Optional[str] = None,
    model_name: Optional[str] = None,
    use_scalesim: Optional[bool] = None,
    run_single_sys: Optional[bool] = None,
    result_file_path: Optional[str] = None,
):
    """
    Run Optuna-based DSE and return the output file path when requested.
    """
    if design_space is None:
        raise ValueError("design_space must be provided")
    default_dse_config = build_dse_config()
    validate_design_space(design_space)

    if evaluation_mode is None:
        evaluation_mode = default_dse_config.get("evaluation_mode", "online")
    if lookup_file_path is None:
        lookup_file_path = default_dse_config.get("lookup_file_path")
    model_name = model_name or default_dse_config.get("online_model_name", "gpt-3-13b")
    if use_scalesim is None:
        use_scalesim = default_dse_config.get("use_scalesim", True)
    if run_single_sys is None:
        run_single_sys = default_dse_config.get("run_single_sys", True)

    logger = setup_detailed_logging(os.path.join(_project_root, "iteration_data", "dse_logs"))

    if result_file_path is None:
        result_file_path = os.path.join(
            _project_root,
            "iteration_data",
            "dse_results",
            f"dse_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
        )
    os.makedirs(os.path.dirname(result_file_path), exist_ok=True)
    os.makedirs(os.path.dirname(optuna_history_path), exist_ok=True)

    lookup_table = None
    online_evaluator = None
    if lookup_file_path:
        lookup_table = build_lookup_table(lookup_file_path, logger, config_keys=REQUIRED_DSE_KEYS)

    if evaluation_mode == "lookup_only":
        if not lookup_file_path:
            raise ValueError("lookup_only mode requires lookup_file_path.")
    elif evaluation_mode == "online":
        online_evaluator = OnlineDseEvaluator(
            model_name=model_name,
            logger=logger,
            use_scalesim=use_scalesim,
            run_single_sys=run_single_sys,
        )
    else:
        raise ValueError(f"Unsupported evaluation_mode: {evaluation_mode}")

    initialize_dse_result_file(
        result_file=result_file_path,
        design_space=design_space,
        sampling_algo=sampling_algo,
        misc_info={
            "evaluation_mode": evaluation_mode,
            "lookup_file_path": lookup_file_path,
            "n_trials": n_trials,
            "n_startup_trials": n_startup_trials,
            "n_ei_candidates": n_ei_candidates,
            "seed": seed,
        },
    )

    sampler = _build_sampler(
        sampling_algo=sampling_algo,
        n_startup_trials=n_startup_trials,
        n_ei_candidates=n_ei_candidates,
        seed=seed,
    )
    storage = optuna.storages.JournalStorage(optuna.storages.JournalFileStorage(optuna_history_path))
    study = optuna.create_study(
        storage=storage,
        sampler=sampler,
        directions=["minimize", "minimize"],
        study_name="dse_study",
        load_if_exists=True,
    )

    start_time = time.time()
    study.optimize(
        lambda trial: _evaluate_trial(
            trial=trial,
            design_space=design_space,
            evaluation_mode=evaluation_mode,
            lookup_table=lookup_table,
            online_evaluator=online_evaluator,
            lookup_config_keys=REQUIRED_DSE_KEYS,
            result_file=result_file_path,
        ),
        n_trials=n_trials,
        show_progress_bar=True,
    )
    elapsed_time = time.time() - start_time
    print(f"Optimization completed in {elapsed_time / 60:.2f} minutes.")

    if plot_fig:
        try:
            fig = optuna.visualization.plot_pareto_front(
                study,
                targets=lambda t: (t.values[0], t.values[1]),
                target_names=["Objective 0", "Objective 1"],
            )
            fig.show()
        except Exception as exc:
            logger.warning(f"Failed to plot Pareto front: {exc}")

    if return_results:
        return result_file_path
    return None


def parse_list_arg(arg_str: str) -> List[Any]:
    """Parse a string like '[1,2,3]' or "['a','b']" into a Python list."""
    arg_str = arg_str.strip().strip("[]")
    if not arg_str:
        return []

    items = [item.strip() for item in arg_str.split(",")]
    result: List[Any] = []
    for item in items:
        clean_item = item.strip("'\"")
        try:
            result.append(int(clean_item))
            continue
        except ValueError:
            pass
        try:
            result.append(float(clean_item))
        except ValueError:
            result.append(clean_item)
    return result


def main() -> Optional[str]:
    parser = argparse.ArgumentParser(description="Run Optuna-based design space exploration for the chiplet accelerator.")
    parser.add_argument("--num_chiplets", type=str, default="[4,8,12,16]", help="List of chiplet counts")
    parser.add_argument("--num_arrays", type=str, default="[4,8,12,16]", help="List of array counts")
    parser.add_argument("--num_DRAM_dies", type=str, default="[2,3,4,6]", help="List of DRAM die counts")
    parser.add_argument("--dram_type", type=str, default="['HBM3']", help="List of DRAM types")
    parser.add_argument("--array_width", type=str, default="[16,32,64,128]", help="List of array widths")
    parser.add_argument("--array_height", type=str, default="[16,32,64,128]", help="List of array heights")
    parser.add_argument("--sram_size_MB", type=str, default="[64]", help="List of SRAM sizes in MB")
    parser.add_argument("--d2d_type", type=str, default="['Standard']", help="List of D2D interconnect types")
    parser.add_argument("--pp", type=str, default="[1]", help="List of pipeline parallel degrees")
    parser.add_argument("--dp", type=str, default="[1]", help="List of data parallel degrees")
    parser.add_argument("--sampling_algo", type=str, default="Random", choices=["Random", "TPE", "GP"])
    parser.add_argument("--n_trials", type=int, default=10, help="Number of optimization trials")
    parser.add_argument("--n_startup_trials", type=int, default=10, help="Number of startup trials for TPE and GP")
    parser.add_argument("--n_ei_candidates", type=int, default=20, help="Number of candidates for EI acquisition")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--plot_fig", action="store_true", help="Display Pareto front plot")
    parser.add_argument(
        "--evaluation_mode",
        type=str,
        default=None,
        choices=["online", "lookup_only"],
        help="Evaluation mode for Optuna DSE",
    )
    parser.add_argument("--lookup_file", type=str, default=None, help="Optional path to DSE results file for lookup reuse")
    args = parser.parse_args()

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

    optuna_history_path = os.path.join(
        _project_root,
        "iteration_data",
        "optuna_logs",
        f"optuna_study_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log",
    )
    return run_optuna_dse(
        design_space=design_space,
        optuna_history_path=optuna_history_path,
        sampling_algo=args.sampling_algo,
        plot_fig=args.plot_fig,
        n_trials=args.n_trials,
        return_results=True,
        evaluation_mode=args.evaluation_mode,
        lookup_file_path=args.lookup_file,
        n_startup_trials=args.n_startup_trials,
        n_ei_candidates=args.n_ei_candidates,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()

# -----------------------------------------------------------------------------
# Script:      build_dse_tool.py
# Description: Builds the agent-facing design space exploration tool.
# -----------------------------------------------------------------------------

from __future__ import annotations

import asyncio
import copy
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any
from typing_extensions import Annotated

from autogen_core.tools import FunctionTool

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_project_root = str(_PROJECT_ROOT)


def _get_dse_runtime():
    from design_space_exploration.config import build_dse_config
    from design_space_exploration.phase_wise_dse_runner import run_dse_optimization as imported_run_dse_optimization
    from design_space_exploration.run_optuna_dse import run_optuna_dse as imported_run_optuna_dse

    return build_dse_config, imported_run_dse_optimization, imported_run_optuna_dse


# Validation mode for agent-proposed design spaces:
# 'strict': Raise an error if any proposed value is outside the overall design space.
# 'lenient': Filter out invalid values. If a parameter list becomes empty, fall back to the full list.
VALIDATION_MODE = "lenient"  # Options: "strict", "lenient"


class DseTool:
    """A stateful DSE tool to prevent multiple calls in a single agent turn."""

    def __init__(self, overall_design_space: Dict[str, List[Any]], global_history_db_path: str):
        self.overall_design_space = overall_design_space
        self.global_history_db_path = global_history_db_path
        self._reset_state()

    def _reset_state(self):
        """Resets the execution state for a new turn."""
        self.has_run_this_turn = False
        self.result_path_this_turn = None

    async def run_dse(
        self,
        num_chiplets: Annotated[List[int], "List of chiplet counts to explore, e.g., [8, 10, 12, 16]"],
        num_arrays: Annotated[List[int], "List of array counts, e.g., [8, 10, 12, 16]"],
        num_DRAM_dies: Annotated[List[int], "List of DRAM die counts, e.g., [2, 3, 4, 6]"],
        array_width: Annotated[List[int], "List of array widths, e.g., [16, 32, 64, 128]"],
        array_height: Annotated[List[int], "List of array heights, e.g., [16, 32, 64, 128]"],
        sram_size_MB: Annotated[List[int], "List of SRAM sizes in MB, e.g., [4, 8, 12, 16]"],
        dram_type: Annotated[List[str], "List of DRAM types, e.g., ['GDDR6', 'HBM2', 'HBM2E', 'HBM3', 'HBM3E']"],
        d2d_type: Annotated[List[str], "List of D2D interconnect types, e.g., ['Standard', 'Advanced']"],
        pp: Annotated[List[int], "List of pipeline parallel degrees, e.g., [1, 2, 4, 6]"],
        dp: Annotated[List[int], "List of data parallel degrees, e.g., [1]"] = [1],
    ) -> str:
        """
        Execute the design space exploration with a custom design space.
        Returns the path to a JSON file with detailed results.
        """
        if self.has_run_this_turn:
            print("DSE tool was already called in this turn. Returning cached result to prevent re-execution.")
            return None if self.result_path_this_turn is None else self.result_path_this_turn

        self.has_run_this_turn = True

        # Build the agent-proposed design space from parameters
        agent_proposed_space: Dict[str, List[Any]] = {
            "num_chiplets": num_chiplets,
            "num_arrays": num_arrays,
            "num_DRAM_dies": num_DRAM_dies,
            "array_width": array_width,
            "array_height": array_height,
            "sram_size_MB": sram_size_MB,
            "dram_type": dram_type,
            "d2d_type": d2d_type,
            "pp": pp,
            "dp": dp,
        }

        validated_space = {}
        print(f"Validating agent-proposed design space (Mode: {VALIDATION_MODE})...")
        for key, proposed_values in agent_proposed_space.items():
            if not proposed_values:
                raise ValueError(f"Design space parameter '{key}' cannot be an empty list.")

            unique_proposed_values = set(proposed_values)
            valid_values = set(self.overall_design_space.get(key, []))

            if not valid_values:
                raise ValueError(f"Overall design space is missing valid values for parameter '{key}'.")

            # Find invalid values by checking the difference between the sets
            invalid_values = list(unique_proposed_values - valid_values)

            if invalid_values:
                error_msg = f"Invalid values for '{key}': {invalid_values}. Valid options are: {sorted(list(valid_values))}"
                if VALIDATION_MODE == "strict":
                    raise ValueError(error_msg)
                elif VALIDATION_MODE == "lenient":
                    print(f"  Warning: {error_msg}. Filtering them out.")
                    filtered_values = list(unique_proposed_values.intersection(valid_values))
                    if not filtered_values:
                        print(f"  Warning: No valid values left for '{key}'. Falling back to all valid options.")
                        validated_space[key] = sorted(list(valid_values))
                    else:
                        validated_space[key] = sorted(filtered_values)
                else:
                    raise ValueError(f"Invalid VALIDATION_MODE: '{VALIDATION_MODE}'")
            else:
                # If no invalid values, just use the unique proposed values
                validated_space[key] = sorted(list(unique_proposed_values))

        print("PASS. Validation successful. Using the following refined design space:")
        print(json.dumps(validated_space, indent=2))
        refined_design_space = validated_space
        build_dse_config, run_dse_optimization, run_optuna_dse = _get_dse_runtime()
        runtime_dse_config = build_dse_config()
        dse_backend = runtime_dse_config.get("dse_backend", "blackbox")
        evaluation_mode = runtime_dse_config.get("evaluation_mode", "online")

        # Select and run the chosen DSE backend
        if dse_backend == "optuna":
            print("Running DSE with Optuna backend...")
            optuna_config = copy.deepcopy(runtime_dse_config.get("optuna_config", {}))
            optuna_config["optuna_history_path"] = os.path.join(
                _project_root,
                "iteration_data",
                "optuna_logs",
                f"optuna_study_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log",
            )
            os.makedirs(os.path.dirname(optuna_config["optuna_history_path"]), exist_ok=True)

            lookup_file_path = None
            if evaluation_mode == "lookup_only":
                lookup_file_path = runtime_dse_config.get("lookup_file_path")
                if not lookup_file_path:
                    raise ValueError("In 'lookup_only' mode, 'lookup_file_path' must be specified in the DSE configuration.")
            elif evaluation_mode == "online":
                lookup_file_path = runtime_dse_config.get("lookup_file_path")

            def _blocking_invoke():
                return run_optuna_dse(
                    design_space=refined_design_space,
                    optuna_history_path=optuna_config["optuna_history_path"],
                    sampling_algo=optuna_config.get("sampling_algo", "Random"),
                    plot_fig=optuna_config.get("plot_fig", False),
                    n_trials=optuna_config.get("n_trials", 10),
                    n_startup_trials=optuna_config.get("n_startup_trials", 5),
                    n_ei_candidates=optuna_config.get("n_ei_candidates", 20),
                    seed=optuna_config.get("seed", 42),
                    return_results=True,
                    evaluation_mode=evaluation_mode,
                    lookup_file_path=lookup_file_path,
                    model_name=runtime_dse_config.get("online_model_name", "gpt-3-13b"),
                    use_scalesim=runtime_dse_config.get("use_scalesim", True),
                    run_single_sys=runtime_dse_config.get("run_single_sys", True),
                )

        elif dse_backend == "blackbox":
            print("Running DSE with Black-Box (skopt) backend...")
            case_name = "black_box_optimization_case"
            output_dir = os.path.join(_project_root, "iteration_data", "dse_results")

            if evaluation_mode == "lookup_only" and not runtime_dse_config.get("lookup_file_path"):
                raise ValueError("In 'lookup_only' mode, 'lookup_file_path' must be specified in the DSE configuration for black-box optimization.")

            # Load refined design space
            runtime_dse_config['candidate_space_pruning'] = refined_design_space

            def _blocking_invoke():
                return run_dse_optimization(
                    case_name=case_name,
                    design_space=self.overall_design_space,  # Load the overall design space for all invoking iterations
                    dse_config=runtime_dse_config,
                    output_dir=output_dir,
                    warm_start_file=self.global_history_db_path,
                )

        else:
            raise ValueError(f"Invalid dse_backend: '{dse_backend}'. Choose 'optuna' or 'blackbox'.")

        # Run the selected backend in a thread to avoid blocking the event loop
        results_file_path = await asyncio.to_thread(_blocking_invoke)

        # Update state to prevent re-execution
        self.result_path_this_turn = results_file_path
        return results_file_path


def build_dse_tool(dse_tool_instance: DseTool) -> FunctionTool:
    """Builds a FunctionTool from a DseTool instance."""
    FUNCTION_DESCRIPTION = """
        Executes multi-objective design space exploration (DSE) for a chiplet-based AI accelerator.
        ALL design space parameters are REQUIRED: num_chiplets, num_arrays, num_DRAM_dies, array_width, array_height, sram_size_MB, dram_type, d2d_type, pp, and dp.
        Each parameter must be a non-empty list of values to explore.
        Returns the file path to a JSON file containing the best Pareto-optimal configurations and other exploration statistics.
    """
    return FunctionTool(
        dse_tool_instance.run_dse,
        name="run_design_space_exploration",
        description=FUNCTION_DESCRIPTION,
    )

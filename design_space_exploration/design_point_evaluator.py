# -----------------------------------------------------------------------------
# Script:      design_point_evaluator.py
# Description: Evaluates sampled design points in online and lookup modes.
# -----------------------------------------------------------------------------

from __future__ import annotations

import copy
import logging
import math
import os
from typing import Any, Dict, List, Optional

CANONICAL_D2D_TYPES = ("Standard", "Advanced")

REQUIRED_DSE_KEYS = [
    "num_chiplets",
    "num_arrays",
    "num_DRAM_dies",
    "array_width",
    "array_height",
    "sram_size_MB",
    "dram_type",
    "d2d_type",
    "pp",
    "dp",
]

_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

from arch_simulation.arch_evaluation import (
    calculate_inference_memory,
    load_config_from_json,
    obtain_system_cost,
    obtain_system_perf,
)
from design_space_exploration.io import create_lookup_key


def _validate_d2d_type(value: Any) -> str:
    if value not in CANONICAL_D2D_TYPES:
        raise ValueError(f"Unsupported d2d_type '{value}'. Valid options are: {list(CANONICAL_D2D_TYPES)}")
    return str(value)


def validate_design_space(design_space: Dict[str, List[Any]]) -> None:
    for key in REQUIRED_DSE_KEYS:
        if key not in design_space:
            raise ValueError(f"Design space missing required key: {key}")
        if not design_space[key]:
            raise ValueError(f"Design space key '{key}' cannot be empty")
        if key == "d2d_type":
            invalid_values = [value for value in design_space[key] if value not in CANONICAL_D2D_TYPES]
            if invalid_values:
                raise ValueError(f"Unsupported d2d_type values: {invalid_values}. Valid options are: {list(CANONICAL_D2D_TYPES)}")


def build_dse_config_from_point(point: Dict[str, Any]) -> Dict[str, Any]:
    dse_config = {key: point[key] for key in REQUIRED_DSE_KEYS}
    dse_config["d2d_type"] = _validate_d2d_type(dse_config["d2d_type"])
    return dse_config


def evaluate_lookup_point(
    dse_config: Dict[str, Any],
    lookup_table: Dict[tuple, Dict[str, Any]],
    config_keys: Optional[List[str]] = None,
) -> Optional[Dict[str, Any]]:
    lookup_key = create_lookup_key(dse_config, config_keys=config_keys)
    result = lookup_table.get(lookup_key)
    if result is None:
        return None

    cycles_per_token, total_cost = result["objectives"]
    return {
        "dse_config": dse_config,
        "architecture_config": result["architecture_config"],
        "model_config": result["model_config"],
        "parallelism_config": result["parallelism_config"],
        "simulation_results": result["simulation_results"],
        "cost_results": result["cost_results"],
        "objectives": [cycles_per_token, total_cost],
        "scaled_objectives": result.get("scaled_objectives"),
        "evaluation_source": "lookup",
    }


class OnlineDseEvaluator:
    def __init__(
        self,
        model_name: str = "gpt-3-13b",
        logger: Optional[logging.Logger] = None,
        use_scalesim: bool = True,
        run_single_sys: bool = True,
    ) -> None:
        self.model_name = model_name
        self.logger = logger
        self.use_scalesim = use_scalesim
        self.run_single_sys = run_single_sys
        self._counter = 0
        self._base_arch_config = load_config_from_json(
            os.path.join(_project_root, "arch_simulation", "configs", "hardware_config.json"),
            "arch_config",
        )
        self._base_model_config = load_config_from_json(
            os.path.join(_project_root, "arch_simulation", "configs", "model_config.json"),
            "model_config",
            model_name=model_name,
        )

    def prepare_configs(
        self,
        dse_config: Dict[str, Any],
    ) -> Optional[tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]]:
        arch_config = copy.deepcopy(self._base_arch_config)
        model_config = copy.deepcopy(self._base_model_config)
        dse_config = copy.deepcopy(dse_config)
        dse_config["d2d_type"] = _validate_d2d_type(dse_config["d2d_type"])

        arch_config["num_chiplets"] = int(dse_config["num_chiplets"])
        arch_config["num_DRAM_dies"] = int(dse_config["num_DRAM_dies"])
        arch_config["num_arrays"] = int(dse_config["num_arrays"])
        arch_config["array_width"] = int(dse_config["array_width"])
        arch_config["array_height"] = int(dse_config["array_height"])
        arch_config["SRAM_size_KB"] = int(dse_config["sram_size_MB"]) * 1024
        arch_config["DRAM_type"] = str(dse_config["dram_type"])
        arch_config["D2D_type"] = dse_config["d2d_type"]

        arch_config["mem_cap_GB"] = arch_config["num_DRAM_dies"] * arch_config["DRAM_cap_GB"][arch_config["DRAM_type"]]
        arch_config["mem_bw_GBps"] = arch_config["num_DRAM_dies"] * arch_config["DRAM_bw_GBps"][arch_config["DRAM_type"]]
        arch_config["comp_power_TFLOPS"] = 2 * arch_config["num_arrays"] * arch_config["array_width"] * arch_config["array_height"] / 1000.0

        edge_length = math.sqrt(arch_config["comp_power_TFLOPS"] / arch_config["comp_density"])
        arch_config["D2D_bw_GBps"] = (
            edge_length * 4 * arch_config["edge_loss"] * arch_config["D2D_bw_density"][arch_config["D2D_type"]]
            - arch_config["mem_bw_GBps"] * arch_config["edge_loss"] * 1.2
        ) / 4
        if arch_config["D2D_bw_GBps"] <= 0:
            return None

        pp = int(dse_config["pp"])
        dp = int(dse_config["dp"])
        product = pp * dp
        if arch_config["num_chiplets"] % product != 0:
            return None

        tp = arch_config["num_chiplets"] // product
        if tp < 1:
            return None

        mem_cap_per_chiplet = arch_config["num_DRAM_dies"] * arch_config["DRAM_cap_GB"][arch_config["DRAM_type"]]
        mem_usage = calculate_inference_memory(
            hidden_size=model_config["d_model"],
            num_layers=model_config["num_layers"],
            vocab_size=model_config["vocab_size"],
            intermediate_size=model_config["d_ff"],
            num_attention_heads=model_config["num_heads"],
            num_key_value_heads=model_config["num_heads"],
            seq_len=model_config["seq_len"],
            micro_batch=max(1, model_config["batch_size"] // pp // 4),
            tp=int(tp),
            pp=int(pp),
            dp=int(dp),
        )
        if (mem_usage["peak_memory_mib"] / 1024.0) > mem_cap_per_chiplet:
            return None

        para_config = {"tp": int(tp), "dp": int(dp), "pp": int(pp)}
        return arch_config, model_config, para_config

    def evaluate(self, dse_config: Dict[str, Any], current_iter: Optional[int] = None) -> Optional[Dict[str, Any]]:
        prepared = self.prepare_configs(dse_config)
        if prepared is None:
            return None

        arch_config, model_config, para_config = prepared
        if current_iter is None:
            self._counter += 1
            current_iter = self._counter

        sim_results, cycles_per_token = obtain_system_perf(
            model_config=model_config,
            arch_config=arch_config,
            para_config=para_config,
            current_iter=current_iter,
            logger=self.logger,
            use_scalesim=self.use_scalesim,
            run_single_sys=self.run_single_sys,
        )
        single_mcm_cost, total_cost = obtain_system_cost(arch_config, logger=self.logger)
        return {
            "dse_config": copy.deepcopy(dse_config),
            "architecture_config": arch_config,
            "model_config": model_config,
            "parallelism_config": para_config,
            "simulation_results": sim_results,
            "cost_results": single_mcm_cost,
            "objectives": [cycles_per_token, total_cost],
        }

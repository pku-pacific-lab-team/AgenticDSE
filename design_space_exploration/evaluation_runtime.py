# -----------------------------------------------------------------------------
# Script:      evaluation_runtime.py
# Description: Creates evaluators and scaling logic for DSE runtime modes.
# -----------------------------------------------------------------------------

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

_lookup_table: Dict[tuple[Any, ...], Dict[str, Any]] = {}
_config_keys: List[str] = []
_is_initialized = False
_evaluation_mode = "lookup_only"
_objective_caps: Dict[str, float] = {}
_max_scaled_objective = 10.0
_online_logger: logging.Logger = logging.getLogger("phase_wise_dse")
_use_scalesim = True
_run_single_sys = True
_online_evaluator = None

from design_space_exploration.design_point_evaluator import OnlineDseEvaluator
from design_space_exploration.io import build_lookup_table, create_lookup_key


def init_simulation(
    lookup_file_path: Optional[str] = None,
    config_keys: Optional[List[str]] = None,
    force_reinitialize: bool = False,
    mode: str = "lookup_only",
    objective_caps: Optional[Dict[str, float]] = None,
    max_scaled_objective: float = 10.0,
    model_name: str = "gpt-3-13b",
    logger: Optional[logging.Logger] = None,
    use_scalesim: bool = True,
    run_single_sys: bool = True,
) -> None:
    """
    Initialize phase-wise evaluation state.

    Lookup-only mode:
        Loads a full-record DSE results file and uses it as a read-only lookup source.
    Online mode:
        Loads base configs, optionally prepares a lookup table, and evaluates misses on demand.
    """
    global _config_keys, _lookup_table, _is_initialized, _evaluation_mode
    global _objective_caps, _max_scaled_objective, _online_logger, _online_evaluator
    global _use_scalesim, _run_single_sys

    if _is_initialized and not force_reinitialize:
        return

    if not config_keys:
        raise ValueError("config_keys must be provided.")

    _config_keys = list(config_keys)
    _lookup_table = {}
    _evaluation_mode = mode
    _objective_caps = {}
    _max_scaled_objective = float(max_scaled_objective)
    _online_logger = logger or logging.getLogger("phase_wise_dse")
    _use_scalesim = use_scalesim
    _run_single_sys = run_single_sys
    _online_evaluator = None

    if _max_scaled_objective <= 0.0:
        raise ValueError("max_scaled_objective must be positive.")

    if mode == "lookup_only":
        if not lookup_file_path:
            raise ValueError("lookup_only mode requires lookup_file_path.")

        if objective_caps is not None:
            latency_cap = float(objective_caps.get("latency_max", 0.0))
            cost_cap = float(objective_caps.get("cost_max", 0.0))
            if latency_cap <= 0.0 or cost_cap <= 0.0:
                raise ValueError("objective_caps must define positive latency_max and cost_max.")
            _objective_caps = {
                "latency_max": latency_cap,
                "cost_max": cost_cap,
            }

        print(f"[arch_simulation] Loading lookup data from: {lookup_file_path}")
        try:
            _lookup_table = build_lookup_table(lookup_file_path, _online_logger, config_keys=_config_keys)
        except Exception as exc:
            raise RuntimeError(f"Failed to load lookup data: {exc}") from exc
        print(f"[arch_simulation] Lookup table built with {len(_lookup_table)} entries.")
    elif mode == "online":
        if not objective_caps:
            raise ValueError("Online mode requires objective_caps.")

        latency_cap = float(objective_caps.get("latency_max", 0.0))
        cost_cap = float(objective_caps.get("cost_max", 0.0))
        if latency_cap <= 0.0 or cost_cap <= 0.0:
            raise ValueError("objective_caps must define positive latency_max and cost_max.")

        _objective_caps = {
            "latency_max": latency_cap,
            "cost_max": cost_cap,
        }
        if lookup_file_path:
            print(f"[arch_simulation] Loading optional lookup data from: {lookup_file_path}")
            try:
                _lookup_table = build_lookup_table(lookup_file_path, _online_logger, config_keys=_config_keys)
            except Exception as exc:
                raise RuntimeError(f"Failed to load lookup data: {exc}") from exc
            print(f"[arch_simulation] Optional lookup table built with {len(_lookup_table)} entries.")
        _online_evaluator = OnlineDseEvaluator(
            model_name=model_name,
            logger=_online_logger,
            use_scalesim=use_scalesim,
            run_single_sys=run_single_sys,
        )
        print("[arch_simulation] Initialized online evaluation " f"with caps={_objective_caps} model_name={model_name}")
    else:
        raise ValueError(f"Unsupported evaluation mode: {mode}")

    _is_initialized = True


def evaluate_design_point(x: List[Any]) -> Dict[str, Any]:
    """Evaluate a design point in the active mode."""
    if not _is_initialized:
        raise RuntimeError("Simulation not initialized. Call init_simulation() first.")

    if _evaluation_mode == "lookup_only":
        return _lookup_evaluate_design_point(x)
    if _evaluation_mode == "online":
        return _online_evaluate_design_point(x)
    raise RuntimeError(f"Unsupported evaluation mode: {_evaluation_mode}")


def lookup_design_point(x: List[Any]):
    """
    Backward-compatible tuple API:
    (obj1_scale, obj2_scale, obj1_raw, obj2_raw)
    """
    record = evaluate_design_point(x)
    scaled = record.get("scaled_objectives")
    raw = record.get("objectives")
    if not scaled or not raw:
        return None, None, None, None
    return scaled[0], scaled[1], raw[0], raw[1]


def get_config_info_by_objectives(objectives: list, use_scale: bool = True):
    """
    Reverse lookup for lookup mode only.
    """
    if not _is_initialized:
        raise RuntimeError("Simulation not initialized.")
    if _evaluation_mode != "lookup_only":
        raise RuntimeError("Reverse lookup is only supported in lookup mode.")

    target_obj1, target_obj2 = objectives
    tolerance = 1e-4 if use_scale else 1e-1
    key_type = "scaled_objectives" if use_scale else "objectives"

    for record in _lookup_table.values():
        vals = record[key_type]
        if abs(vals[0] - target_obj1) < tolerance and abs(vals[1] - target_obj2) < tolerance:
            return record

    raise ValueError(f"Configuration not found for objectives: {objectives}")


def _sanitize_design_point(x: List[Any]) -> List[Any]:
    sanitized = []
    for val in x:
        if hasattr(val, "item"):
            sanitized.append(val.item())
        else:
            sanitized.append(val)
    return sanitized


def _lookup_evaluate_design_point(x: List[Any]) -> Dict[str, Any]:
    key = tuple(x)
    record = _lookup_table.get(key)

    if not record:
        key = tuple(_sanitize_design_point(x))
        record = _lookup_table.get(key)

    if not record:
        return {
            "valid": False,
            "design_point": list(x),
            "dse_config": None,
            "objectives": None,
            "scaled_objectives": None,
            "evaluation_source": None,
        }

    raw_objectives = record.get("objectives")
    scaled_objectives = record.get("scaled_objectives")
    if scaled_objectives is None and raw_objectives is not None and _objective_caps:
        scaled_objectives = _scale_objectives(raw_objectives, source="lookup_only")

    return {
        "valid": True,
        "design_point": list(key),
        "dse_config": record.get("dse_config"),
        "objectives": raw_objectives,
        "scaled_objectives": _bound_scaled_objectives(scaled_objectives, source="lookup_only"),
        "architecture_config": record.get("architecture_config"),
        "model_config": record.get("model_config"),
        "parallelism_config": record.get("parallelism_config"),
        "simulation_results": record.get("simulation_results"),
        "cost_results": record.get("cost_results"),
        "evaluation_source": "lookup",
    }


def _online_evaluate_design_point(x: List[Any]) -> Dict[str, Any]:
    design_point = _sanitize_design_point(x)
    dse_config = dict(zip(_config_keys, design_point))
    if _online_evaluator is None:
        raise RuntimeError("Online evaluator not initialized.")

    lookup_key = create_lookup_key(dse_config, config_keys=_config_keys)
    lookup_record = _lookup_table.get(lookup_key)
    if lookup_record is not None:
        raw_objectives = lookup_record["objectives"]
        return {
            "valid": True,
            "design_point": design_point,
            "dse_config": dse_config,
            "architecture_config": lookup_record.get("architecture_config"),
            "model_config": lookup_record.get("model_config"),
            "parallelism_config": lookup_record.get("parallelism_config"),
            "simulation_results": lookup_record.get("simulation_results"),
            "cost_results": lookup_record.get("cost_results"),
            "objectives": raw_objectives,
            "scaled_objectives": _scale_objectives(raw_objectives, source="lookup"),
            "evaluation_source": "lookup",
        }

    evaluated = _online_evaluator.evaluate(dse_config)
    if evaluated is None:
        return {
            "valid": False,
            "design_point": design_point,
            "dse_config": dse_config,
            "objectives": None,
            "scaled_objectives": None,
            "evaluation_source": None,
        }

    raw_objectives = evaluated["objectives"]
    scaled_objectives = _scale_objectives(raw_objectives, source="online")

    return {
        "valid": True,
        "design_point": design_point,
        "dse_config": dse_config,
        "architecture_config": evaluated["architecture_config"],
        "model_config": evaluated["model_config"],
        "parallelism_config": evaluated["parallelism_config"],
        "simulation_results": evaluated["simulation_results"],
        "cost_results": evaluated["cost_results"],
        "objectives": raw_objectives,
        "scaled_objectives": scaled_objectives,
        "evaluation_source": "online",
    }


def _scale_objectives(raw_objectives: List[float], source: str) -> List[float]:
    latency_cap = _objective_caps["latency_max"]
    cost_cap = _objective_caps["cost_max"]
    scaled_objectives = [
        max(float(raw_objectives[0]) / latency_cap, 0.0),
        max(float(raw_objectives[1]) / cost_cap, 0.0),
    ]
    return _bound_scaled_objectives(scaled_objectives, source=source)


def _bound_scaled_objectives(scaled_objectives: Optional[List[float]], source: str) -> Optional[List[float]]:
    if scaled_objectives is None:
        return None

    bounded = []
    clipped = False
    for value in scaled_objectives:
        if value is None:
            return None

        numeric_value = float(value)
        bounded_value = min(max(numeric_value, 0.0), _max_scaled_objective)
        clipped = clipped or bounded_value != numeric_value
        bounded.append(bounded_value)

    if clipped:
        _online_logger.warning(
            "Scaled objectives were clipped to the configured range: "
            "source=%s original=%s clipped=%s max_scaled_objective=%s",
            source,
            scaled_objectives,
            bounded,
            _max_scaled_objective,
        )

    return bounded

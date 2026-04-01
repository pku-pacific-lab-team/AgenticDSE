"""Shared evaluation-path configuration for lookup_only and online execution."""

EVALUATION_CONFIG = {
    "evaluation_mode": "lookup_only",
    "lookup_file_path": "input_data/demo_design_space.json",
    "objective_caps": {
        "latency_max": 1.0e8,
        "cost_max": 1.0e6,
    },
    "online_model_name": "gpt-3-13b",
    "use_scalesim": True,
    "run_single_sys": True,
}

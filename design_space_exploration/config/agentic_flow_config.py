"""Configuration for the multi-agent orchestration flow in run_AgenticDSE.py."""

AGENTIC_FLOW_CONFIG = {
    "seed": 42,
    "max_iterations": 4,
    "max_refinement_attempts": 2,
    "log_dir": "iteration_data/agent_logs",
    "final_plot": {
        "enabled": True,
        "output_path": "iteration_data/agent_logs/final_pareto_front_{timestamp}.png",
        "show_plot": False,
    },
    "history_thresholds": {
        "latency_max": 5e6,
        "cost_max": 60000,
    },
    "initial_sampling": {
        "result_file_path": "input_data/demo_initial_samples.json",
    },
    "model_defaults": {
        "provider": "openai",
        "model": "gpt-4o",
    },
}

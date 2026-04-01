"""Configuration for the Optuna DSE backend."""

OPTUNA_DSE_CONFIG = {
    "sampling_algo": "Random",
    "n_trials": 10,
    "n_startup_trials": 5,
    "n_ei_candidates": 20,
    "seed": 42,
    "plot_fig": False,
}

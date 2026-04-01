"""Configuration for the phase-wise blackbox / skopt backend."""

BLACKBOX_DSE_CONFIG = {
    "dse_backend": "blackbox",
    "n_init": 0,
    "n_iter": 40,
    "random_state": 42,
    "n_jobs": 1,
    "initial_point_generator": "lhs",
    # Ensemble model selection and configuration
    "model_selection_config": {
        "enable_model_selection": True,
        "num_ensemble": 3,
        "selection_k_folds": 5,
    },
    "ensemble_weighting_strategy": "dynamic",
    "ensemble_beta": 12.0,
    # This list serves as the pool of candidates for model selection.
    "base_estimators": [
        {"name": "GP", "gp_kernels": ["hamming"]},
        {"name": "GP", "gp_kernels": ["overlap"]},
        {"name": "GP", "gp_kernels": ["to"]},
        # {"name": "GP", "gp_kernels": ["overlap", "to"]},
        # {"name": "GP", "gp_kernels": ["hamming", "overlap"]},
        # {"name": "GP", "gp_kernels": ["hamming", "to"]},
        # {"name": "GP", "gp_kernels": ["hamming", "overlap", "to"]},
        {"name": "RF"},
        {"name": "GBRT"},
        {"name": "XGB"},
        {"name": "ADAMLP"},
        {"name": "ADAGBRT"},
        # {"name": "ET"},
        # {"name": "SVR"},
        # {"name": "CAT"},
        # {"name": "LGBM"},
        # {"name": "MLP"},
        # {"name": "KRR"},
        # {"name": "POLY"},
        # {"name": "ADA"},
    ],
    # "GP", "RF", "ET", "GBRT", "POLY", "KRR", "LGBM", "SVR", "MLP", "CAT",
    # "ADA", "ADAGBRT", "ADAMLP", "XGB", "DUMMY"
    "base_estimator": "XGB",
    "base_estimator2": "XGB",
    "model_configs": {
        "RF": {"n_estimators": 100, "min_samples_leaf": 3},
        "ET": {"n_estimators": 100, "min_samples_leaf": 3},
        "GBRT": {"n_estimators": 30},
        "XGB": {"n_estimators": 30, "learning_rate": 0.1, "max_depth": 6},
    },
    # Acquisition function configuration
    "acq_func": "HVI",
    "acq_optimizer": "full",
    "acq_optimizer_kwargs": {
        "n_points": 20,
        "ehvi_integral_num": 16,
    },
    "model_queue_size": 1,
    "enable_tell_monitoring": False,
    # Objective scaling and reference point configuration
    "max_scaled_objective": 10.0,
    "ref_point": [10.0, 10.0],
    "penalty_value": 10.5,
}

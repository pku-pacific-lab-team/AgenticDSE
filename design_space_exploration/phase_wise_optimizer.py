# -----------------------------------------------------------------------------
# Script:      phase_wise_optimizer.py
# Description: Implements the phase-wise multi-objective optimizer loop.
# -----------------------------------------------------------------------------

from __future__ import annotations

import json
import os
import time
from datetime import datetime
from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.metrics import mean_absolute_percentage_error
from sklearn.model_selection import KFold

from arch_simulation.arch_evaluation import save_iteration_result
from design_space_exploration.skopt.optimizer.optimizer_multiobj import MyOptimizerMultiobj
from design_space_exploration.skopt.utils import cook_estimator
from design_space_exploration.evaluation_runtime import evaluate_design_point
from design_space_exploration.optimizer_support import calculate_hypervolume, get_estimator_kwargs, is_pareto


class ParetoOptimizer:
    def __init__(
        self,
        case_name: str,
        problem_space,
        config: Dict[str, Any],
        opt_result_file: str,
        warm_start_file: str | None = None,
    ) -> None:
        self.case_name = case_name
        self.problem_space = problem_space
        self.config = config
        self.warm_start_file = warm_start_file
        self.opt_result_file = opt_result_file

        self.model_selection_config = config.get("model_selection_config", {})
        self.n_samples_all = config.get("n_init", 0) + config.get("n_iter", 40)
        self.max_scaled_objective = float(config.get("max_scaled_objective", 10.0))
        self.ref_point = [float(value) for value in config.get("ref_point", [self.max_scaled_objective, self.max_scaled_objective])]
        self.penalty_value = float(config.get("penalty_value", max(self.ref_point) + 0.05))

        self.opt = None
        self.pareto_front: List[List[float]] = []
        self.all_evaluations: List[Dict[str, Any]] = []

        self._validate_objective_scaling_config()

    def _validate_objective_scaling_config(self) -> None:
        if self.max_scaled_objective <= 0.0:
            raise ValueError("max_scaled_objective must be positive.")
        if len(self.ref_point) != 2:
            raise ValueError("ref_point must contain exactly two objective values.")
        if any(value < self.max_scaled_objective for value in self.ref_point):
            raise ValueError("Each ref_point component must be greater than or equal to max_scaled_objective.")
        if self.penalty_value <= max(self.ref_point):
            raise ValueError("penalty_value must be strictly greater than the reference point.")

    def _sanitize_scaled_objectives(self, scaled_objectives: List[Any] | None, context: str) -> List[float] | None:
        if scaled_objectives is None:
            return None
        if len(scaled_objectives) != 2:
            raise ValueError(f"{context}: scaled objectives must have length 2.")

        sanitized = []
        clipped = False
        for value in scaled_objectives:
            if value is None:
                return None

            numeric_value = float(value)
            bounded_value = min(max(numeric_value, 0.0), self.max_scaled_objective)
            clipped = clipped or bounded_value != numeric_value
            sanitized.append(bounded_value)

        if clipped:
            print(
                f"{context}: clipped scaled objectives from {scaled_objectives} "
                f"to {sanitized} using max_scaled_objective={self.max_scaled_objective}."
            )

        return sanitized

    def _sanitize_design_point_for_space(self, x: List[Any]) -> List[Any] | None:
        if len(x) != len(self.problem_space.dimensions):
            raise ValueError(f"Design point length {len(x)} does not match problem space dimensions {len(self.problem_space.dimensions)}.")

        sanitized: List[Any] = []
        for dim, val in zip(self.problem_space.dimensions, x):
            categories = getattr(dim, "categories", None)
            if not categories:
                sanitized.append(val)
                continue

            exemplar = categories[0]
            if isinstance(exemplar, (bool, np.bool_)):
                cast_val = bool(val)
            elif isinstance(exemplar, (int, np.integer)):
                cast_val = int(val)
            elif isinstance(exemplar, (float, np.floating)):
                cast_val = float(val)
            elif isinstance(exemplar, str):
                cast_val = str(val)
            else:
                cast_val = val

            if cast_val not in categories:
                return None
            sanitized.append(cast_val)

        return sanitized

    def _filter_history_for_current_space(self, history: List[Dict[str, Any]], context: str) -> List[Dict[str, Any]]:
        compatible_history: List[Dict[str, Any]] = []
        skipped_count = 0

        for idx, record in enumerate(history, start=1):
            design_point = record.get("design_point")
            if design_point is None:
                raise ValueError(f"{context}: record {idx} missing 'design_point'.")

            sanitized = self._sanitize_design_point_for_space(design_point)
            if sanitized is None:
                print(f"{context}: skipping incompatible point {idx}: {design_point}")
                skipped_count += 1
                continue

            normalized = dict(record)
            normalized["design_point"] = sanitized
            compatible_history.append(normalized)

        if skipped_count:
            print(f"{context}: skipped {skipped_count} incompatible point(s); " f"{len(compatible_history)} remain within the current subspace.")

        return compatible_history

    def setup_optimizer(self) -> None:
        base_estimator = self.config.get("base_estimator", "RF")
        estimator_kwargs = self.config
        acq_func_kwargs = dict(self.config.get("acq_func_kwargs", {}))
        if "ehvi_integral_num" not in acq_func_kwargs:
            acq_func_kwargs["ehvi_integral_num"] = self.config.get("acq_optimizer_kwargs", {}).get("ehvi_integral_num", 16)
        acq_func_kwargs.setdefault("ref_point", self.ref_point)

        self.opt = MyOptimizerMultiobj(
            dimensions=self.problem_space,
            base_estimator=base_estimator,
            base_estimator2=base_estimator,
            base_estimator_kwargs=estimator_kwargs,
            n_initial_points=self.config.get("n_init", 10),
            initial_point_generator=self.config.get("initial_point_generator", "lhs"),
            n_jobs=self.config.get("n_jobs", 1),
            acq_func=self.config.get("acq_func", "HVI"),
            acq_func_kwargs=acq_func_kwargs,
            acq_optimizer=self.config.get("acq_optimizer", "full"),
            random_state=self.config.get("random_state", 42),
            model_queue_size=self.config.get("model_queue_size", 1),
            acq_optimizer_kwargs=self.config.get("acq_optimizer_kwargs", {"n_points": 20}),
            candidate_space_pruning=self.config.get("candidate_space_pruning", None),
            enable_tell_monitoring=self.config.get("enable_tell_monitoring", False),
        )

    def evaluate_design(self, x: List[Any]) -> Dict[str, Any]:
        return evaluate_design_point(x)

    def update_pareto_front(self, objectives: List[float]) -> bool:
        is_pareto_point, self.pareto_front = is_pareto(objectives, self.pareto_front)
        return is_pareto_point

    def run_optimization(self) -> None:
        print("Starting Pareto optimization")
        print("=" * 60)

        is_selection_enabled = self.model_selection_config.get("enable_model_selection", False)
        if is_selection_enabled:
            if not self.warm_start_file:
                raise ValueError("Model Selection requires a `warm_start_file`.")

            print("[Model Selection] Initializing model selection process...")
            warm_start_X, warm_start_Y1, warm_start_Y2 = self._load_data_for_selection()
            n_warm_starts = len(warm_start_X)

            print("\n--- Running Model Selection for Objective 1 ---")
            winning_configs_obj1, winning_scores_obj1 = self._perform_model_selection(1, warm_start_X, warm_start_Y1)

            print("\n--- Running Model Selection for Objective 2 ---")
            winning_configs_obj2, winning_scores_obj2 = self._perform_model_selection(2, warm_start_X, warm_start_Y2)

            self.config["winning_ensemble_obj1"] = {"configs": winning_configs_obj1, "scores": winning_scores_obj1}
            self.config["winning_ensemble_obj2"] = {"configs": winning_configs_obj2, "scores": winning_scores_obj2}

            print("[Model Selection] Creating final optimizer with independent winning ensembles...")
            self.setup_optimizer()

            print(f"[Model Selection] Warm-starting the winning ensembles with {n_warm_starts} points...")
            self._feed_data_to_optimizer(warm_start_X, warm_start_Y1, warm_start_Y2)
        else:
            self.setup_optimizer()
            n_warm_starts = 0
            if self.warm_start_file:
                n_warm_starts = self._perform_warm_start(force_fit_on_last=True)

        print(f" Warm-start complete. Loaded {n_warm_starts} design points. " f"Initializing {self.n_samples_all} new exploration iterations.")

        param_names = [dim.name for dim in self.problem_space]

        for iteration in range(self.n_samples_all):
            iter_start = time.time()

            next_x = self.opt.ask()
            next_x_dict = dict(zip(param_names, next_x))
            current_iter_label = n_warm_starts + iteration + 1
            total_samples = n_warm_starts + self.n_samples_all
            print(f"\nIteration {current_iter_label}/{total_samples} (New iteration {iteration + 1}/{self.n_samples_all})")
            print(f"   Design configuration: {next_x_dict}")

            evaluation_record = self.evaluate_design(next_x)
            scaled_objectives = self._sanitize_scaled_objectives(
                evaluation_record.get("scaled_objectives"),
                context=f"[Iteration {current_iter_label}]",
            )
            raw_objectives = evaluation_record.get("objectives")

            if not evaluation_record.get("valid") or scaled_objectives is None or raw_objectives is None:
                print("   Warning: Invalid or missing design point. Applying penalty.")
                obj1_scale = self.penalty_value
                obj2_scale = self.penalty_value
                objectives = [self.penalty_value, self.penalty_value]
                raw_objectives = [None, None]
                is_pareto_point = False
                eval_info = {
                    "iteration": iteration + 1,
                    "design_point": next_x,
                    "objectives": [None, None],
                    "raw_objectives": raw_objectives,
                    "is_pareto_up_to_now": False,
                    "time": time.time() - iter_start,
                    "pruned": True,
                }
            else:
                obj1_scale, obj2_scale = scaled_objectives
                obj1_raw, obj2_raw = raw_objectives
                objectives = [obj1_scale, obj2_scale]
                print(f"   Evaluation results: obj1_scale = {obj1_scale:.4f}, obj2_scale = {obj2_scale:.4f}")
                print(f"                      obj1_raw = {obj1_raw:.4f}, obj2_raw = {obj2_raw:.4f}")
                is_pareto_point = self.update_pareto_front(objectives)
                eval_info = {
                    "iteration": iteration + 1,
                    "design_point": next_x,
                    "objectives": objectives,
                    "raw_objectives": raw_objectives,
                    "is_pareto_up_to_now": is_pareto_point,
                    "time": time.time() - iter_start,
                    "pruned": False,
                }

            self.opt.tell(next_x, obj1_scale, obj2_scale)

            self.all_evaluations.append(eval_info)
            if not eval_info["pruned"]:
                full_data_record = evaluation_record

                save_iteration_result(
                    iteration_num=iteration + 1,
                    dse_config=full_data_record.get("dse_config"),
                    arch_config=full_data_record.get("architecture_config"),
                    model_config=full_data_record.get("model_config"),
                    para_config=full_data_record.get("parallelism_config"),
                    sim_results=full_data_record.get("simulation_results"),
                    cost_results=full_data_record.get("cost_results"),
                    objectives=raw_objectives,
                    scaled_objectives=objectives,
                    result_file=self.opt_result_file,
                    evaluation_source=full_data_record.get("evaluation_source"),
                )

            pareto_status = "Pareto Point" if is_pareto_point else "Not Pareto Point"
            print(f"   Performance Metrics: Latency={obj1_scale:.3f}, Cost={obj2_scale:.3f}")
            print(f"   Pareto Status: {pareto_status}")
            print(f"   Current Pareto Front Size: {len(self.pareto_front)}")
            print(f"   Iteration Time: {time.time() - iter_start:.2f}s")

            if (iteration + 1) % 5 == 0:
                self.print_statistics(iteration + 1)

    def _perform_model_selection(self, objective_index: int, X: List[List[Any]], Y: np.ndarray) -> tuple[list, list]:
        print("\n" + "=" * 60)
        print("Starting Ensemble Model Selection (K-Fold CV)")
        print("=" * 60)

        config = self.model_selection_config
        candidate_configs = self.config.get("base_estimators", [])
        num_to_select = config.get("num_ensemble", 1)

        if not candidate_configs:
            raise ValueError("Model selection enabled, but 'base_estimators' list is empty.")

        print(f"Found {len(candidate_configs)} candidate models. Will select the top {num_to_select}.")

        if len(candidate_configs) <= num_to_select:
            print("Number of candidates is not greater than desired ensemble size. Skipping selection.")
            return candidate_configs, [0.0] * len(candidate_configs)

        if len(X) < config.get("selection_k_folds", 5):
            raise ValueError(f"Warm-start data points ({len(X)}) is less than K-Folds.")

        kf = KFold(
            n_splits=config.get("selection_k_folds", 5),
            shuffle=True,
            random_state=self.config.get("random_state", 42),
        )

        model_scores = []

        for i, model_config in enumerate(candidate_configs):
            model_name = model_config.get("name", "Unknown")
            print(f"\nEvaluating candidate {i + 1}/{len(candidate_configs)} for Obj {objective_index}: {model_config}")

            final_params = get_estimator_kwargs(model_name, self.config, instance_config=model_config)
            fold_mapes = []
            X_transformed = self.problem_space.transform(X)

            for fold, (train_index, test_index) in enumerate(kf.split(X_transformed)):
                X_train, X_test = X_transformed[train_index], X_transformed[test_index]
                y_train, y_test = Y[train_index], Y[test_index]

                try:
                    est = cook_estimator(model_name, self.problem_space, **final_params)
                    est.fit(X_train, y_train)
                    y_pred = est.predict(X_test)
                    fold_mapes.append(mean_absolute_percentage_error(y_test, y_pred))
                except Exception as exc:
                    raise RuntimeError(f"Model '{model_name}' failed during fold {fold + 1}: {exc}") from exc

            avg_mape = np.mean(fold_mapes)
            print(f"  Evaluation complete: Avg MAPE (Obj {objective_index})={avg_mape * 100:.2f}%")
            model_scores.append({"config": model_config, "score": avg_mape})

        sorted_models = sorted(model_scores, key=lambda item: item["score"])

        print("\n" + "=" * 60)
        print(f"Model Selection Complete for Objective {objective_index}")
        print("--- Leaderboard ---")
        for i, result in enumerate(sorted_models):
            rank = f"[Selected] No. {i + 1}." if i < num_to_select else f"[Eliminated] No. {i + 1}."
            print(f" {rank:<5} {str(result['config']):<40} (MAPE: {result['score'] * 100:.3f}%)")

        winning_configs = [result["config"] for result in sorted_models[:num_to_select]]
        winning_scores = [result["score"] for result in sorted_models[:num_to_select]]

        print("\n" + "=" * 60)
        print(f"Selected Ensemble for Obj {objective_index} ({num_to_select} models): {winning_configs}")
        print("=" * 60)

        return winning_configs, winning_scores

    def _load_history_from_file(self) -> List[Dict[str, Any]]:
        if not self.warm_start_file:
            raise ValueError("A 'warm_start_file' must be provided.")

        print(f"[Data Loading] Reading history from {self.warm_start_file}...")

        with open(self.warm_start_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        history: List[Dict[str, Any]] = []

        if "evaluation_history" in data and data["evaluation_history"]:
            print("   File format: 'evaluation_history' detected.")
            for record in data["evaluation_history"]:
                if "design_point" not in record:
                    raise ValueError("Record in 'evaluation_history' missing 'design_point'.")

                scaled_objectives = self._sanitize_scaled_objectives(
                    record.get("scaled_objectives", record.get("objectives")),
                    context="[Data Loading] evaluation_history",
                )
                if scaled_objectives is None:
                    if record.get("pruned"):
                        continue
                    raise ValueError("Record in 'evaluation_history' missing scaled objectives.")

                normalized = dict(record)
                normalized["scaled_objectives"] = scaled_objectives
                history.append(normalized)

        elif "iteration_results" in data and data["iteration_results"]:
            print("   File format: 'iteration_results' detected. Converting to history format...")
            raw_history = data["iteration_results"]
            param_names = [dim.name for dim in self.problem_space.dimensions]

            for record in raw_history:
                dse_config = record.get("dse_config")
                if dse_config is None:
                    raise ValueError("Record missing 'dse_config' key.")

                design_point = [dse_config[name] for name in param_names]

                scaled_objectives = self._sanitize_scaled_objectives(
                    record.get("scaled_objectives"),
                    context="[Data Loading] iteration_results",
                )
                if scaled_objectives is None:
                    evaluation_record = self.evaluate_design(design_point)
                    scaled_objectives = self._sanitize_scaled_objectives(
                        evaluation_record.get("scaled_objectives"),
                        context="[Data Loading] re-evaluated iteration_results",
                    )
                    if not evaluation_record.get("valid") or scaled_objectives is None:
                        raise ValueError("Re-evaluation returned None for scaled objectives.")

                normalized = dict(record)
                normalized["design_point"] = design_point
                normalized["scaled_objectives"] = scaled_objectives
                history.append(normalized)
        else:
            raise ValueError("Unknown or empty file format: missing 'evaluation_history' or 'iteration_results'.")

        print(f"   Successfully parsed {len(history)} data points.")
        return history

    def _load_data_for_selection(self) -> Tuple[List[List[Any]], np.ndarray, np.ndarray]:
        history = self._filter_history_for_current_space(
            self._load_history_from_file(),
            context="[Model Selection]",
        )

        X, Y1, Y2 = [], [], []
        for record in history:
            X.append(record["design_point"])
            Y1.append(record["scaled_objectives"][0])
            Y2.append(record["scaled_objectives"][1])

        return X, np.array(Y1), np.array(Y2)

    def _feed_data_to_optimizer(self, X: List[List[Any]], Y1: np.ndarray, Y2: np.ndarray) -> None:
        if not X:
            return

        full_history = self._filter_history_for_current_space(
            self._load_history_from_file(),
            context="[Model Selection]",
        )

        for i, record in enumerate(full_history):
            x = record["design_point"]
            y1, y2 = record["scaled_objectives"]

            is_last_and_fit = i == len(full_history) - 1
            self.opt.tell(x, y1, y2, fit=is_last_and_fit)

            objectives = [y1, y2]
            is_pareto_point = self.update_pareto_front(objectives)
            eval_info = {
                "iteration": f"warm_start_{i + 1}",
                "design_point": x,
                "objectives": objectives,
                "is_pareto_up_to_now": is_pareto_point,
                "time": 0.0,
            }
            self.all_evaluations.append(eval_info)

        print(f"[Warm-Start] Complete. Fed {len(X)} points to the optimizer and trained the final ensembles.")

    def _perform_warm_start(self, force_fit_on_last: bool = True) -> int:
        print(f"[Warm-Start] Attempting to load history from {self.warm_start_file}...")
        try:
            history = self._filter_history_for_current_space(
                self._load_history_from_file(),
                context="[Warm-Start]",
            )
        except Exception:
            return 0

        if not history:
            print("[Warm-Start] No data points found in the history file.")
            return 0

        print(f"[Warm-Start] Loading {len(history)} historical data points...")
        loaded_count = 0

        for i, record in enumerate(history):
            is_last_and_fit = (i == len(history) - 1) and force_fit_on_last

            if "design_point" not in record or "scaled_objectives" not in record:
                raise ValueError(f"Record {i} missing 'design_point' or 'scaled_objectives' keys.")

            x = record["design_point"]
            y1, y2 = record["scaled_objectives"]

            try:
                self.opt.tell(x, y1, y2, fit=is_last_and_fit)
            except Exception as exc:
                print(f"FAIL. [Warm-Start] 'tell' failed at point {i + 1}: {exc}")
                print(f"     Point data: {x}")
                if is_last_and_fit:
                    print("FAIL. [Warm-Start] CRITICAL: Final 'tell' with fit=True failed. Model is not trained.")
                    raise
                continue

            objectives = [y1, y2]
            is_pareto_point = self.update_pareto_front(objectives)
            eval_info = {
                "iteration": f"warm_start_{i + 1}",
                "design_point": x,
                "objectives": objectives,
                "is_pareto_up_to_now": is_pareto_point,
                "time": 0.0,
            }
            self.all_evaluations.append(eval_info)

            loaded_count += 1

        print(f"[Warm-Start] Complete. Successfully loaded {loaded_count} / {len(history)} points.")
        if loaded_count > 0 and force_fit_on_last:
            self.print_statistics(iteration=f"Warm-Start ({loaded_count} points)")

        return loaded_count

    def print_statistics(self, iteration: Any) -> None:
        if len(self.pareto_front) > 0:
            pareto_array = np.array(self.pareto_front)
            current_hv = calculate_hypervolume(pareto_array, self.ref_point)

            print(f"\nIteration {iteration} Detailed Statistics:")
            print(f"   - Number of Pareto points: {len(self.pareto_front)}")
            print(f"   - Current Hypervolume: {current_hv:.6f}")
            print(f"   - Objective 1 scaled range: {pareto_array[:, 0].min():.3f} ~ {pareto_array[:, 0].max():.3f}")
            print(f"   - Objective 2 scaled range: {pareto_array[:, 1].min():.3f} ~ {pareto_array[:, 1].max():.3f}")

    def save_evaluation_history(self, evaluation_history_filename: str) -> None:
        history_data = {
            "case_name": self.case_name,
            "config": self.config,
            "evaluation_history": self.all_evaluations,
            "final_pareto_front": self.pareto_front,
            "metrics_history": self.opt.metrics_history,
            "timestamp": datetime.now().isoformat(),
        }

        try:
            with open(evaluation_history_filename, "w", encoding="utf-8") as f:
                json.dump(history_data, f, indent=2, default=str)
        except Exception as exc:
            print(f"Error saving evaluation history: {exc}")

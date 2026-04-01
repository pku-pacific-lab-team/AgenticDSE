# -----------------------------------------------------------------------------
# Script:      optimizer_multiobj.py
# Description: Modified from original skopt: multi-objective optimizer implementation.
# -----------------------------------------------------------------------------

import copy
import warnings

import numpy as np
from sklearn.base import clone
from sklearn.utils import check_random_state

from design_space_exploration.skopt.acquisition import _gaussian_acquisition
from design_space_exploration.skopt.space import Space, Categorical
from design_space_exploration.skopt.utils import cook_estimator, cook_initial_point_generator, create_result
from design_space_exploration.optimizer_support import (
    calculate_hvi,
    calculate_training_mape,
    get_estimator_kwargs,
    is_pareto,
)


class MyOptimizerMultiobj:
    """
    Multi-objective optimizer inspired by skopt.
    This implementation supports:
    - Independent surrogate models for each objective (e.g., Latency and Cost).
    - Ensemble modeling with dynamic weighting based on validation performance.
    - Hypervolume Improvement (HVI) and Expected Hypervolume Improvement (EHVI) acquisition functions.
    - Candidate space pruning based on user-defined rules.
    - Monitoring of surrogate model performance (e.g., MAPE) at each iteration.
    Note: This is a custom implementation and may not have all the features or optimizations of skopt's built-in optimizers. It is designed to be flexible for our specific multi-objective DSE use case.
    """

    def __init__(
        self,
        dimensions,
        base_estimator=None,
        base_estimator2=None,
        base_estimator_kwargs=None,
        n_initial_points=10,
        initial_point_generator="lhs",
        n_jobs=1,  # For the optimizer
        acq_func="HVI",
        acq_optimizer="full",
        random_state=None,
        model_queue_size=1,
        acq_func_kwargs=None,
        acq_optimizer_kwargs=None,
        candidate_space_pruning=None,
        enable_tell_monitoring=False,
    ):
        """
        Initializes the multi-objective optimizer.
        Args:
            dimensions: The search space dimensions.
            base_estimator: The surrogate model for the first objective.
            base_estimator2: The surrogate model for the second objective.
            base_estimator_kwargs: Keyword arguments for the surrogate models.
            n_initial_points: Number of initial random points.
            initial_point_generator: Method to generate initial points.
            n_jobs: Number of parallel jobs for optimization.
            acq_func: The acquisition function to use.
            acq_optimizer: The optimizer for the acquisition function.
            random_state: Random state for reproducibility.
            model_queue_size: Maximum number of models to keep in the queue.
            acq_func_kwargs: Additional kwargs for the acquisition function.
            acq_optimizer_kwargs: Additional kwargs for the acquisition optimizer.
            candidate_space_pruning: Rules for pruning the candidate space.
            enable_tell_monitoring: Whether to calculate MAPE during tell().
        """

        self.rng = np.random.RandomState(random_state)
        self.candidate_space_pruning = candidate_space_pruning or {}

        # Ensemble weights for each objective
        self.weights_obj1_ = None
        self.weights_obj2_ = None
        estimator_kwargs = base_estimator_kwargs or {}
        self.weighting_strategy = estimator_kwargs.get('ensemble_weighting_strategy', 'uniform')
        self.ensemble_beta = estimator_kwargs.get('ensemble_beta', 10.0)

        # MAPE metrics monitoring
        self.enable_tell_monitoring = enable_tell_monitoring
        self.metrics_history = []

        # Acquisition function configuration
        self.acq_func = acq_func
        self.acq_func_kwargs = acq_func_kwargs or {}
        self.ref_point = self.acq_func_kwargs.get("ref_point", [1.0, 1.0])
        self.ehvi_integral_num = self.acq_func_kwargs.get("ehvi_integral_num", 16)

        # Initial points configuration
        self._n_initial_points = n_initial_points
        self.n_initial_points_ = n_initial_points

        # Independent surrogate models for each objective
        self.base_estimators_obj1_ = []
        self.base_estimators_obj2_ = []

        # Prioritize the new 'base_estimators' list if it exists
        if 'winning_ensemble_obj1' in estimator_kwargs and 'winning_ensemble_obj2' in estimator_kwargs:
            print("[Optimizer] Independent ensemble mode detected.")

            # Setup for Objective 1
            ensemble_info_obj1 = estimator_kwargs['winning_ensemble_obj1']
            configs_obj1 = ensemble_info_obj1['configs']
            scores_obj1 = ensemble_info_obj1['scores']
            self.base_estimators_obj1_ = self._initialize_ensemble(configs_obj1, dimensions, estimator_kwargs)
            self.weights_obj1_ = self._calculate_initial_weights(scores_obj1, "Objective 1")

            # Setup for Objective 2
            ensemble_info_obj2 = estimator_kwargs['winning_ensemble_obj2']
            configs_obj2 = ensemble_info_obj2['configs']
            scores_obj2 = ensemble_info_obj2['scores']
            self.base_estimators_obj2_ = self._initialize_ensemble(configs_obj2, dimensions, estimator_kwargs)
            self.weights_obj2_ = self._calculate_initial_weights(scores_obj2, "Objective 2")

        else:
            # Fallback to legacy single-model setup
            print("[Optimizer] Single model mode: Initializing one surrogate model per objective.")
            # For single model, estimator_kwargs are the parameters themselves
            single_model_params = get_estimator_kwargs(base_estimator, estimator_kwargs)
            est1 = cook_estimator(base_estimator, space=dimensions, **single_model_params)
            est2 = cook_estimator(base_estimator2, space=dimensions, **single_model_params) if base_estimator2 else est1
            if est1 is not None:
                self.base_estimators_obj1_.append(est1)
            if est2 is not None:
                self.base_estimators_obj2_.append(est2)

        # Check if any models were created
        if not self.base_estimators_obj1_ or not self.base_estimators_obj2_:
            raise RuntimeError("Failed to initialize surrogate models for one or both objectives.")

        # Acquisition optimizer configuration
        self.acq_optimizer = acq_optimizer
        self.acq_optimizer_kwargs = acq_optimizer_kwargs or {}
        self.n_points = self.acq_optimizer_kwargs.get("n_points", 10000)

        # Configure the overall design space
        self.space = dimensions

        # Create a permanent search space that respects pruning
        self.search_space = self.space  # Default to the full space
        if self.candidate_space_pruning:
            print("[Optimizer] Pruning rules detected. Creating a constrained search space...")
            pruned_dimensions = []
            for dim in self.space.dimensions:
                if dim.name in self.candidate_space_pruning:
                    # Rule exists: use the pruned list of categories
                    pruned_categories = self.candidate_space_pruning[dim.name]
                    # (Safety check) Ensure pruned categories are a subset of original ones
                    valid_new_categories = [c for c in pruned_categories if c in dim.categories]
                    pruned_dimensions.append(Categorical(valid_new_categories, prior=None, transform=dim.transform_, name=dim.name))
                else:
                    # Rule does not exist: use the original full dimension
                    pruned_dimensions.append(dim)
            # Create the permanent, pruned Space object
            self.search_space = Space(pruned_dimensions)
            print(f"[Optimizer] Constrained search space created successfully.")

        # Initial point generator setup
        self._initial_point_generator = cook_initial_point_generator(initial_point_generator)
        self._initial_samples = None
        if self._initial_point_generator is not None and n_initial_points > 0:
            self._initial_samples = self._initial_point_generator.generate(
                self.space.dimensions, n_initial_points, random_state=self.rng.randint(0, np.iinfo(np.int32).max)
            )

        # Initialize data storage
        self.max_model_queue_size = model_queue_size
        self.models = []
        self.Xi = []
        self.yi = []  # Obj1
        self.yi2 = []  # Obj2
        self.current_pareto_x = []  # Pareto design points
        self.current_pareto_y = []  # Pareto objective values
        self.cache_ = {}
        self._next_x = None

    def ask(self, n_points=None, strategy="cl_min"):
        """Obtain the next point(s) to evaluate"""
        if n_points is not None:
            raise NotImplementedError("Parallel sampling (n_points > 1) is not implemented in this multi-objective optimizer.")

        return self._ask()

    def _ask(self):
        """Suggest the next point to evaluate based on the current surrogate models and acquisition function."""

        # --- Phase 1: Initial sampling phase ---
        if self._n_initial_points > 0:
            if self._initial_samples is None:
                return self.space.rvs(random_state=self.rng)[0]

            idx = len(self._initial_samples) - self._n_initial_points
            if idx < len(self._initial_samples):
                return self._initial_samples[idx]
            else:
                return self.space.rvs(random_state=self.rng)[0]

        # --- Phase 2: DUMMY mode iteration ---
        elif self.base_estimators_obj1_ is None or self.base_estimators_obj2_ is None:
            # Return a random point from the constrained search space
            return self.search_space.rvs(random_state=self.rng)[0]

        # --- Phase 3: Using surrogate models phase ---
        # Initial sampling has ended, _n_initial_points is 0, and we have real models to use for suggesting the next point.
        else:
            if not self.models:
                raise RuntimeError(
                    "No surrogate models are available for suggesting the next point. This should not happen if initial sampling is complete."
                )

            if not hasattr(self, '_next_x') or self._next_x is None:
                print("Warning: _next_x is None. This indicates that the previous 'tell' call failed to compute the next point.")
                print("Falling back to random sampling.")
                return self.search_space.rvs(random_state=self.rng)[0]

            next_x = self._next_x

            # Check if we repeatedly suggest the same point
            # This can happen if the acquisition function optimization gets stuck or if the surrogate models are not providing useful gradients.
            min_delta_x = min([self.space.distance(next_x, xi) for xi in self.Xi])

            if abs(min_delta_x) <= 1e-8:
                warnings.warn("The objective function has been evaluated at this point before.")
                print(
                    f"Warning: The suggested sample point {next_x} is too close to an existing data point. Falling back to random sampling within the constrained space."
                )
                # Fallback to random sampling from the constrained search space to encourage exploration and avoid getting stuck
                return self.search_space.rvs(random_state=self.rng)[0]

            return next_x

    def _update_pareto_front(self):
        """Update the current Pareto front based on all evaluated points."""
        if not self.Xi:
            return

        all_points = list(zip(self.yi, self.yi2))
        pareto_front = []

        # Reconstruct the Pareto front from all evaluated points
        for y1, y2 in all_points:
            point = [y1, y2]
            is_pareto_point, pareto_front = is_pareto(point, pareto_front)

        self.current_pareto_x = []
        self.current_pareto_y = []

        for pareto_point in pareto_front:
            for i, (y1, y2) in enumerate(all_points):
                if abs(y1 - pareto_point[0]) < 1e-6 and abs(y2 - pareto_point[1]) < 1e-6:
                    self.current_pareto_x.append(self.Xi[i])
                    self.current_pareto_y.append(pareto_point)
                    break

    def _select_candidate_by_hvi(self, candidate_points, est_ensemble_obj1, est_ensemble_obj2):
        """Compute the HVI values for the candidate points and return the index of the best point."""
        if not self.current_pareto_y:
            # If no Pareto front is available, randomly select a point
            return self.rng.randint(0, len(candidate_points))

        # Predict the objective values for the candidate points
        X_transform = self.space.transform(candidate_points)

        # Average predictions from the ensemble
        all_preds_y1 = [est.predict(X_transform) for est in est_ensemble_obj1]
        all_preds_y2 = [est.predict(X_transform) for est in est_ensemble_obj2]

        # Use independent weights for each objective's ensemble
        weights1 = self.weights_obj1_ if self.weights_obj1_ is not None else np.full(len(all_preds_y1), 1.0 / len(all_preds_y1))
        weights2 = self.weights_obj2_ if self.weights_obj2_ is not None else np.full(len(all_preds_y2), 1.0 / len(all_preds_y2))

        pred_y1 = np.average(all_preds_y1, axis=0, weights=weights1)
        pred_y2 = np.average(all_preds_y2, axis=0, weights=weights2)

        candidate_objectives = np.column_stack([pred_y1, pred_y2])

        # Calculate HVI for each candidate point
        best_index, best_candidate, hvi_values, has_valid = calculate_hvi(
            candidate_points=candidate_objectives, current_pareto_front=self.current_pareto_y, ref_point=self.ref_point
        )

        if best_index is not None:
            return best_index
        else:
            distances = np.sqrt(pred_y1**2 + pred_y2**2)
            return np.argmin(distances)

    def _select_candidate_by_ehvi(self, candidate_points, est_ensemble_obj1, est_ensemble_obj2):
        """
        Computes Expected Hypervolume Improvement (EHVI) using Monte Carlo approximation.
        """
        if not self.current_pareto_y:
            return self.rng.randint(0, len(candidate_points))

        X_transform = self.space.transform(candidate_points)

        # 1. Get predictions from all models in each ensemble
        all_preds_y1 = np.array([est.predict(X_transform) for est in est_ensemble_obj1])
        all_preds_y2 = np.array([est.predict(X_transform) for est in est_ensemble_obj2])

        weights1 = self.weights_obj1_ if self.weights_obj1_ is not None else None
        weights2 = self.weights_obj2_ if self.weights_obj2_ is not None else None

        # 2. Calculate weighted mean and standard deviation for each candidate point
        mean_y1 = np.average(all_preds_y1, axis=0, weights=weights1)
        mean_y2 = np.average(all_preds_y2, axis=0, weights=weights2)

        # Use variance of ensemble predictions as uncertainty measure
        std_y1 = np.sqrt(np.average((all_preds_y1 - mean_y1) ** 2, axis=0, weights=weights1))
        std_y2 = np.sqrt(np.average((all_preds_y2 - mean_y2) ** 2, axis=0, weights=weights2))

        ehvi_values = []

        # 3. Loop through each candidate point
        for i in range(len(candidate_points)):
            m1, s1 = mean_y1[i], std_y1[i]
            m2, s2 = mean_y2[i], std_y2[i]

            # Create the grid for numerical integration
            # Use a small number of samples (e.g., 16) to keep it manageable
            y1_samples = np.linspace(m1 - 2 * s1, m1 + 2 * s1, self.ehvi_integral_num)
            y2_samples = np.linspace(m2 - 2 * s2, m2 + 2 * s2, self.ehvi_integral_num)

            total_ehvi = 0.0

            # 4. Perform Monte Carlo integration
            for y1_s in y1_samples:
                for y2_s in y2_samples:
                    _, hvi, _, _ = calculate_hvi(
                        candidate_points=np.array([[y1_s, y2_s]]), current_pareto_front=self.current_pareto_y, ref_point=self.ref_point
                    )
                    if hvi is not None:
                        total_ehvi += hvi[0]  # hvi is returned as a list

            ehvi_values.append(total_ehvi / (self.ehvi_integral_num**2))

        return np.argmax(ehvi_values)

    def tell(self, x, y1, y2, fit=True):
        """Update the optimizer with the new observation (x, y1, y2) and optionally refit the surrogate models."""
        # Store the new observation
        self.Xi.append(x)
        self.yi.append(y1)
        self.yi2.append(y2)
        self._n_initial_points -= 1

        self.cache_ = {}
        self._update_pareto_front()

        # Bypass model fitting (est.fit) in the following scenarios:
        # 1. Still in the initial sampling phase (n_initial_points > 0)
        # 2. fit labeled as False
        # 3. No surrogate models are defined
        if self._n_initial_points > 0 or not fit or self.base_estimators_obj1_ is None or self.base_estimators_obj2_ is None:
            result = self._create_result()
            return result

        # Fit all models in the ensembles
        ensemble1 = [clone(est) for est in self.base_estimators_obj1_]
        ensemble2 = [clone(est) for est in self.base_estimators_obj2_]

        Xi_transform = self.space.transform(self.Xi)

        print(f"   Fitting {len(ensemble1)} models for objective 1...")
        for est in ensemble1:
            est.fit(Xi_transform, self.yi)
        print(f"   Fitting {len(ensemble2)} models for objective 2...")
        for est in ensemble2:
            est.fit(Xi_transform, self.yi2)

        # self.models now stores a list of lists: [[obj1_model1, obj1_model2], [obj2_model1, obj2_model2]]
        trained_ensembles = [ensemble1, ensemble2]
        if self.max_model_queue_size is None:
            self.models.append(trained_ensembles)
        elif len(self.models) < self.max_model_queue_size:
            self.models.append(trained_ensembles)
        else:
            self.models.pop(0)
            self.models.append(trained_ensembles)

        # Calculate MAPE for monitoring and dynamic weighting
        if self.enable_tell_monitoring:
            # Calculate MAPE for each model in the ensemble and average them
            mapes1 = [calculate_training_mape(est, Xi_transform, self.yi) for est in ensemble1]
            mapes2 = [calculate_training_mape(est, Xi_transform, self.yi2) for est in ensemble2]

            # --- Dynamic Weighting Logic ---
            if self.weighting_strategy == 'dynamic':
                # Update weights for Objective 1
                scores_neg1 = -np.array(mapes1)
                exp_scores1 = np.exp(self.ensemble_beta * scores_neg1)
                self.weights_obj1_ = exp_scores1 / np.sum(exp_scores1)
                print(f"  Dynamic weights updated (Obj 1): {self.weights_obj1_}")

                # Update weights for Objective 2
                scores_neg2 = -np.array(mapes2)
                exp_scores2 = np.exp(self.ensemble_beta * scores_neg2)
                self.weights_obj2_ = exp_scores2 / np.sum(exp_scores2)
                print(f"  Dynamic weights updated (Obj 2): {self.weights_obj2_}")

            avg_mape1 = np.average(mapes1, axis=0, weights=self.weights_obj1_) if self.weights_obj1_ is not None else np.mean(mapes1)
            avg_mape2 = np.average(mapes2, axis=0, weights=self.weights_obj2_) if self.weights_obj2_ is not None else np.mean(mapes2)

            metrics = {
                'iteration': len(self.Xi),
                'train_mape_cpi': avg_mape1,
                'train_mape_power': avg_mape2,
            }

            self.metrics_history.append(metrics)
            print(f"  Ensemble Monitoring (iter {metrics['iteration']}):")
            print(f"    - Avg Train MAPE (Objective 1): {avg_mape1*100:.2f}%")
            print(f"    - Avg Train MAPE (Objective 2): {avg_mape2*100:.2f}%")

        # Select the next point to evaluate using the acquisition function
        if self.acq_optimizer == "full":
            candidate_points = self.search_space.rvs(n_samples=self.n_points, random_state=self.rng)

            if self.acq_func == "HVI":
                next_index = self._select_candidate_by_hvi(candidate_points, ensemble1, ensemble2)
            elif self.acq_func == "EHVI":
                print("[Optimizer] Using EHVI acquisition function.")
                next_index = self._select_candidate_by_ehvi(candidate_points, ensemble1, ensemble2)
            else:
                raise ValueError(f"Unsupported acquisition function: {self.acq_func}")

            self._next_x = candidate_points[next_index]

        result = self._create_result()
        return result

    def _initialize_ensemble(self, configs, dimensions, estimator_kwargs):
        """Helper to create a list of estimator instances from configs."""
        ensemble = []
        for model_config in configs:
            model_name = model_config['name']
            final_params = get_estimator_kwargs(model_name, estimator_kwargs, instance_config=model_config)
            ensemble.append(cook_estimator(model_name, space=dimensions, **final_params))
        return ensemble

    def _calculate_initial_weights(self, scores, objective_name):
        """Helper to calculate weights for static or uniform strategies."""
        num_models = len(scores)
        if self.weighting_strategy == 'static':
            if scores:
                print(f"[Optimizer] Static weighting for {objective_name}: Using scores {scores}")
                scores_neg = -np.array(scores)
                exp_scores = np.exp(self.ensemble_beta * scores_neg)
                weights = exp_scores / np.sum(exp_scores)
                print(f"[Optimizer] Calculated static weights for {objective_name}: {weights}")
                return weights
            else:
                print(f"[Optimizer] Warning: Static weighting for {objective_name} enabled but no scores found. Falling back to uniform.")
                return np.full(num_models, 1.0 / num_models)

        elif self.weighting_strategy == 'uniform':
            print(f"[Optimizer] Uniform weighting for {objective_name}: All models have equal influence.")
            return np.full(num_models, 1.0 / num_models)

        # For 'dynamic', weights are calculated later, so return None for now.
        return None

    def _create_result(self):
        """Create a result object compatible with the original OptimizerMultiobj format."""

        class SimpleResult:
            def __init__(self, Xi, yi, yi2, pareto_x, pareto_y):
                self.x = Xi
                self.yi = yi
                self.yi2 = yi2
                self.current_pareto_x = pareto_x
                self.current_pareto_y = pareto_y
                self.func_vals = []  # Compatibility with skopt's expected result structure
                self.models = []  # Compatibility with skopt's expected result structure

        return SimpleResult(Xi=self.Xi, yi=self.yi, yi2=self.yi2, pareto_x=self.current_pareto_x, pareto_y=self.current_pareto_y)

    def copy(self, random_state=None):
        """Create a deep copy of the optimizer, including surrogate models and data."""

        # Reconstruct kwargs for initialization
        init_kwargs = {
            'dimensions': self.space.dimensions,
            'n_initial_points': self.n_initial_points_,
            'initial_point_generator': self._initial_point_generator,
            'acq_func': self.acq_func,
            'acq_optimizer': self.acq_optimizer,
            'acq_func_kwargs': self.acq_func_kwargs,
            'acq_optimizer_kwargs': self.acq_optimizer_kwargs,
            'random_state': random_state,
        }

        optimizer = MyOptimizerMultiobj(**init_kwargs)
        optimizer.base_estimators_obj1_ = [clone(est) for est in self.base_estimators_obj1_]
        optimizer.base_estimators_obj2_ = [clone(est) for est in self.base_estimators_obj2_]

        optimizer._initial_samples = self._initial_samples
        if self.Xi:
            for x, y1, y2 in zip(self.Xi, self.yi, self.yi2):
                optimizer.tell(x, y1, y2, fit=False)

        return optimizer

    def run(self, func1, func2, n_iter=1):
        """Run the optimization loop"""
        for _ in range(n_iter):
            x = self.ask()
            y1 = func1(x)
            y2 = func2(x)
            self.tell(x, y1, y2)

        return self._create_result()

# -----------------------------------------------------------------------------
# Script:      optimizer_support.py
# Description: Provides optimizer utilities for multi-objective DSE.
# -----------------------------------------------------------------------------

import copy
import numpy as np
import torch
from botorch.utils.multi_objective.box_decompositions.dominated import DominatedPartitioning
from sklearn.metrics import mean_absolute_percentage_error


def _filter_points_within_ref_point(points, ref_point):
    ref_point_array = np.asarray(ref_point, dtype=float)
    points_array = np.asarray(points, dtype=float)

    if points_array.size == 0:
        return np.empty((0, len(ref_point_array)), dtype=float)
    if points_array.ndim == 1:
        points_array = points_array.reshape(1, -1)

    return points_array[np.all(points_array <= ref_point_array, axis=1)]


def is_pareto(new_point, existing_pareto_front):
    """
    Determines if a new point is a Pareto point with respect to an existing Pareto front, and returns the updated Pareto front if it is.

    Args:
        new_point: [Objective 1, Objective 2]
        existing_pareto_front: Existing Pareto front point list [[obj1_1, obj2_1], [obj1_2, obj2_2], ...]

    Returns:
        is_pareto_point: bool, whether the new point is a Pareto point
        new_pareto_front: list, updated Pareto front
    """
    new_pareto_front = copy.deepcopy(existing_pareto_front)

    # If the existing Pareto front is empty, the new point is automatically a Pareto point
    if not new_pareto_front:
        new_pareto_front.append(new_point)
        return True, new_pareto_front

    # Check if the new point is dominated by any point in the existing Pareto front
    is_dominated = False
    for point in new_pareto_front:
        # If the new point is worse than or equal to an existing point in both objectives, it is dominated
        if point[0] <= new_point[0] and point[1] <= new_point[1]:
            is_dominated = True
            break

    # Return early if the new point is dominated (not a Pareto point)
    if is_dominated:
        return False, new_pareto_front

    # Construct the new Pareto front by removing points dominated by the new point and adding the new point
    # Remove points that are dominated by the new point
    points_to_remove = []
    for i, point in enumerate(new_pareto_front):
        # If the new point is better than or equal to an existing point in both objectives, the existing point is dominated and should be removed
        if new_point[0] <= point[0] and new_point[1] <= point[1]:
            points_to_remove.append(i)

    # Remove the dominated points in reverse order to avoid index shifting
    for i in sorted(points_to_remove, reverse=True):
        new_pareto_front.pop(i)

    # Add the new point to the Pareto front
    new_pareto_front.append(new_point)

    return True, new_pareto_front


def calculate_hypervolume(pareto_front, ref_point):
    """
    Calculates the hypervolume of a Pareto front with respect to a reference point.

    Args:
        pareto_front: numpy array, shape (n_points, 2)
        ref_point: list or array, shape (2,)

    Returns:
        hv: float, the calculated hypervolume
    """
    pareto_front = _filter_points_within_ref_point(pareto_front, ref_point)
    if pareto_front.size == 0:
        return 0.0

    # Use PyTorch tensors
    pareto_tensor = torch.Tensor(pareto_front)
    ref_tensor = torch.Tensor(ref_point)

    # Botorch expects the Pareto front and reference point to be negated for hypervolume calculation (since it assumes maximization)
    pareto_neg = -pareto_tensor
    ref_neg = -ref_tensor

    # Calculate hypervolume using Botorch's DominatedPartitioning
    try:
        partitioning = DominatedPartitioning(ref_point=ref_neg, Y=pareto_neg)
        hv = partitioning.compute_hypervolume().item()
        return hv
    except Exception as e:
        print(f"Error calculating hypervolume: {e}")
        return 0.0


def calculate_hvi(candidate_points, current_pareto_front, ref_point):
    """
    Calculates the hypervolume improvement (HVI) for each candidate point.

    Args:
        candidate_points: numpy array, shape (n_candidates, 2), Candidate point objectives
        current_pareto_front: numpy array, shape (n_pareto, 2), Current Pareto front objectives
        ref_point: list or array, shape (2,), Reference point selected after normalization

    Returns:
        best_index: int, index of the candidate point with the highest HVI
        best_candidate: numpy array, shape (2,), coordinates of the best candidate point
        hvi_values: numpy array, shape (n_candidates,), hypervolume improvement values for each candidate point
        has_valid_candidate: bool, whether there are valid Pareto points
    """
    ref_point_array = np.asarray(ref_point, dtype=float)

    if isinstance(current_pareto_front, np.ndarray):
        current_front_list = _filter_points_within_ref_point(current_pareto_front, ref_point_array).tolist()
    elif isinstance(current_pareto_front, list):
        current_front_list = _filter_points_within_ref_point(copy.deepcopy(current_pareto_front), ref_point_array).tolist()
    else:
        raise TypeError("current_pareto_front must be a list or Numpy array")

    if not isinstance(candidate_points, np.ndarray):
        candidate_points = np.array(candidate_points)

    current_hv = calculate_hypervolume(current_pareto_front, ref_point)

    hvi_values = []
    valid_candidates = []

    # Calculate HVI for each candidate point and determine if it is a Pareto point
    for i, candidate in enumerate(candidate_points):
        if np.any(candidate > ref_point_array):
            hvi_values.append(0.0)
            continue

        is_pareto_point, new_front = is_pareto(candidate.tolist(), current_front_list)
        if is_pareto_point:
            new_hv = calculate_hypervolume(new_front, ref_point)
            hvi = new_hv - current_hv
            hvi_values.append(hvi)
            valid_candidates.append((i, candidate, hvi))
        else:
            hvi_values.append(0.0)

    hvi_values = np.array(hvi_values)

    if valid_candidates:
        best_index, best_candidate, best_hvi = max(valid_candidates, key=lambda x: x[2])
        has_valid_candidate = True
    else:
        best_index = None
        best_candidate = None
        has_valid_candidate = False

    return best_index, best_candidate, hvi_values, has_valid_candidate


# Centralized helper for surrogate model parameters
def get_estimator_kwargs(model_name: str, dse_config: dict, instance_config: dict = None) -> dict:
    """
    Extracts and finalizes the keyword arguments for a given estimator.

    This function performs a three-step merge:
    1. Universal parameters (e.g., random_state).
    2. Default parameters for the model type from `model_configs`.
    3. Instance-specific parameters (e.g., from a `base_estimators` list).

    It also handles special parameter mappings, like for GBRT.

    Args:
        model_name: The name of the model (e.g., "GP", "RF").
        dse_config: The main DSE configuration dictionary.
        instance_config: An optional dictionary for instance-specific parameters.

    Returns:
        A dictionary of final parameters for the specified model instance.
    """
    # 1. Start with universal parameters applicable to most models
    final_params = {'random_state': dse_config.get('random_state'), 'n_jobs': dse_config.get('n_jobs')}

    # 2. Get and merge the model-specific default configurations
    model_configs = dse_config.get('model_configs', {})
    default_params = model_configs.get(model_name, {})
    final_params.update(default_params)

    # 3. Merge instance-specific parameters, which have the highest priority
    if instance_config:
        final_params.update(instance_config)

    # 4. Handle special parameter mappings
    if model_name == "GBRT" and 'n_estimators' in final_params:
        final_params['base_estimator__n_estimators'] = final_params.pop('n_estimators')

    # 5. Clean up and return
    # Exclude 'name' key as it's not a valid model parameter
    final_params = {k: v for k, v in final_params.items() if k != 'name' and v is not None}

    return final_params


# Calculate the Mean Absolute Percentage Error (MAPE) on the training set.
def calculate_training_mape(est, X_transform, y_true):
    """
    Calculates the MAPE for a single model on the current training set.

    Args:
        est: The trained model instance.
        X_transform: The transformed training input data.
        y_true: The true target values.

    Returns:
        The calculated MAPE as a float. Returns -1.0 if an error occurs.
    """
    if est is None or y_true is None:
        return -1.0  # Return an error code for invalid input

    try:
        y_pred = est.predict(X_transform)
        mape = mean_absolute_percentage_error(y_true, y_pred)
        return mape
    except Exception as e:
        print(f"Warning: MAPE calculation failed: {e}")
        return -1.0  # Return an error code

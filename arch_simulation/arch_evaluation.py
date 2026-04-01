# -----------------------------------------------------------------------------
# Script:      arch_evaluation.py
# Description: Coordinates architecture performance and cost evaluations.
# -----------------------------------------------------------------------------

import os
import json
import logging
import fcntl
import tempfile
from datetime import datetime

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
PUBLIC_ONLINE_EVAL_ERROR = "Online evaluation is not supported yet. Use lookup_only mode with the shipped demo lookup dataset instead."


def obtain_system_perf(model_config, arch_config, para_config, current_iter, logger, use_scalesim=True, run_single_sys=True):
    raise RuntimeError(PUBLIC_ONLINE_EVAL_ERROR)


def obtain_system_cost(arch_config, logger=None):
    raise RuntimeError(PUBLIC_ONLINE_EVAL_ERROR)


def get_process_safe_iteration_count(counter_file):
    """
    Safely increments and returns a shared iteration counter using file locking.
    This prevents race conditions when multiple processes run in parallel.
    """
    with open(counter_file, 'a+') as f:
        # Acquire an exclusive lock on the file
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        val = f.read()
        count = int(val) + 1 if val else 1
        f.seek(0)
        f.truncate()
        f.write(str(count))
        # Release the lock
        fcntl.flock(f, fcntl.LOCK_UN)
        return count


def load_config_from_json(json_file_path, file_type, model_name='gpt3_175b'):
    try:
        with open(json_file_path, 'r') as f:
            config_data = json.load(f)

        if file_type == 'model_config':
            model_config = config_data.get(model_name, {})

            # Validate required model config fields
            required_model_fields = [
                'model_name',
                'model_type',
                'templates',
                'd_model',
                'd_ff',
                'num_heads',
                'vocab_size',
                'num_layers',
                'seq_len',
                'batch_size',
                'batch_accum',
            ]

            missing_model_fields = [field for field in required_model_fields if field not in model_config]
            if missing_model_fields:
                raise ValueError(f"Missing required model config fields: {missing_model_fields}")

            return model_config

        elif file_type == 'arch_config':
            arch_config = config_data

            # Validate required arch config fields
            required_arch_fields = [
                'device',
                'num_chiplets',
                'num_arrays',
                'array_width',
                'array_height',
                'DRAM_cap_GB',
                'DRAM_bw_GBps',
                'comp_density',
                'D2D_bw_density',
                'comm_latency',
            ]

            missing_arch_fields = [field for field in required_arch_fields if field not in arch_config]
            if missing_arch_fields:
                raise ValueError(f"Missing required arch config fields: {missing_arch_fields}")

            return arch_config
        else:
            raise ValueError(f'Unsupported file type: {file_type}')

    except FileNotFoundError:
        raise FileNotFoundError(f"Configuration file not found: {json_file_path}")
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON format in configuration file: {e}")
    except Exception as e:
        raise RuntimeError(f"Error loading configuration from {json_file_path}: {e}")


def setup_detailed_logging(log_dir="dse_logs"):
    os.makedirs(log_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y-%m-%d-%H-%M-%S-%f")[:-3]
    detailed_log_file = os.path.join(log_dir, f"run_dse_{timestamp}.log")

    logger = logging.getLogger('dse')
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    file_handler = logging.FileHandler(detailed_log_file, encoding='utf-8')
    file_handler.setLevel(logging.INFO)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)

    formatter = logging.Formatter('[%(asctime)s] %(message)s')
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger


def log_configurations(logger, arch_config, model_config):
    logger.info("==== BEGIN: Optimization Step ====")
    logger.info("Architectural Configuration:")
    for key, value in arch_config.items():
        logger.info(f"  {key}: {value}")

    logger.info("Model Configuration:")
    for key, value in model_config.items():
        logger.info(f"  {key}: {value}")


def calculate_inference_memory(
    hidden_size,
    num_layers,
    vocab_size,
    intermediate_size,
    num_attention_heads,
    num_key_value_heads,
    seq_len,
    micro_batch,
    tp=1,
    pp=1,
    dp=1,
    precision_bytes=2,
):
    """
    Calculates the memory consumption for a GPT-like LLM during inference decoding.
    Note: For inference, Data Parallelism (dp) does not reduce memory per device,
    as each device holds a replica of the model weights.

    Args:
        hidden_size (int): The hidden size of the model (d_model).
        num_layers (int): The total number of transformer layers in the model.
        vocab_size (int): The size of the vocabulary.
        intermediate_size (int): The size of the feed-forward network's intermediate layer.
        num_attention_heads (int): The number of attention heads for queries.
        num_key_value_heads (int): The number of key-value heads (for GQA/MQA).
        seq_len (int): The sequence length (context window size).
        micro_batch (int): The batch size per device for a single forward pass.
        tp (int): Tensor Parallelism degree.
        pp (int): Pipeline Parallelism degree.
        dp (int): Data Parallelism degree (for signature consistency, does not affect inference memory).
        precision_bytes (int): Bytes per parameter (e.g., 2 for FP16/BF16).

    Returns:
        dict: A dictionary with memory breakdown and total peak memory in MiB.
    """

    # --- 1. Calculate Model Weights Memory ---
    # Parameters for a single transformer layer
    attention_params = (
        (hidden_size * hidden_size)  # Q projection
        + (hidden_size * (hidden_size // num_attention_heads) * num_key_value_heads)  # K projection
        + (hidden_size * (hidden_size // num_attention_heads) * num_key_value_heads)  # V projection
        + (hidden_size * hidden_size)  # Output projection
    )

    # FFN weights
    ffn_params = (hidden_size * intermediate_size) * 2

    # Total parameters for all layers assigned to a single PP rank
    layers_per_pp_rank = num_layers / pp
    total_layer_params = layers_per_pp_rank * (attention_params + ffn_params)

    # Embedding parameters
    embedding_params = vocab_size * hidden_size

    total_params_per_device = total_layer_params + embedding_params

    # Memory for model weights, sharded by TP.
    model_weights_mib = (total_params_per_device / tp) * precision_bytes / (1024**2)

    # --- 2. Calculate KV Cache Memory ---
    # Size of K and V caches for a single layer on one device
    kv_cache_per_layer = 2 * seq_len * micro_batch * (hidden_size // num_attention_heads) * num_key_value_heads

    # Total KV cache size across all layers assigned to one PP rank, sharded by TP.
    total_kv_cache_params = layers_per_pp_rank * kv_cache_per_layer / tp
    kv_cache_mib = total_kv_cache_params * precision_bytes / (1024**2)

    # --- 3. Calculate Activation Memory ---
    s = 1  # Effective sequence length for computation is 1 during decoding

    # Attention activations: Q, K, V vectors and attention output
    attn_activations = (4 * micro_batch * s * hidden_size) / tp

    # FFN activations: intermediate hidden states
    ffn_activations = (micro_batch * s * intermediate_size * 2) / tp

    # Residual path activations (approx. hidden_size)
    residual_activations = (micro_batch * s * hidden_size) / tp

    # Total activation memory (a simplified but more grounded estimate)
    activation_mib = (attn_activations + ffn_activations + residual_activations) * 2 * precision_bytes / (1024**2)

    # --- 4. Calculate Total Peak Memory ---
    # Sum of all components.
    peak_memory_mib = model_weights_mib + kv_cache_mib + activation_mib

    # Return a structured dictionary with the results
    return {
        "components_mib": {
            "model_weights": model_weights_mib,
            "kv_cache": kv_cache_mib,
            "activations": activation_mib,
        },
        "peak_memory_mib": peak_memory_mib,
        "total_parameters_billion": (num_layers * (attention_params + ffn_params) + embedding_params) / 1e9,
    }


def save_iteration_result(
    iteration_num,
    dse_config,
    arch_config,
    model_config,
    para_config,
    sim_results,
    cost_results,
    objectives,
    result_file,
    scaled_objectives=None,
    source: str = 'exploration',
    evaluation_source: str | None = None,
):
    """
    Saves the complete results of a single DSE iteration to a JSON file in a process-safe manner.
    """
    result_entry = {
        "iteration": iteration_num,
        "source": source,
        "timestamp": datetime.now().isoformat(),
        "process_id": os.getpid(),
        "evaluation_source": evaluation_source,
        "objectives": objectives,
        "scaled_objectives": scaled_objectives,
        "dse_config": dict(dse_config),
        "architecture_config": arch_config,
        "model_config": model_config,
        "parallelism_config": para_config,
        "simulation_results": sim_results,
        "cost_results": cost_results,
    }

    try:
        with open(result_file, 'a+') as f:
            # Lock the file to prevent concurrent writes from other processes
            fcntl.flock(f, fcntl.LOCK_EX)

            # Go to the beginning to check if the file is empty
            f.seek(0)
            content = f.read()

            if not content.strip():
                # This case should not happen if json file is properly initialized
                logging.error(f"Result file '{result_file}' is empty. Cannot save iteration results.")
                fcntl.flock(f, fcntl.LOCK_UN)
                return

            try:
                # Parse the existing JSON list
                existing_data = json.loads(content)

                # Ensure the structure is correct
                if "iteration_results" not in existing_data or not isinstance(existing_data["iteration_results"], list):
                    raise ValueError("JSON file does not have the expected structure with an 'iteration_results' list.")

                # Append the new result entry
                existing_data["iteration_results"].append(result_entry)

                # Write the updated list back to the file
                f.seek(0)
                f.truncate()
                json.dump(existing_data, f, indent=4)

            except json.JSONDecodeError as e:
                logging.error(f"Failed to decode JSON from result file '{result_file}': {e}")

            # Unlock the file
            fcntl.flock(f, fcntl.LOCK_UN)

    except Exception as e:
        # Use a temporary file for this specific process if the main log fails
        tmp_dir = tempfile.gettempdir()
        fallback_file = os.path.join(tmp_dir, f"dse_fallback_{os.getpid()}_{iteration_num}.json")
        with open(fallback_file, 'w') as fb:
            json.dump(result_entry, fb, indent=4)
        logging.error(f"Could not write to main result file '{result_file}': {e}. Saved to fallback: {fallback_file}")

# -----------------------------------------------------------------------------
# Script:      io.py
# Description: Handles DSE result-file initialization and lookup-table loading.
# -----------------------------------------------------------------------------

import json
import logging
import os
import fcntl
from datetime import datetime
from typing import Any, Dict, Iterator, List, Optional


def initialize_dse_result_file(
    result_file: str,
    design_space: dict,
    sampling_algo: str,
    optimizer_type: str = 'Optuna',
    misc_info: Optional[dict] = None,
):
    if os.path.exists(result_file):
        logging.warning(f"Result file {result_file} already exists. It will not be overwritten with initial metadata.")
        return

    initial_data = {
        "dse_start_timestamp": datetime.now().isoformat(),
        "design_space": design_space,
        "optimizer_type": optimizer_type,
        "sampling_algo": sampling_algo,
        "misc_info": misc_info or {},
        "iteration_results": [],
    }

    try:
        with open(result_file, 'w', encoding='utf-8') as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            json.dump(initial_data, f, indent=4)
            fcntl.flock(f, fcntl.LOCK_UN)
        logging.info(f"Initialized DSE result file at {result_file}")
    except Exception as exc:
        logging.error(f"Failed to initialize DSE result file '{result_file}': {exc}")


def create_lookup_key(dse_config: Dict[str, Any], config_keys: Optional[List[str]] = None) -> tuple:
    if config_keys:
        return tuple(dse_config[key] for key in config_keys)
    return tuple(sorted(dse_config.items()))


def iter_dse_iteration_results(result_file_path: str) -> Iterator[Dict[str, Any]]:
    if not os.path.exists(result_file_path):
        raise FileNotFoundError(f"DSE result file not found: {result_file_path}")

    decoder = json.JSONDecoder()
    marker = '"iteration_results"'

    with open(result_file_path, 'r', encoding='utf-8') as f:
        buffer = ''

        while marker not in buffer:
            chunk = f.read(1024 * 1024)
            if not chunk:
                raise ValueError(f"Failed to find 'iteration_results' in {result_file_path}")
            buffer += chunk
            if marker in buffer:
                break
            if len(buffer) > len(marker) * 4:
                buffer = buffer[-len(marker) * 4 :]

        buffer = buffer[buffer.index(marker) + len(marker) :]

        while True:
            stripped = buffer.lstrip()
            if stripped:
                buffer = stripped
                break
            chunk = f.read(1024 * 1024)
            if not chunk:
                raise ValueError(f"Malformed JSON in {result_file_path}: missing iteration_results array")
            buffer += chunk

        if not buffer.startswith(':'):
            raise ValueError(f"Malformed JSON in {result_file_path}: expected ':' after iteration_results")
        buffer = buffer[1:]

        while True:
            stripped = buffer.lstrip()
            if stripped:
                buffer = stripped
                break
            chunk = f.read(1024 * 1024)
            if not chunk:
                raise ValueError(f"Malformed JSON in {result_file_path}: missing iteration_results array")
            buffer += chunk

        if not buffer.startswith('['):
            raise ValueError(f"Malformed JSON in {result_file_path}: iteration_results is not an array")
        buffer = buffer[1:]

        while True:
            while True:
                stripped = buffer.lstrip()
                if stripped != buffer:
                    buffer = stripped
                if not buffer:
                    chunk = f.read(1024 * 1024)
                    if not chunk:
                        raise ValueError(f"Malformed JSON in {result_file_path}: unterminated iteration_results array")
                    buffer += chunk
                    continue
                if buffer[0] == ',':
                    buffer = buffer[1:]
                    continue
                if buffer[0] == ']':
                    return
                break

            while True:
                try:
                    record, index = decoder.raw_decode(buffer)
                    yield record
                    buffer = buffer[index:]
                    break
                except json.JSONDecodeError:
                    chunk = f.read(1024 * 1024)
                    if not chunk:
                        raise ValueError(f"Malformed JSON in {result_file_path}: failed to decode iteration record")
                    buffer += chunk


def build_lookup_table(
    lookup_file_path: str,
    logger: logging.Logger,
    config_keys: Optional[List[str]] = None,
) -> Dict[tuple, Dict[str, Any]]:
    if not os.path.exists(lookup_file_path):
        raise FileNotFoundError(f"Lookup file not found: {lookup_file_path}")

    logger.info(f"Building lookup table from: {lookup_file_path}")

    lookup_table: Dict[tuple, Dict[str, Any]] = {}
    for iteration in iter_dse_iteration_results(lookup_file_path):
        if 'dse_config' in iteration:
            key = create_lookup_key(iteration['dse_config'], config_keys=config_keys)
            lookup_table[key] = iteration

    logger.info(f"Built lookup table with {len(lookup_table)} entries.")
    return lookup_table

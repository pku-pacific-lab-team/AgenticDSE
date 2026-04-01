# -----------------------------------------------------------------------------
# Script:      dse_lookup.py
# Description: Provides lookup-table utilities for full DSE iteration records.
# -----------------------------------------------------------------------------

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple


class FullRecordLookup:
    """Builds and queries a full-record lookup table keyed by design config tuples."""

    def __init__(self) -> None:
        self._table: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
        self._config_keys: List[str] = []

    def build(self, data_path: str, config_keys: List[str]) -> None:
        """
        Builds a lookup table from a DSE results JSON file that contains
        top-level `iteration_results` entries.
        """
        self._config_keys = list(config_keys)
        self._table = {}

        print(f"Building full-record lookup table from {data_path}...")
        with open(data_path, "r", encoding="utf-8") as f:
            all_data = json.load(f)

        iteration_results = all_data.get("iteration_results", [])
        if not iteration_results:
            raise ValueError("JSON file does not contain 'iteration_results' or it is empty.")

        for record in iteration_results:
            dse_config = record.get("dse_config", {})
            try:
                key = tuple(dse_config[k] for k in self._config_keys)
            except KeyError as exc:
                print(f" - Warning: skipping record due to missing key: {exc}")
                continue
            self._table[key] = record

        print(f"Full-record lookup table built with {len(self._table)} entries.")

    def find(self, design_point: List[Any]) -> Optional[Dict[str, Any]]:
        """Returns the full record for a design point, or None if not found."""
        return self._table.get(tuple(design_point))

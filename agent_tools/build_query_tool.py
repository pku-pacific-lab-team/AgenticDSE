# -----------------------------------------------------------------------------
# Script:      build_query_tool.py
# Description: Builds the agent-facing historical DSE query tool.
# -----------------------------------------------------------------------------

from typing import Dict, Any, Optional
from typing_extensions import Annotated

from autogen_core.tools import FunctionTool

from dse_analysis.history import query_historical_data
from prompts.update_context import format_single_design_point


class HistoryQueryTool:
    """A stateful tool to query the DSE history database."""

    def __init__(self, global_history_db_path: str):
        self.global_history_db_path = global_history_db_path

    def query_database(
        self,
        filters: Annotated[
            Optional[Dict[str, Any]],
            """
            A dictionary of filters to apply. Keys can be any parameter from the design space 
            (e.g., 'num_chiplets', 'dram_type') or the objectives ('latency', 'cost').
            For numerical values, you can use range operators like {"lt": 10000, "gte": 5000}.
            For categorical values, provide the exact value, e.g., {"dram_type": "HBM3"}.
            To query without filters, omit this argument or provide an empty dictionary {}.
            Example: {"num_chiplets": 16, "cost": {"lt": 150000}}
            """,
        ] = None,
        max_results: Annotated[int, "The maximum number of design points to return."] = 5,
    ) -> str:
        """
        Query the historical database of all previously evaluated design points to find configurations
        that match specific criteria. Returns a formatted string of matching points.
        """
        # If filters is None (omitted by the agent), default to an empty dictionary.
        query_filters = filters if filters is not None else {}

        matching_points = query_historical_data(global_history_path=self.global_history_db_path, filters=query_filters, max_results=max_results)

        if not matching_points:
            return "No design points found matching the specified criteria."

        if "error" in matching_points[0]:
            return f"An error occurred during the query: {matching_points[0]['error']}"

        response_lines = [f"Found {len(matching_points)} matching design points:"]
        for i, point in enumerate(matching_points, 1):
            response_lines.append(f"\n--- Result {i} ---")
            response_lines.extend(format_single_design_point(point))

        return "\n".join(response_lines)


def build_query_tool(query_tool_instance: HistoryQueryTool) -> FunctionTool:
    """Builds a FunctionTool from a HistoryQueryTool instance."""
    FUNCTION_DESCRIPTION = """
        Query the historical database of all evaluated design points to find configurations matching specific criteria.
    """
    return FunctionTool(
        query_tool_instance.query_database,
        name="query_historical_database",
        description=FUNCTION_DESCRIPTION,
    )

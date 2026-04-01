# -----------------------------------------------------------------------------
# Script:      run_AgenticDSE.py
# Description: Main entrypoint for the multi-agent DSE workflow.
# -----------------------------------------------------------------------------

import asyncio
import logging
import json
import re
import sys
import os
from copy import deepcopy
from pathlib import Path
from collections import defaultdict
from datetime import datetime
from typing import Any, Dict

from autogen_agentchat.base import TaskResult

_PROJECT_ROOT = Path(__file__).resolve().parent
_project_root = str(_PROJECT_ROOT)

from agents import init_agents
from prompts.update_context import (
    build_orchestrator_prompt,
    build_orchestrator_review_prompt,
    build_analyst_task_prompt,
    build_analyst_refinement_prompt,
    build_engineer_task_prompt,
)
from dse_analysis.history import (
    update_and_get_pareto_fronts,
    load_optimization_history,
    uniquify_iterations,
    find_pareto_front,
    load_refined_space_from_results,
)
from dse_analysis.visualization import plot_pareto_front
from agent_tools.build_dse_tool import DseTool
from agent_tools.build_query_tool import HistoryQueryTool
from design_space_exploration.config import build_dse_config

# Get a logger instance
logger = logging.getLogger(__name__)

# Token accounting per agent
token_usage: Dict[str, Dict[str, int]] = defaultdict(lambda: {"prompt": 0, "completion": 0, "total": 0})


def _accumulate_token_usage(agent_name: str, models_usage: Any) -> None:
    """Accumulate token usage into global token_usage dict."""
    if not models_usage:
        return
    pt = getattr(models_usage, "prompt_tokens", None) or (models_usage.get("prompt_tokens") if isinstance(models_usage, dict) else None)
    ct = getattr(models_usage, "completion_tokens", None) or (models_usage.get("completion_tokens") if isinstance(models_usage, dict) else None)
    tt = getattr(models_usage, "total_tokens", None) or (models_usage.get("total_tokens") if isinstance(models_usage, dict) else None)
    if tt is None and pt is not None and ct is not None:
        tt = pt + ct
    if pt:
        token_usage[agent_name]["prompt"] += int(pt)
    if ct:
        token_usage[agent_name]["completion"] += int(ct)
    if tt:
        token_usage[agent_name]["total"] += int(tt)


def strip_thinking_content(text: str, start_tag: str = "<think>", end_tag: str = "</think>") -> str:
    """
    Removes content enclosed by specified thinking tags from a string.
    This is used to clean up agent outputs before passing them to the next agent,
    preventing the internal monologue from confusing subsequent tasks.

    Args:
        text: The input string, which may contain thinking blocks.
        start_tag: The starting tag for the thinking block (e.g., '<think>').
        end_tag: The ending tag for the thinking block (e.g., '</think>').

    Returns:
        The string with all thinking blocks removed.
    """
    if not isinstance(text, str):
        return text

    pattern = re.compile(re.escape(start_tag) + r'.*?' + re.escape(end_tag), re.DOTALL)
    return re.sub(pattern, '', text).strip()


def _pretty_print_lines(prefix: str, text: str):
    for line in text.strip().splitlines():
        logger.info(f"{prefix}{line}")


def print_agent_response(agent_name: str, response: TaskResult):
    """
    Gracefully parse and print a TaskResult using the configured logger.
    """
    logger.info(f"--- Task Result from {agent_name} ---")
    if not response:
        logger.info("[No response object received.]")
        logger.info("--- End of Task Result ---\n")
        return

    if error := getattr(response, "error", None):
        logger.info(f"[Task Error] {error}")

    messages = getattr(response, "messages", []) or []
    if not messages:
        logger.info("[No messages in TaskResult]")
    for i, msg in enumerate(messages, start=1):
        mtype = type(msg).__name__
        source = getattr(msg, "source", None) or getattr(msg, "name", None) or getattr(msg, "role", "Unknown")
        created_at = getattr(msg, "created_at", None)
        models_usage = getattr(msg, "models_usage", None)
        metadata = getattr(msg, "metadata", None)
        content = getattr(msg, "content", None)

        # Accumulate token usage by the message source (agent_name if unavailable)
        src_for_tokens = source or agent_name
        _accumulate_token_usage(src_for_tokens, models_usage)

        # Header for this message
        header_ts = f" @ {created_at.isoformat()}" if isinstance(created_at, datetime) else (f" @ {created_at}" if created_at else "")
        logger.info(f"\n[Message {i}] ({mtype}) - Source: {source}{header_ts}")

        # Models usage / token accounting
        if models_usage:
            pt = getattr(models_usage, "prompt_tokens", None) or (models_usage.get("prompt_tokens") if isinstance(models_usage, dict) else None)
            ct = getattr(models_usage, "completion_tokens", None) or (
                models_usage.get("completion_tokens") if isinstance(models_usage, dict) else None
            )
            tt = getattr(models_usage, "total_tokens", None) or (models_usage.get("total_tokens") if isinstance(models_usage, dict) else None)
            if not tt and pt is not None and ct is not None:
                tt = pt + ct
            logger.info(
                f"  - Model Usage: total={tt if tt is not None else 'N/A'} (prompt={pt if pt is not None else 'N/A'}, completion={ct if ct is not None else 'N/A'})"
            )
        else:
            logger.info("  - Model Usage: N/A")

        if metadata:
            try:
                meta_preview = json.dumps(metadata, default=str)
                logger.info(f"  - Metadata: {meta_preview}")
            except Exception:
                logger.info("  - Metadata: (unserializable)")

        # Content handling
        logger.info("  - Content:")
        if isinstance(content, str):
            _pretty_print_lines("    ", content)
        elif isinstance(content, (list, tuple)):
            for j, item in enumerate(content, start=1):
                itype = type(item).__name__
                logger.info(f"    - [{j}] {itype}:")
                for attr in ("name", "call_id", "id", "is_error"):
                    val = getattr(item, attr, None) or (item.get(attr) if isinstance(item, dict) else None)
                    if val is not None:
                        logger.info(f"       {attr}: {val}")
                args = (
                    getattr(item, "arguments", None) or getattr(item, "content", None) or (item.get("arguments") if isinstance(item, dict) else None)
                )
                if args is not None:
                    if isinstance(args, str):
                        try:
                            parsed = json.loads(args)
                            pretty = json.dumps(parsed, indent=8)
                            for line in pretty.splitlines():
                                logger.info(f"       {line}")
                        except Exception:
                            _pretty_print_lines("       ", args)
                    else:
                        try:
                            pretty = json.dumps(args, indent=8, default=str)
                            for line in pretty.splitlines():
                                logger.info(f"       {line}")
                        except Exception:
                            _pretty_print_lines("       ", str(args))
        elif isinstance(content, dict):
            try:
                pretty = json.dumps(content, indent=4, default=str)
                for line in pretty.splitlines():
                    logger.info(f"    {line}")
            except Exception:
                _pretty_print_lines("    ", str(content))
        else:
            _pretty_print_lines("    ", str(content))

    # Optional summary
    summary = getattr(response, "summary", None)
    if summary:
        logger.info("\n[Task Summary]")
        _pretty_print_lines("  ", str(summary))

    agent_tokens = token_usage.get(agent_name, {"prompt": 0, "completion": 0, "total": 0})
    logger.info(
        f"\n[Token Summary] Agent '{agent_name}': prompt={agent_tokens['prompt']}, completion={agent_tokens['completion']}, total={agent_tokens['total']}"
    )

    total_prompt = sum(v["prompt"] for v in token_usage.values())
    total_completion = sum(v["completion"] for v in token_usage.values())
    total_total = sum(v["total"] for v in token_usage.values())
    logger.info(f"[Token Summary - Global] prompt={total_prompt}, completion={total_completion}, total={total_total}")

    logger.info("\n--- End of Task Result ---\n")


def setup_logging():
    """Configures the root logger to output to both console and a file."""
    log_dir = os.path.join(_project_root, "iteration_data", "agent_logs")
    os.makedirs(log_dir, exist_ok=True)
    log_filename = f"agent_flow_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    log_filepath = os.path.join(log_dir, log_filename)

    # Create a formatter that outputs the message without any prefix
    formatter = logging.Formatter('%(message)s')

    # Configure file handler
    file_handler = logging.FileHandler(log_filepath, encoding='utf-8')
    file_handler.setFormatter(formatter)

    # Configure console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)

    # Get the root logger and configure it
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    # Clear existing handlers to avoid duplicate logs
    if root_logger.hasHandlers():
        root_logger.handlers.clear()
    root_logger.addHandler(file_handler)
    root_logger.addHandler(console_handler)

    logging.getLogger("autogen").setLevel(logging.WARNING)
    logging.getLogger("openai").setLevel(logging.WARNING)
    logging.getLogger("autogen_core.events").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    # You might need to add other library names if they are also noisy

    print(f"Logging agent interactions to: {log_filepath}")


def obtain_dse_result_file_path(response: TaskResult) -> str:
    """
    Extract the DSE result JSON file path from the agent's TaskResult.
    Handles cases where the tool is called multiple times (even if duplicated)
    and returns the first valid result.
    """
    if not response or not response.messages:
        raise ValueError("DSE TaskResult is empty or has no messages.")

    for msg in reversed(response.messages):
        if type(msg).__name__ == 'ToolCallSummaryMessage':
            content = getattr(msg, 'content', None)
            if content and isinstance(content, str):
                # Split by newline, filter out empty lines, and take the first path
                all_paths = [path.strip() for path in content.splitlines() if path.strip()]
                if all_paths:
                    first_path = all_paths[0]
                    if len(all_paths) > 1:
                        logger.warning(f"Multiple DSE result paths found. Using the first one: {first_path}")
                    return first_path

    raise ValueError("DSE result file path not found in TaskResult.")


def maybe_generate_final_pareto_plot(global_history_db_path: str, plot_config: Dict[str, Any]) -> str | None:
    """Generate a final Pareto-front figure from the persisted global history database."""
    if not plot_config.get("enabled", True):
        logger.info("[HistoryManager] Final Pareto plot generation disabled by config.")
        return None

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path_template = plot_config.get("output_path", "iteration_data/agent_logs/final_pareto_front_{timestamp}.png")
    output_path = output_path_template.format(timestamp=timestamp)
    if not os.path.isabs(output_path):
        output_path = os.path.join(_project_root, output_path)

    try:
        all_iterations = load_optimization_history(global_history_db_path)
        unique_iterations = uniquify_iterations(all_iterations, verbose=False)
        pareto_front = find_pareto_front(unique_iterations)
        if not pareto_front:
            logger.warning("[HistoryManager] Final Pareto plot skipped: no Pareto-optimal points found.")
            return None

        plot_pareto_front(
            unique_iterations,
            pareto_front,
            output_path=output_path,
            title="Agentic DSE: Global Pareto Front",
            show_plot=plot_config.get("show_plot", False),
            highlight_configs=["best_latency", "best_cost"],
        )
        logger.info(f"[HistoryManager] Final Pareto plot saved to: {output_path}")
        return output_path
    except Exception as exc:
        logger.warning(f"[HistoryManager] Failed to generate final Pareto plot: {exc}")
        return None


async def main():
    # --- Setup ---
    setup_logging()
    dse_config = build_dse_config()
    agentic_flow_config = dse_config["agentic_flow"]

    # Default global fallback provider/model (can be overridden per-agent below)
    default_provider = os.environ.get("DSE_MODEL_PROVIDER", agentic_flow_config["model_defaults"]["provider"])
    default_model = os.environ.get("DSE_MODEL_NAME", agentic_flow_config["model_defaults"]["model"])

    # Per-agent model configuration (provider, model)
    agent_model_config = {
        "orchestrator": (os.environ.get("ORCH_PROVIDER", default_provider), os.environ.get("ORCH_MODEL", default_model)),
        "arch_analyst": (os.environ.get("ANALYST_PROVIDER", default_provider), os.environ.get("ANALYST_MODEL", default_model)),
        "optimization_engineer": (os.environ.get("ENGINEER_PROVIDER", default_provider), os.environ.get("ENGINEER_MODEL", default_model)),
    }

    overall_design_space = deepcopy(dse_config["overall_design_space"])

    # --- History Management ---
    # Initialize the agent conversation history
    agent_conversation_history = []
    strategic_log = []
    log_dir = os.path.join(_project_root, agentic_flow_config["log_dir"])
    os.makedirs(log_dir, exist_ok=True)
    global_history_db_path = os.path.join(log_dir, f"dse_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
    conversation_log_path = os.path.join(log_dir, f"conversation_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
    logger.info(f"Global optimization history database will be saved to: {global_history_db_path}")
    logger.info(f"Agent conversation history will be saved to: {conversation_log_path}")

    # Define thresholds for the region of interest
    MAX_LATENCY_THRESHOLD = agentic_flow_config["history_thresholds"]["latency_max"]
    MAX_COST_THRESHOLD = agentic_flow_config["history_thresholds"]["cost_max"]

    # Provide initial sampling results
    iteration_json_file = os.path.join(_project_root, agentic_flow_config["initial_sampling"]["result_file_path"])
    if not os.path.exists(iteration_json_file):
        raise FileNotFoundError(f"Configured initial sampling file not found: {iteration_json_file}")

    # Construct the DSE tool instance
    dse_tool_instance = DseTool(overall_design_space, global_history_db_path)
    query_tool_instance = HistoryQueryTool(global_history_db_path)

    # Build multi-agent team
    multi_agent_team = init_agents(
        model_config=agent_model_config,
        dse_tool_instance=dse_tool_instance,
        query_tool_instance=query_tool_instance,
        seed=agentic_flow_config["seed"],
    )

    max_iterations = agentic_flow_config["max_iterations"]
    max_refinement_attempts = agentic_flow_config["max_refinement_attempts"]
    previous_refined_space = None  # Initialize context for refined space

    # --- Main DSE Loop ---
    for i in range(1, max_iterations + 1):
        logger.info(f"\n=== DSE Iteration {i} ===\n")
        is_initial_sampling = i == 1
        # --- Create a record for the current iteration ---
        current_iteration_record = {"iteration": i}

        # --- Update history and get Pareto fronts ---
        logger.info(f"[HistoryManager] Analyzing results from '{iteration_json_file}' and updating global database...")
        pareto_info = update_and_get_pareto_fronts(
            global_history_path=global_history_db_path,
            current_iteration_results_path=iteration_json_file,
            iteration_num=i,
            is_initial_sampling=is_initial_sampling,
            verbose=True,
            max_latency_threshold=MAX_LATENCY_THRESHOLD,
            max_cost_threshold=MAX_COST_THRESHOLD,
        )

        # --- Log the summary from the history manager ---
        summary = pareto_info['summary']
        logger.info(
            f"[HistoryManager] Analysis complete. Global Front Size: {summary['global_front_size']}. "
            f"Newly Added: {summary['num_newly_added_to_global']}. "
            f"Repetitive Points This Iteration: {summary['num_repetitive_points']}."
        )

        current_iteration_record["dse_summary"] = pareto_info["summary"]

        # --- Orchestrator: setting strategy ---
        logger.info("[Orchestrator] Setting strategic direction for the iteration...")
        orchestrator = multi_agent_team["orchestrator"]

        # Perform diversity analysis on the global Pareto front
        diversity_analysis = pareto_info.get("diversity_analysis", {})
        if "error" in diversity_analysis:
            logger.warning(f"Could not perform diversity analysis: {diversity_analysis['error']}")
        else:
            logger.info(
                f"[HistoryManager] Diversity analysis complete. Largest gap is in the '{diversity_analysis.get('largest_gap_region', 'N/A')}' region."
            )

        orchestrator_task_prompt = build_orchestrator_prompt(
            iteration_num=i,
            pareto_info=pareto_info,
            is_initial_sampling=is_initial_sampling,
            strategic_log=strategic_log,
            overall_design_space=overall_design_space,
            diversity_analysis=diversity_analysis,
            strategic_goal="Find the design with the best performance-cost trade-off.",
        )

        orchestrator_response = await orchestrator.run(task=orchestrator_task_prompt)

        print_agent_response(orchestrator.name, orchestrator_response)

        # --- Parse the structured directive from the orchestrator ---
        orchestrator_directive_json = {}
        try:
            # The response content should be a JSON string
            raw_content = orchestrator_response.messages[-1].content
            # Clean potential markdown code fences
            cleaned_content = re.sub(r"```json\n|\n```", "", raw_content).strip()
            orchestrator_directive_json = json.loads(cleaned_content)
            orchestrator_directive = orchestrator_directive_json.get("justification", "No justification provided.")
        except (json.JSONDecodeError, AttributeError, IndexError) as e:
            logger.error(f"Failed to parse JSON directive from Orchestrator: {e}. Using raw content as fallback.")
            orchestrator_directive = strip_thinking_content(orchestrator_response.messages[-1].content if orchestrator_response.messages else "")

        logger.info(f"[Orchestrator] Directive for Analyst: {orchestrator_directive}")
        current_iteration_record["orchestrator_directive_for_analyst"] = orchestrator_directive_json

        # --- Update the Strategic Log ---
        log_entry = {
            "iteration": i,
            "directive": orchestrator_directive_json,
            "outcome_summary": f"Added {pareto_info['summary']['num_newly_added_to_global']} new points to the global front. "
            f"Global front now has {pareto_info['summary']['global_front_size']} points. "
            f"({pareto_info['summary']['num_repetitive_points']} repetitive points found).",
        }
        strategic_log.append(log_entry)
        current_iteration_record["strategic_log_entry"] = log_entry

        # --- Architecture Analyst & Orchestrator Review Loop ---
        arch_analyst = multi_agent_team["arch_analyst"]
        for attempt in range(max_refinement_attempts):
            # --- Architecture Analyst: performing bottleneck analysis ---
            if attempt == 0:
                logger.info("[Orchestrator] Tasking Architecture Analyst with DSE results...")
                arch_analyst_task_prompt = build_analyst_task_prompt(
                    iteration_num=i,
                    dse_result_file_path=iteration_json_file,
                    orchestrator_directive=orchestrator_directive,
                    overall_design_space=overall_design_space,
                    pareto_info=pareto_info,
                    is_initial_sampling=is_initial_sampling,
                )
            else:
                # Refinement attempt after rejection
                logger.info(f"[Orchestrator] Tasking Architecture Analyst with refinement (Attempt {attempt + 1}/{max_refinement_attempts})...")
                arch_analyst_task_prompt = build_analyst_refinement_prompt(
                    iteration_num=i,
                    orchestrator_directive=orchestrator_directive,
                    rejected_suggestions=analyst_suggestions,
                    rejection_feedback=review_text,
                    dse_result_file_path=iteration_json_file,
                    overall_design_space=overall_design_space,
                    pareto_info=pareto_info,
                    is_initial_sampling=is_initial_sampling,
                )

            arch_analyst_response = await arch_analyst.run(task=arch_analyst_task_prompt)
            print_agent_response(arch_analyst.name, arch_analyst_response)
            analyst_suggestions = strip_thinking_content(arch_analyst_response.messages[-1].content)

            # --- Orchestrator: reviews analysis ---
            logger.info("[Orchestrator] Reviewing Analyst's suggestions...")

            orchestrator_review_prompt = build_orchestrator_review_prompt(
                iteration_num=i, analyst_suggestions=analyst_suggestions, orchestrator_directive=orchestrator_directive
            )

            review_response = await orchestrator.run(task=orchestrator_review_prompt)

            print_agent_response(orchestrator.name, review_response)
            review_text = strip_thinking_content(review_response.messages[-1].content)

            if review_text.lower().startswith("approved"):
                logger.info("[Orchestrator] Review result: Approved.")
                current_iteration_record["orchestrator_review_of_analyst"] = review_text
                current_iteration_record["analyst_summary"] = analyst_suggestions
                break  # Exit the refinement loop
            else:
                logger.warning(f"[Orchestrator] Review result: Rejected. Feedback: {review_text}")
                current_iteration_record[f"refinement_attempt_{attempt+1}"] = {
                    "analyst_suggestions": analyst_suggestions,
                    "orchestrator_feedback": review_text,
                }
                if attempt == max_refinement_attempts - 1:
                    logger.warning("Maximum refinement attempts reached. Proceeding with the last analysis, but it may be suboptimal.")
                    current_iteration_record["analyst_summary"] = analyst_suggestions  # Use last attempt
                    break  # Exit loop after final attempt

        # --- Optimization Engineer: updating design space and invoking DSE ---
        logger.info("[Orchestrator] Tasking Optimization Engineer with optimization suggestions...")

        dse_tool_instance._reset_state()

        optimization_engineer = multi_agent_team["optimization_engineer"]
        engineer_task_prompt = build_engineer_task_prompt(
            iteration_num=i,
            overall_design_space=overall_design_space,
            previous_refined_space=previous_refined_space,
            dse_result_file_path=iteration_json_file,
            analyst_suggestions=analyst_suggestions,
            is_initial_sampling=is_initial_sampling,
        )

        engineer_response = await optimization_engineer.run(task=engineer_task_prompt)

        print_agent_response(optimization_engineer.name, engineer_response)
        current_iteration_record["engineer_action"] = getattr(getattr(engineer_response, "messages", [{}])[-1], "content", "")

        # --- Process results for next loop ---
        iteration_json_file = obtain_dse_result_file_path(engineer_response)
        previous_refined_space = load_refined_space_from_results(iteration_json_file)
        current_iteration_record["refined_space_used"] = previous_refined_space

        logger.info(f"[Orchestrator] New DSE result file for next iteration: {iteration_json_file}\n")
        current_iteration_record["next_dse_results_file"] = iteration_json_file

        # --- End of Iteration ---
        agent_conversation_history.append(current_iteration_record)
        try:
            with open(conversation_log_path, 'w', encoding='utf-8') as f:
                json.dump(agent_conversation_history, f, indent=4)
        except Exception as e:
            logger.error(f"Failed to save conversation history log to {conversation_log_path}: {e}")

    # --- Finalization Step ---
    logger.info("\n=== Finalizing Global History ===")
    logger.info(f"[HistoryManager] Processing final DSE results from '{iteration_json_file}'...")
    final_pareto_info = update_and_get_pareto_fronts(
        global_history_path=global_history_db_path,
        current_iteration_results_path=iteration_json_file,
        iteration_num=max_iterations + 1,
        is_initial_sampling=False,  # This is never the initial sampling
        verbose=True,
        max_latency_threshold=MAX_LATENCY_THRESHOLD,
        max_cost_threshold=MAX_COST_THRESHOLD,
    )
    logger.info(
        f"[HistoryManager] Finalization complete. Global Front Size: {final_pareto_info['summary']['global_front_size']}. "
        f"Newly Added: {final_pareto_info['summary']['num_newly_added_to_global']}."
    )
    maybe_generate_final_pareto_plot(global_history_db_path, agentic_flow_config.get("final_plot", {}))
    logger.info("Agentic DSE process finished.")


if __name__ == "__main__":
    asyncio.run(main())

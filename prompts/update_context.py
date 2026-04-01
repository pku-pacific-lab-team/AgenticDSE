# -----------------------------------------------------------------------------
# Script:      update_context.py
# Description: Builds prompt context from current and historical DSE data.
# -----------------------------------------------------------------------------

from typing import Any, Dict, List

from dse_analysis.history import (
    load_design_space,
    load_optimization_history,
    uniquify_iterations,
    find_pareto_front,
)
from dse_analysis.visualization import extract_objectives
from prompts.system_prompts import (
    SYSTEM_ARCHITECTURE_PROMPT,
    PARAM_DESCRIPTIONS,
    ORCHESTRATOR_INITIAL_PROMPT_INTRO,
    ORCHESTRATOR_ITERATIVE_PROMPT_INTRO,
    ORCHESTRATOR_GUIDANCE_ACTION,
    ORCHESTRATOR_REVIEW_ACTION,
    ANALYST_INITIAL_ACTION,
    ANALYST_ITERATIVE_ACTION,
    ANALYST_REFINEMENT_ACTION,
    OPTIMIZATION_ENGINEER_ACTION,
)

# --- Section 1: Modular Prompt Building Blocks ---


def build_design_space_section(design_space: Dict[str, List[Any]], title: str, include_param_details: bool = False) -> str:
    """
    Builds a formatted string section for a given design space.

    Args:
        design_space: The design space dictionary.
        title: The markdown header title for this section (e.g., "Overall Design Space").
        include_param_details: If True, includes detailed descriptions for each parameter.

    Returns:
        A formatted string block.
    """
    lines = [f"### {title}"]
    for param, vals in design_space.items():
        try:
            uniq_vals = sorted(set(vals))
            repr_vals = f"[{', '.join(map(str, uniq_vals))}]"
        except TypeError:
            repr_vals = str(vals)  # Fallback for non-sortable types

        lines.append(f"- **{param}**: {repr_vals}")

        if include_param_details:
            param_info = PARAM_DESCRIPTIONS.get(param.lower(), {})
            if desc := param_info.get("description"):
                lines.append(f"  - *Description*: {desc}")
            if notes := param_info.get("notes"):
                lines.append(f"  - *Notes*: {notes}")
    lines.append("")
    return "\n".join(lines)


def build_dse_summary_section(json_file_path: str, max_points_displayed: int) -> str:
    """
    Builds a formatted string section summarizing the DSE results from a file.
    This function encapsulates the preprocessing logic.

    Args:
        json_file_path: Path to the DSE results file.
        max_points_displayed: Maximum number of Pareto points to display in detail.

    Returns:
        A formatted string block with Pareto analysis and simulation stats.
    """
    iterations = load_optimization_history(json_file_path)
    if not iterations:
        return "### Iteration DSE Results Summary\n\nNo valid iterations found in the results file.\n"

    unique_iterations = uniquify_iterations(iterations)
    pareto_front = find_pareto_front(unique_iterations)
    all_latencies, all_costs = extract_objectives(unique_iterations)

    lines = ["### This Iteration's Results"]
    lines.append(f"- **Total Unique Configurations Evaluated**: {len(unique_iterations)}")
    lines.append(f"- **Pareto-Optimal Configurations Found (Locally)**: {len(pareto_front)}")
    if all_latencies and all_costs:
        lines.append(f"- **Objective Ranges (All Points in this Iteration)**:")
        lines.append(f"  - Latency: {min(all_latencies):.0f} - {max(all_latencies):.0f} cycles")
        lines.append(f"  - Cost: ${min(all_costs):.2f} - ${max(all_costs):.2f}")
    lines.append("")

    if not pareto_front:
        lines.append("No Pareto-optimal points were identified in this run.")
        return "\n".join(lines)

    lines.append(
        f"#### Analysis of Local Pareto-Optimal Configurations ({len(pareto_front) if len(pareto_front) < max_points_displayed else f'showing first {max_points_displayed}'})"
    )
    # TODO: Use k-means clustering instead of just truncating the list
    for i, design_point in enumerate(pareto_front, 1):
        if i > max_points_displayed:
            break
        lines.append(f"\n**Pareto Point {i}**")
        lines.extend(format_single_design_point(design_point))

    return "\n".join(lines)


def format_single_design_point(design_point_data: Dict[str, Any]) -> List[str]:
    """
    Helper to format the details of a single design point for inclusion in a prompt.
    This function now incorporates the logic from the old `add_design_config` and `add_sim_stats`.
    """
    lines = []
    dse_config = design_point_data.get('dse_config', {})
    arch_config = design_point_data.get('architecture_config', {})
    model_config = design_point_data.get('model_config', {})
    sim_results = design_point_data.get('simulation_results', {})
    cost_results = design_point_data.get('cost_results', {})
    objectives = design_point_data.get('objectives', [0, 0])
    para_config = design_point_data.get('parallelism_config', {})

    # --- Objectives ---
    lines.append(f"- **Objectives**: Latency = {objectives[0]:.0f} cycles, Cost = ${objectives[1]:.2f}")

    # --- DSE Configuration ---
    config_str = ", ".join(f"{k}={v}" for k, v in dse_config.items())
    lines.append(f"- **DSE Configuration**: {config_str}")

    # --- Key Architectural Details ---
    lines.append("- **Key Architectural Specs**:")
    lines.append(f"  - Chiplet Peak Compute: {arch_config.get('comp_power_TFLOPS', 'N/A')} TFLOPS")
    lines.append(f"  - DRAM Capacity per Chiplet: {arch_config.get('mem_cap_GB', 'N/A')} GB")
    lines.append(f"  - DRAM Bandwidth per Chiplet: {arch_config.get('mem_bw_GBps', 'N/A')} GB/s")

    # --- Key Model Inference Config ---
    lines.append("- **Model Inference Configuration**:")
    lines.append(
        f"  - Batch Size: {model_config.get('batch_size', 1) * para_config.get('pp', 1)}"
    )  # Might be unintuitive, this is due to arch simulation optimization, no need to fix
    lines.append(f"  - Batch Size per Pipeline Stage: {model_config.get('batch_size', 'N/A')}")
    lines.append(f"  - Parallelism (TPxPPxDP): {para_config.get('tp', 'N/A')}x{para_config.get('pp', 'N/A')}x{para_config.get('dp', 'N/A')}")

    # --- Key Simulation & Performance Stats ---
    roofline = sim_results.get('roofline_summary', {})
    scalesim = sim_results.get('scalesim_summary', {})

    bw_limited_ratio = roofline.get('bandwidth_limited_ops_ratio', 0) * 100
    comp_limited_ratio = roofline.get('compute_limited_ops_ratio', 0) * 100
    overall_util = scalesim.get('weighted_avg_overall_utilization', 0)
    compute_util = scalesim.get('weighted_avg_compute_utilization', 0)
    mapping_eff = scalesim.get('weighted_avg_mapping_efficiency', 0)

    lines.append("- **Simulation Statistics**:")
    lines.append(f"  - Total Cycles: {sim_results.get('total_cycles', 'N/A')}")
    lines.append(f"  - Compute Cycles: {sim_results.get('total_gpu_comp', 'N/A')} (including overlap with communication cycles)")
    lines.append(f"  - Communication Cycles: {sim_results.get('total_gpu_coll_comm', 'N/A')} (including overlap with compute cycles)")
    lines.append("- **Chiplet Statistics**:")
    lines.append(f"  - Bandwidth-Limited Ops: {bw_limited_ratio:.2f}%")
    lines.append(f"  - Compute-Limited Ops: {comp_limited_ratio:.2f}%")
    lines.append("- **Compute Core Analysis**:")
    lines.append(f"  - Compute Core Utilization: {overall_util:.2f}%")
    lines.append(f"  - Systolic Array Utilization: {compute_util:.2f}%")
    lines.append(f"  - Systolic Array Mapping Efficiency: {mapping_eff:.2f}%")

    # --- Key Cost Stats ---
    lines.append("- **Cost Breakdown**:")
    if cost_results:
        total_cost = cost_results.get('total_cost', 0)
        logic_cost = cost_results.get('logic_cost', 0)
        dram_cost = cost_results.get('dram_cost_total', 0)

        compute_area = cost_results.get('compute_area', 0)
        sram_area = cost_results.get('sram_area', 0)
        chiplet_area = cost_results.get('chiplet_area', 1)  # This is the total area of one chiplet

        logic_cost_pct = (logic_cost / total_cost) * 100 if total_cost > 0 else 0
        dram_cost_pct = (dram_cost / total_cost) * 100 if total_cost > 0 else 0
        compute_area_pct = (compute_area / chiplet_area) * 100 if chiplet_area > 0 else 0
        sram_area_pct = (sram_area / chiplet_area) * 100 if chiplet_area > 0 else 0

        lines.append(f"  - Manufactured Logic Cost: ${logic_cost:.2f} ({logic_cost_pct:.1f}%)")
        lines.append(f"  - Purchased DRAM Cost: ${dram_cost:.2f} ({dram_cost_pct:.1f}%)")
        lines.append(f"  - Chiplet Area Split: {compute_area_pct:.1f}% Compute vs. {sram_area_pct:.1f}% SRAM")
    else:
        lines.append("  - *Cost data not available.*")

    return lines


def build_global_pareto_section(global_pareto_front: List[Dict[str, Any]], all_points: List[Dict[str, Any]]) -> str:
    """
    Builds a formatted string section summarizing the Global Pareto Front.
    Uses strategic sampling to show a representative set of the most important points.
    """
    if not global_pareto_front:
        return ""

    lines = ["### Reference: Best-Known Designs (Global Pareto Front)"]
    lines.append(
        "This is a summary of the best-known trade-off points discovered across all past iterations, highlighting the extremities and key trade-off points."
    )

    if len(global_pareto_front) <= 10:
        # If the front is small, just show all of them.
        selected_points = global_pareto_front
        point_labels = {tuple(sorted(p['dse_config'].items())): f"Global Pareto Point {i+1}" for i, p in enumerate(global_pareto_front)}
    else:
        # --- Enhanced Strategic Sampling Logic ---
        # 1. Sort the global front by performance (latency)
        global_pareto_front.sort(key=lambda p: p['objectives'][0])

        # 2. Define the number of points to sample
        num_points_to_sample = 10
        indices_to_sample = set()

        # 3. Always include the best performance and best cost points
        indices_to_sample.add(0)  # Best performance
        best_cost_idx = min(range(len(global_pareto_front)), key=lambda i: global_pareto_front[i]['objectives'][1])
        indices_to_sample.add(best_cost_idx)

        # 4. Sample intermediate trade-off points
        num_interior_points = num_points_to_sample - 2
        if num_interior_points > 0:
            for i in range(1, num_interior_points + 1):
                interior_idx = int(len(global_pareto_front) * i / (num_interior_points + 1))
                indices_to_sample.add(interior_idx)

        # 5. Get the unique, sorted list of points to display
        sorted_indices = sorted(list(indices_to_sample))
        selected_points = [global_pareto_front[i] for i in sorted_indices]

        # 6. Create descriptive labels
        point_labels = {}
        for i, point in zip(sorted_indices, selected_points):
            key = tuple(sorted(point['dse_config'].items()))
            if i == 0:
                point_labels[key] = "Best Performance Point"
            elif i == best_cost_idx:
                point_labels[key] = "Best Cost Point"
            else:
                point_labels[key] = "Intermediate Trade-off Point"

    for point in selected_points:
        label = point_labels.get(tuple(sorted(point['dse_config'].items())), "Global Pareto Point")
        lines.append(f"\n**{label}**")
        lines.extend(format_single_design_point(point))

    lines.append(f"\n*Note: The full global Pareto front contains {len(global_pareto_front)} points. You can query for more details.*")
    lines.append("")
    return "\n".join(lines)


def build_parameter_trend_section(trend_analysis: Dict[str, Any], overall_design_space: Dict[str, List[Any]]) -> str:
    """
    Builds a formatted string section for the parameter trend analysis on the Pareto Front.
    Presents analysis for three distinct groups: Pareto, Global Best Perf, and Global Best Cost.

    Args:
        trend_analysis: The analysis dict from `get_parameter_trend_analysis`.
        overall_design_space: The overall design space to determine the number of candidates.

    Returns:
        A formatted string block.
    """
    if not trend_analysis:
        return ""

    def _get_significance_threshold(param_name: str) -> float:
        """
        Returns a dynamic significance threshold.
        A parameter with fewer options requires a stronger trend to be considered significant.
        """
        num_candidates = len(overall_design_space.get(param_name, []))
        if num_candidates <= 2:
            return 0.75
        if num_candidates <= 4:
            return 0.50
        if num_candidates <= 8:
            return 0.40
        return 0.30

    def _format_subset_analysis(title: str, subset_data: Dict[str, Any]) -> List[str]:
        count = subset_data.get("count", 0)
        if count == 0:
            return []

        lines = [f"#### {title} ({count} points analyzed)"]
        trends = subset_data.get("param_trends", {})
        if not trends:
            lines.append("- *Not enough data for trend analysis.*")
            return lines

        significant_trends = []
        for param, trend_info in trends.items():
            freq_str = trend_info.get('frequency', '0%')
            try:
                freq_val = float(freq_str.strip('%')) / 100.0
            except ValueError:
                continue

            threshold = _get_significance_threshold(param)
            if freq_val >= threshold:
                value = trend_info['most_common_value']
                significant_trends.append(f"- **{param} = {value}** (appears in {freq_str} of these points)")

        if significant_trends:
            lines.extend(significant_trends)
        else:
            lines.append("- *No single parameter trend was strong enough to be considered significant in this group.*")
        return lines

    lines = ["### Parameter Trend Analysis"]
    lines.append("This analysis reveals which parameter values are most common in different groups of top-performing designs.")
    lines.append("")

    lines.extend(_format_subset_analysis("Trends on the Pareto Front (Balanced Solutions)", trend_analysis.get("all_pareto_points", {})))
    lines.append("")
    lines.extend(_format_subset_analysis("Trends for Global Best Performance (Lowest Latency)", trend_analysis.get("global_best_performance", {})))
    lines.append("")
    lines.extend(_format_subset_analysis("Trends for Global Best Cost-Efficiency (Lowest Cost)", trend_analysis.get("global_best_cost", {})))
    lines.append("")

    return "\n".join(lines)


def build_strategic_log_section(strategic_log: List[Dict[str, Any]]) -> str:
    """Builds a formatted string section for the strategic log."""
    if not strategic_log:
        return ""

    lines = ["### Strategic Log: Summary of Past Iterations"]
    for entry in strategic_log:
        directive = entry.get("directive", {})
        strategy = directive.get("strategy", "N/A").upper()
        focus = directive.get("focus", "N/A")
        justification = directive.get("justification", "No directive recorded.")

        lines.append(f"- **Iteration {entry['iteration']} Directive**: Strategy=`{strategy}`, Focus=`{focus}`")
        lines.append(f"  - **Justification**: {justification}")
        lines.append(f"  - **Outcome**: {entry['outcome_summary']}")
    lines.append("")
    return "\n".join(lines)


def build_pareto_analysis_section(pareto_info: Dict[str, Any]) -> str:
    """
    Builds a formatted string section summarizing the Pareto front analysis.

    Args:
        pareto_info: The dictionary returned by `update_and_get_pareto_fronts`.

    Returns:
        A formatted string block for the agent's context.
    """
    summary = pareto_info.get("summary", {})
    newly_added = pareto_info.get("newly_added_to_global_front", [])

    lines = ["### Pareto Front Analysis"]
    lines.append(f"- **Global Pareto Front Size**: {summary.get('global_front_size', 0)} points")
    lines.append(f"- **Local Pareto Front Size (this iteration)**: {summary.get('local_front_size', 0)} points")
    lines.append(f"- **New Points Added to Global Front**: {summary.get('num_newly_added_to_global', 0)} points")
    lines.append("")

    if not newly_added:
        lines.append("No new optimal design points were discovered in this iteration. The global Pareto front remains unchanged.")
        return "\n".join(lines)

    lines.append(f"#### Details of Newly Discovered Optimal Points ({len(newly_added)})")
    for i, design_point in enumerate(newly_added, 1):
        lines.append(f"\n**New Optimal Point {i}**")
        lines.extend(format_single_design_point(design_point))

    return "\n".join(lines)


def build_pareto_diversity_section(diversity_analysis: Dict[str, Any]) -> str:
    """
    Builds a formatted string section for the Pareto front diversity analysis.
    """
    if not diversity_analysis or "error" in diversity_analysis:
        return ""

    lines = ["### Pareto Front Diversity Analysis"]

    ratio = diversity_analysis.get("gap_to_average_ratio", 0)

    if ratio > 2.0:
        observation = (
            f"The largest gap between points on the front is **{ratio:.1f} times larger than the average gap**. "
            "This suggests a potentially underexplored region in the trade-off space."
        )
    elif ratio > 1.5:
        observation = (
            f"The largest gap is **{ratio:.1f} times larger than the average**. " "This indicates a moderate imbalance in the front's distribution."
        )
    else:
        observation = "The Pareto front appears to be relatively evenly distributed, with no single gap being significantly larger than others."

    lines.append(f"- **Observation**: {observation}")
    lines.append(f"- **Location of Largest Gap**: {diversity_analysis.get('max_gap_summary', 'N/A')}")
    lines.append("")
    return "\n".join(lines)


# --- Section 2: High-Level Prompt Assembler Functions ---


def build_orchestrator_prompt(
    iteration_num: int,
    pareto_info: Dict[str, Any],
    is_initial_sampling: bool,
    strategic_log: List[Dict[str, Any]],
    overall_design_space: Dict[str, List[Any]],
    diversity_analysis: Dict[str, Any],
    strategic_goal: str = "Find the design with the best balance of performance (latency) and cost.",
) -> str:
    """
    Builds the prompt for the Orchestrator to set the strategic direction for the iteration.

    Args:
        iteration_num: The current DSE iteration number.
        pareto_info: The dictionary containing Pareto front analysis.
        is_initial_sampling: Flag indicating if this is the first analysis after initial sampling.
        strategic_goal: The overarching, long-term goal of the DSE process.

    Returns:
        The fully assembled prompt string for the Orchestrator.
    """
    intro = ORCHESTRATOR_INITIAL_PROMPT_INTRO if is_initial_sampling else ORCHESTRATOR_ITERATIVE_PROMPT_INTRO.format(iteration_num=iteration_num - 1)

    prompt_parts = [
        f"## Orchestrator Task for Iteration {iteration_num}: Set Exploration Strategy",
        f"### Strategic Context",
        f"- **Overarching Goal:** {strategic_goal}",
        f"- **Current Situation:** {intro.strip()}",
        "",
        build_strategic_log_section(strategic_log),
        build_pareto_analysis_section(pareto_info),
        "",
        build_pareto_diversity_section(diversity_analysis),
        build_parameter_trend_section(pareto_info.get("parameter_trend_analysis", {}), overall_design_space),
        ORCHESTRATOR_GUIDANCE_ACTION.strip(),
    ]
    return "\n".join(prompt_parts)


def build_orchestrator_review_prompt(iteration_num: int, analyst_suggestions: str, orchestrator_directive: str) -> str:
    """
    Builds the prompt for the Orchestrator to review the Analyst's work.

    Args:
        iteration_num: The current DSE iteration number.
        analyst_suggestions: The text output from the Architecture Analyst.
        orchestrator_directive: The original directive given to the analyst.

    Returns:
        The fully assembled prompt string for the Orchestrator's review task.
    """
    prompt_parts = [
        f"## Orchestrator Task for Iteration {iteration_num}: Review Analyst's Work",
        "### Strategic Context",
        "Your approval is required before the Optimization Engineer can proceed. You must ensure the Analyst's technical suggestions align with your strategic directive.",
        "",
        "### Input Data",
        "**1. Your Original Directive to the Analyst:**",
        "---",
        orchestrator_directive.strip(),
        "---",
        "",
        "**2. The Analyst's Response:**",
        "---",
        analyst_suggestions.strip(),
        "---",
        "",
        ORCHESTRATOR_REVIEW_ACTION.strip(),
    ]
    return "\n".join(prompt_parts)


def build_analyst_task_prompt(
    iteration_num: int,
    dse_result_file_path: str,
    orchestrator_directive: str,
    overall_design_space: Dict[str, List[Any]],
    pareto_info: Dict[str, Any],
    is_initial_sampling: bool,
) -> str:
    """
    Builds the complete task prompt for the Architecture Analyst.

    Args:
        iteration_num: The current DSE iteration number.
        dse_result_file_path: Path to the latest DSE results file.
        orchestrator_directive: A high-level goal for the agent to consider from the Orchestrator.
        pareto_info: A dictionary containing Pareto front information for context.
        is_initial_sampling: Flag indicating if this is the first analysis.

    Returns:
        The fully assembled prompt string.
    """
    # Tailor the action item based on the context
    action_item = ANALYST_INITIAL_ACTION if is_initial_sampling else ANALYST_ITERATIVE_ACTION

    global_pareto_front = pareto_info.get("global_pareto_front")
    all_points = pareto_info.get("all_iterations")

    prompt_parts = [
        f"## Architecture Analysis Task for Iteration {iteration_num}",
        "### Strategic Context",
        f"**Orchestrator's Directive:** {orchestrator_directive}",
        "",
        SYSTEM_ARCHITECTURE_PROMPT.strip(),
        "",
        build_design_space_section(overall_design_space, "Overall Design Space Boundaries", include_param_details=True),
    ]

    if not is_initial_sampling:
        last_run_design_space = load_design_space(dse_result_file_path)
        prompt_parts.append(build_design_space_section(last_run_design_space, "Previous Iteration's Design Space"))
        prompt_parts.append(build_global_pareto_section(global_pareto_front, all_points))

    # Add the summary of the current iteration's results
    prompt_parts.append(build_dse_summary_section(dse_result_file_path, max_points_displayed=10))
    prompt_parts.append("")

    prompt_parts.append(action_item.strip())

    return "\n".join(prompt_parts)


def build_analyst_refinement_prompt(
    iteration_num: int,
    orchestrator_directive: str,
    rejected_suggestions: str,
    rejection_feedback: str,
    dse_result_file_path: str,
    overall_design_space: Dict[str, Any],
    pareto_info: Dict[str, List[Any]],
    is_initial_sampling: bool,
) -> str:
    """
    Builds a prompt for the Analyst to refine its rejected work.
    """
    global_pareto_front = pareto_info.get("global_pareto_front")
    all_points = pareto_info.get("all_iterations")

    prompt_parts = [
        f"## Architecture Analysis Task for Iteration {iteration_num} (Refinement Round)",
        "### Strategic Context",
        "Your previous analysis was **rejected**. You must revise it based on the feedback below.",
        "",
        f"**Original Orchestrator's Directive:** {orchestrator_directive}",
        "",
        "**Your Rejected Suggestions:**",
        "---",
        rejected_suggestions.strip(),
        "---",
        "",
        "**Orchestrator's Rejection Feedback:**",
        "---",
        rejection_feedback.strip(),
        "---",
        "",
        "### Reference Data (Unchanged)",
        SYSTEM_ARCHITECTURE_PROMPT.strip(),
        "",
        build_design_space_section(overall_design_space, "Overall Design Space Boundaries", include_param_details=True),
    ]

    if not is_initial_sampling:
        last_run_design_space = load_design_space(dse_result_file_path)
        prompt_parts.append(build_design_space_section(last_run_design_space, "Previous Iteration's Design Space"))
        prompt_parts.append(build_global_pareto_section(global_pareto_front, all_points=all_points))

    prompt_parts.append(build_dse_summary_section(dse_result_file_path, max_points_displayed=10))
    prompt_parts.append("")
    prompt_parts.append(ANALYST_REFINEMENT_ACTION.strip())

    return "\n".join(prompt_parts)


def build_engineer_task_prompt(
    iteration_num: int,
    analyst_suggestions: str,
    dse_result_file_path: str,
    overall_design_space: Dict[str, List[Any]],
    previous_refined_space: Dict[str, Any],
    is_initial_sampling: bool,
) -> str:
    """
    Builds the complete task prompt for the Optimization Engineer.

    Args:
        iteration_num: The upcoming DSE iteration number.
        analyst_suggestions: The text output from the Architecture Analyst.
        dse_result_file_path: Path to the latest DSE results file.
        overall_design_space: The overall design space boundaries.
        is_initial_sampling: Flag indicating if this is the first analysis.

    Returns:
        The fully assembled prompt string.
    """
    prompt_parts = [
        f"## Optimization Engineer Task for Iteration {iteration_num}",
        "### Strategic Context",
        "Your goal is to translate the analyst's free-form suggestions into a concrete tool call to launch the next design space exploration.",
        "",
        "### Input Data",
        "**1. Analyst's Recommendations:**",
        "---",
        analyst_suggestions.strip(),
        "---",
        "",
        build_design_space_section(overall_design_space, "2. Reference: Overall Design Space Boundaries"),
    ]

    # Add the previously used refined space as context, if it exists.
    if not is_initial_sampling and previous_refined_space:
        prompt_parts.append(build_design_space_section(previous_refined_space, "3. Reference: Previous Iteration's Refined Design Space"))

    prompt_parts.extend(
        [
            "",
            OPTIMIZATION_ENGINEER_ACTION.strip(),
        ]
    )

    return "\n".join(filter(None, prompt_parts))

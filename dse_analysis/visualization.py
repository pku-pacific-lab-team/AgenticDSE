# -----------------------------------------------------------------------------
# Script:      visualization.py
# Description: Plots DSE results and Pareto-front visualizations.
# -----------------------------------------------------------------------------

import os
import matplotlib.pyplot as plt
import numpy as np
from typing import List, Dict, Any, Tuple, Optional
from datetime import datetime

_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def extract_objectives(iterations: List[Dict[str, Any]]) -> Tuple[List[float], List[float]]:
    """
    Extract objective values from iterations.

    Args:
        iterations: List of iteration dictionaries

    Returns:
        Tuple of (latencies, costs) lists
    """
    latencies = []
    costs = []

    for iteration in iterations:
        objectives = iteration.get("objectives")
        if objectives:
            if isinstance(objectives, dict):
                obj1 = objectives.get("cycles_per_token")
                obj2 = objectives.get("total_cost_usd")
                if obj1 is not None and obj2 is not None:
                    latencies.append(float(obj1))
                    costs.append(float(obj2))
            elif isinstance(objectives, list) and len(objectives) >= 2:
                latencies.append(float(objectives[0]))
                costs.append(float(objectives[1]))

    return latencies, costs


def get_pareto_summary_for_plot(pareto_front: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Generate a summary of the Pareto front for plotting purposes.

    Args:
        pareto_front: List of Pareto optimal iterations

    Returns:
        Dictionary with summary statistics
    """
    if not pareto_front:
        return {}

    latencies, costs = extract_objectives(pareto_front)

    if not latencies:
        return {}

    return {
        "best_latency_config": pareto_front[latencies.index(min(latencies))].get("dse_config"),
        "best_cost_config": pareto_front[costs.index(min(costs))].get("dse_config"),
        "best_latency_idx": latencies.index(min(latencies)),
        "best_cost_idx": costs.index(min(costs)),
    }


def plot_pareto_front(
    all_iterations: List[Dict[str, Any]],
    pareto_front: List[Dict[str, Any]],
    output_path: Optional[str] = None,
    title: str = "Design Space Exploration: Pareto Front",
    show_plot: bool = True,
    figsize: Tuple[int, int] = (12, 8),
    highlight_configs: Optional[List[str]] = None,
) -> plt.Figure:
    """
    Plot Pareto front with all design points.

    Args:
        all_iterations: All design iterations
        pareto_front: Pareto optimal solutions
        output_path: Path to save the plot (optional)
        title: Plot title
        show_plot: Whether to display the plot
        figsize: Figure size (width, height)
        highlight_configs: List of config keys to highlight (e.g., ["best_latency", "best_cost"])

    Returns:
        matplotlib Figure object
    """
    # Extract objectives
    all_latencies, all_costs = extract_objectives(all_iterations)
    pareto_latencies, pareto_costs = extract_objectives(pareto_front)

    if not all_latencies or not pareto_latencies:
        print("Warning: No valid data points to plot")
        return None

    # Create figure
    fig, ax = plt.subplots(figsize=figsize)

    # Plot all design points
    ax.scatter(all_latencies, all_costs, c='lightblue', s=100, alpha=0.6, edgecolors='steelblue', linewidths=1.5, label='All Design Points', zorder=2)

    # Plot Pareto front points
    ax.scatter(
        pareto_latencies, pareto_costs, c='red', s=150, alpha=0.8, edgecolors='darkred', linewidths=2, marker='D', label='Pareto Front', zorder=3
    )

    # Connect Pareto front points
    if len(pareto_latencies) > 1:
        sorted_indices = np.argsort(pareto_latencies)
        sorted_latencies = [pareto_latencies[i] for i in sorted_indices]
        sorted_costs = [pareto_costs[i] for i in sorted_indices]

        ax.plot(sorted_latencies, sorted_costs, 'r--', linewidth=2, alpha=0.5, zorder=1)

    # Highlight specific configurations if requested
    if highlight_configs:
        summary = get_pareto_summary_for_plot(pareto_front)

        if "best_latency" in highlight_configs and summary.get("best_latency_config"):
            best_lat_idx = summary["best_latency_idx"]
            ax.scatter(
                pareto_latencies[best_lat_idx],
                pareto_costs[best_lat_idx],
                c='green',
                s=300,
                alpha=0.7,
                marker='*',
                edgecolors='darkgreen',
                linewidths=2,
                label='Best Latency',
                zorder=4,
            )
            ax.annotate(
                'Best Latency',
                xy=(pareto_latencies[best_lat_idx], pareto_costs[best_lat_idx]),
                xytext=(10, 10),
                textcoords='offset points',
                fontsize=10,
                color='darkgreen',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='lightgreen', alpha=0.7),
                arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0', color='darkgreen'),
            )

        if "best_cost" in highlight_configs and summary.get("best_cost_config"):
            best_cost_idx = summary["best_cost_idx"]
            ax.scatter(
                pareto_latencies[best_cost_idx],
                pareto_costs[best_cost_idx],
                c='orange',
                s=300,
                alpha=0.7,
                marker='*',
                edgecolors='darkorange',
                linewidths=2,
                label='Best Cost',
                zorder=4,
            )
            ax.annotate(
                'Best Cost',
                xy=(pareto_latencies[best_cost_idx], pareto_costs[best_cost_idx]),
                xytext=(10, -20),
                textcoords='offset points',
                fontsize=10,
                color='darkorange',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', alpha=0.7),
                arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0', color='darkorange'),
            )

    # Labels and title
    ax.set_xlabel('Latency (cycles/token)', fontsize=14, fontweight='bold')
    ax.set_ylabel('Cost (USD)', fontsize=14, fontweight='bold')
    ax.set_title(title, fontsize=16, fontweight='bold', pad=20)

    # Grid
    ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)

    # Legend
    ax.legend(loc='best', fontsize=11, framealpha=0.9)

    # Add statistics text box
    stats_text = (
        f"Total Designs: {len(all_iterations)}\n"
        f"Pareto Optimal: {len(pareto_front)}\n"
        f"Latency Range: {min(all_latencies):.0f} - {max(all_latencies):.0f}\n"
        f"Cost Range: ${min(all_costs):.2f} - ${max(all_costs):.2f}"
    )
    ax.text(
        0.02,
        0.98,
        stats_text,
        transform=ax.transAxes,
        fontsize=10,
        verticalalignment='top',
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
    )

    # Tight layout
    plt.tight_layout()

    # Save if output path provided
    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to: {output_path}")

    # Show plot
    if show_plot:
        plt.show()

    return fig


def plot_design_space_heatmap(
    iterations: List[Dict[str, Any]],
    param_x: str,
    param_y: str,
    output_path: Optional[str] = None,
    title: Optional[str] = None,
    show_plot: bool = True,
    figsize: Tuple[int, int] = (12, 8),
    objective: str = "latency",
) -> plt.Figure:
    """
    Create a heatmap showing objective values across two design parameters.

    Args:
        iterations: List of iteration dictionaries
        param_x: Parameter name for x-axis
        param_y: Parameter name for y-axis
        output_path: Path to save the plot
        title: Plot title
        show_plot: Whether to display the plot
        figsize: Figure size
        objective: Which objective to plot ("latency" or "cost")

    Returns:
        matplotlib Figure object
    """
    # Extract data
    x_values = []
    y_values = []
    z_values = []

    for iteration in iterations:
        dse_config = iteration.get("dse_config", {})
        objectives = iteration.get("objectives")

        if param_x not in dse_config or param_y not in dse_config:
            continue

        x_val = dse_config[param_x]
        y_val = dse_config[param_y]

        if objectives:
            if isinstance(objectives, dict):
                z_val = objectives.get("cycles_per_token" if objective == "latency" else "total_cost_usd")
            elif isinstance(objectives, list) and len(objectives) >= 2:
                z_val = objectives[0] if objective == "latency" else objectives[1]
            else:
                continue

            if z_val is not None:
                x_values.append(x_val)
                y_values.append(y_val)
                z_values.append(float(z_val))

    if not x_values:
        print(f"Warning: No valid data for {param_x} vs {param_y}")
        return None

    # Create pivot table
    unique_x = sorted(set(x_values))
    unique_y = sorted(set(y_values))

    # Initialize matrix with NaN
    z_matrix = np.full((len(unique_y), len(unique_x)), np.nan)

    for x_val, y_val, z_val in zip(x_values, y_values, z_values):
        x_idx = unique_x.index(x_val)
        y_idx = unique_y.index(y_val)
        z_matrix[y_idx, x_idx] = z_val

    # Create figure
    fig, ax = plt.subplots(figsize=figsize)

    # Create heatmap
    im = ax.imshow(z_matrix, cmap='YlOrRd', aspect='auto', origin='lower')

    # Set ticks
    ax.set_xticks(np.arange(len(unique_x)))
    ax.set_yticks(np.arange(len(unique_y)))
    ax.set_xticklabels(unique_x)
    ax.set_yticklabels(unique_y)

    # Rotate x labels
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    # Add colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Latency (cycles/token)' if objective == "latency" else 'Cost (USD)', rotation=270, labelpad=20, fontsize=12)

    # Add value annotations
    for i in range(len(unique_y)):
        for j in range(len(unique_x)):
            if not np.isnan(z_matrix[i, j]):
                text = ax.text(j, i, f'{z_matrix[i, j]:.0f}', ha="center", va="center", color="black", fontsize=8)

    # Labels and title
    ax.set_xlabel(param_x, fontsize=14, fontweight='bold')
    ax.set_ylabel(param_y, fontsize=14, fontweight='bold')

    if title is None:
        title = f"Design Space: {param_x} vs {param_y} ({'Latency' if objective == 'latency' else 'Cost'})"
    ax.set_title(title, fontsize=16, fontweight='bold', pad=20)

    plt.tight_layout()

    # Save if output path provided
    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Heatmap saved to: {output_path}")

    # Show plot
    if show_plot:
        plt.show()

    return fig


def plot_objective_tradeoff(
    pareto_front: List[Dict[str, Any]],
    output_path: Optional[str] = None,
    title: str = "Pareto Front: Latency vs Cost Tradeoff",
    show_plot: bool = True,
    figsize: Tuple[int, int] = (10, 6),
) -> plt.Figure:
    """
    Plot the Pareto front with normalized objectives to show tradeoff.

    Args:
        pareto_front: Pareto optimal solutions
        output_path: Path to save the plot
        title: Plot title
        show_plot: Whether to display the plot
        figsize: Figure size

    Returns:
        matplotlib Figure object
    """
    latencies, costs = extract_objectives(pareto_front)

    if not latencies:
        print("Warning: No valid Pareto front data to plot")
        return None

    # Normalize objectives to [0, 1]
    lat_min, lat_max = min(latencies), max(latencies)
    cost_min, cost_max = min(costs), max(costs)

    norm_latencies = [(lat - lat_min) / (lat_max - lat_min) if lat_max > lat_min else 0 for lat in latencies]
    norm_costs = [(cost - cost_min) / (cost_max - cost_min) if cost_max > cost_min else 0 for cost in costs]

    # Create figure
    fig, ax = plt.subplots(figsize=figsize)

    # Plot normalized objectives
    indices = list(range(len(pareto_front)))

    ax.plot(indices, norm_latencies, 'o-', color='steelblue', linewidth=2, markersize=8, label='Normalized Latency')
    ax.plot(indices, norm_costs, 's-', color='coral', linewidth=2, markersize=8, label='Normalized Cost')

    # Fill between
    ax.fill_between(indices, norm_latencies, alpha=0.3, color='steelblue')
    ax.fill_between(indices, norm_costs, alpha=0.3, color='coral')

    # Labels and title
    ax.set_xlabel('Pareto Front Design Index', fontsize=12, fontweight='bold')
    ax.set_ylabel('Normalized Objective Value', fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold', pad=15)

    # Grid and legend
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.legend(loc='best', fontsize=11)

    # Set y-axis limits
    ax.set_ylim(-0.05, 1.05)

    plt.tight_layout()

    # Save if output path provided
    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Tradeoff plot saved to: {output_path}")

    # Show plot
    if show_plot:
        plt.show()

    return fig

# -----------------------------------------------------------------------------
# Script:      agents.py
# Description: Creates model clients and agent instances for orchestration.
# -----------------------------------------------------------------------------

import os
from typing import Literal, Any, Dict, Tuple, Optional

from autogen_core.models import ModelInfo, ChatCompletionClient, ModelFamily
from autogen_agentchat.agents import AssistantAgent
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_ext.models.ollama import OllamaChatCompletionClient
from autogen_core.model_context import BufferedChatCompletionContext

from prompts.system_prompts import (
    ARCH_ANALYST_SYS_PROMPT,
    OPTIMIZATION_ENGINEER_SYS_PROMPT,
    ORCHESTRATOR_SYS_PROMPT,
)
from agent_tools.build_dse_tool import DseTool, build_dse_tool
from agent_tools.build_query_tool import HistoryQueryTool, build_query_tool

Provider = Literal["openai", "ollama"]


def create_model_client(provider: Provider, model: str, **overrides: Any):
    """
    Factory function to create a model client for either OpenAI or Ollama.

    Args:
        provider: Either "openai" or "ollama"
        model: Model name/identifier
        **overrides: Additional kwargs to pass to the client constructor

    Returns:
        A ChatCompletionClient instance
    """
    if provider == "openai":
        api_key = overrides.pop("api_key", os.getenv("OPENAI_API_KEY"))

        if "base_url" in overrides:
            overrides.setdefault(
                "model_info",
                ModelInfo(
                    vision=False,
                    function_calling=True,
                    json_output=True,
                    structured_output=True,
                    family=ModelFamily.UNKNOWN,
                ),
            )

        return OpenAIChatCompletionClient(model=model, api_key=api_key, **overrides)

    if provider == "ollama":
        return OllamaChatCompletionClient(model=model)

    raise ValueError(f"Unsupported provider '{provider}'.")


def create_orchestrator(model_client: ChatCompletionClient, buffer_size: int = 2) -> AssistantAgent:
    """Creates the Orchestrator agent with a buffered context.
    This agent manages the overall multi-agent workflow and provides historical context.
    """
    return AssistantAgent(
        name="Orchestrator",
        model_client=model_client,
        system_message=ORCHESTRATOR_SYS_PROMPT,
        reflect_on_tool_use=False,
        model_context=BufferedChatCompletionContext(buffer_size=buffer_size),
    )


def create_arch_analyst(model_client: ChatCompletionClient, query_tool_instance: HistoryQueryTool, buffer_size: int = 2) -> AssistantAgent:
    """
    Create the Architecture Analyst agent.
    This agent receives DSE results and provides bottleneck analysis and optimization suggestions.
    """
    # Build the query tool for the Architecture Analyst
    query_tool = build_query_tool(query_tool_instance)

    return AssistantAgent(
        name="ArchitectureAnalyst",
        model_client=model_client,
        system_message=ARCH_ANALYST_SYS_PROMPT,
        tools=[query_tool],
        reflect_on_tool_use=True,
        model_context=BufferedChatCompletionContext(buffer_size=buffer_size),
    )


def create_optimization_engineer(model_client: ChatCompletionClient, dse_tool_instance: DseTool, buffer_size: int = 2) -> AssistantAgent:
    """
    Create the Optimization Engineer agent.
    This agent defines the design space and invokes the DSE tool.

    The agent:
    1. Receives optimization suggestions from the Architecture Analyst.
    2. Dynamically adjusts design space parameters based on suggestions.
    3. Invokes the DSE tool with the updated design space.
    """
    # Build the DSE tool for the Optimization Engineer
    dse_tool = build_dse_tool(dse_tool_instance)

    return AssistantAgent(
        name="OptimizationEngineer",
        model_client=model_client,
        system_message=OPTIMIZATION_ENGINEER_SYS_PROMPT,
        tools=[dse_tool],
        reflect_on_tool_use=False,
        model_context=BufferedChatCompletionContext(buffer_size=buffer_size),
    )


def init_agents(
    model_config: Dict[str, Tuple[str, str]],
    dse_tool_instance: DseTool,
    query_tool_instance: HistoryQueryTool,
    temperature: Optional[float] = None,
    seed: Optional[int] = None,
    base_url: Optional[str] = None,
) -> Dict[str, AssistantAgent]:
    """
    Create agents with model clients specified per-agent.
    """
    # Create model clients per role
    model_clients = {}

    # Prepare the override parameters
    client_overrides = {}
    if temperature is not None:
        client_overrides['temperature'] = temperature
    if seed is not None:
        client_overrides['seed'] = seed
    if base_url is not None:
        client_overrides['base_url'] = base_url

    for role, (provider, model_name) in model_config.items():
        model_clients[role] = create_model_client(provider=provider, model=model_name, **client_overrides)

    arch_analyst_agent = create_arch_analyst(model_clients["arch_analyst"], query_tool_instance)
    optimization_engineer_agent = create_optimization_engineer(model_clients["optimization_engineer"], dse_tool_instance)
    orchestrator = create_orchestrator(model_clients["orchestrator"])

    return {
        "orchestrator": orchestrator,
        "arch_analyst": arch_analyst_agent,
        "optimization_engineer": optimization_engineer_agent,
        "model_clients": model_clients,
    }

#!/bin/bash
# -----------------------------------------------------------------------------
# Script:      env.sh
# Description: Sets local environment variables for project execution.
# -----------------------------------------------------------------------------

conda activate agentic_dse

###############################
# Local provider configuration
###############################
# export OLLAMA_API_BASE_URL="http://localhost:11434"

# export ORCH_PROVIDER="ollama"
# export ANALYST_PROVIDER="ollama"
# export ENGINEER_PROVIDER="ollama"

# export ORCH_MODEL="qwen3:0.6b"
# export ANALYST_MODEL="qwen3:0.6b"
# export ENGINEER_MODEL="qwen3:0.6b"

###############################
# OpenAI provider configuration
###############################
export OPENAI_API_KEY="YOUR-OPENAI-API-KEY-HERE"

export ORCH_PROVIDER="openai"
export ANALYST_PROVIDER="openai"
export ENGINEER_PROVIDER="openai"

export ORCH_MODEL="gpt-4o"
export ANALYST_MODEL="gpt-4o"
export ENGINEER_MODEL="gpt-4o"

# export ORCH_MODEL="gpt-5"
# export ANALYST_MODEL="gpt-5"
# export ENGINEER_MODEL="gpt-5"

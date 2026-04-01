#!/usr/bin/env bash
# -----------------------------------------------------------------------------
# Script:      format_python.sh
# Description: Formats superproject Python files with Black using pyproject.toml.
# -----------------------------------------------------------------------------

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(realpath "${SCRIPT_DIR}/../..")"
PYPROJECT_FILE="${PROJECT_ROOT}/pyproject.toml"

if [[ ! -f "${PYPROJECT_FILE}" ]]; then
  echo "Error: pyproject.toml not found at ${PYPROJECT_FILE}" >&2
  exit 1
fi

if ! command -v black >/dev/null 2>&1; then
  echo "Error: black is not installed. Install it with: pip install black" >&2
  exit 1
fi

cd "${PROJECT_ROOT}" || exit 1

declare -a py_files=()
while IFS= read -r -d '' file_path; do
  case "${file_path}" in
    design_space_exploration/skopt/*)
      continue
      ;;
    *)
      py_files+=("${file_path}")
      ;;
  esac
done < <(git ls-files -z '*.py')

if [[ ${#py_files[@]} -eq 0 ]]; then
  echo "No Python files found to format."
  exit 0
fi

echo "Formatting ${#py_files[@]} Python files (excluding design_space_exploration/skopt/)..."
black --config "${PYPROJECT_FILE}" "$@" "${py_files[@]}"
#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
WORLDENGINE_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
BWM_PIPELINE="${WORLDENGINE_ROOT}/projects/BWM/scripts/generation_general/pipeline_w_opt.py"
BWM_PUBLISHER="${WORLDENGINE_ROOT}/projects/BWM/scripts/generation_general/publish_scenarios.py"

usage() {
    echo "Usage: scripts/run_bwm.sh {validate|generate|publish} [arguments...]" >&2
}

command_name="${1:-}"
case "${command_name}" in
    validate)
        shift
        exec python "${BWM_PIPELINE}" --validate-config "$@"
        ;;
    generate)
        shift
        exec python "${BWM_PIPELINE}" "$@"
        ;;
    publish)
        shift
        exec python "${BWM_PUBLISHER}" "$@"
        ;;
    *)
        usage
        exit 2
        ;;
esac

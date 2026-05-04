#!/bin/bash
# debug-shell.sh — allocate a single node with the SSH-hooked debug EDF
# for the chosen model and platform.
#
# Usage:
#     ./debug-shell.sh --model=glm-5.1 --platform=nvidia-gh200 --account=<proj>
#     ./debug-shell.sh --model=glm-5.1 --platform=amd-mi300a --time=02:00:00 --account=<proj>
#     ./debug-shell.sh --model=glm-5.1 --platform=nvidia-gh200 --ssh-port=22222
#
# VLLM_MODEL env var is an alternative to --model=.
# All --foo=bar arguments not consumed below are forwarded to sbatch.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PLATFORM=""
MODEL_NAME="${VLLM_MODEL:-}"
SSH_PORT="15263"
TIME_DEFAULT="04:00:00"
declare -a PASSTHROUGH=()
HAS_TIME=0

for arg in "$@"; do
    case "$arg" in
        --platform=*)  PLATFORM="${arg#*=}" ;;
        --model=*)     MODEL_NAME="${arg#*=}" ;;
        --ssh-port=*)  SSH_PORT="${arg#*=}" ;;
        --time=*)      HAS_TIME=1; PASSTHROUGH+=("$arg") ;;
        -h|--help)
            sed -n '2,12p' "$0"
            exit 0
            ;;
        --*)           PASSTHROUGH+=("$arg") ;;
        *) echo "Unrecognised arg: $arg" >&2; exit 1 ;;
    esac
done

if [ -z "$PLATFORM" ]; then
    echo "ERROR: --platform=<name> is required" >&2
    exit 1
fi

if [ -z "$MODEL_NAME" ]; then
    echo "ERROR: --model=<name> is required (or set VLLM_MODEL)" >&2
    echo "       Available: $(ls "${HERE}/configs/" | xargs)" >&2
    exit 1
fi

MODEL_DIR="${HERE}/configs/${MODEL_NAME}"
PLATFORM_ENV="${MODEL_DIR}/${PLATFORM}/platform.env"
MODEL_ENV="${MODEL_DIR}/model.env"

[ -d "$MODEL_DIR"    ] || { echo "ERROR: unknown model '$MODEL_NAME' (expected dir: $MODEL_DIR)" >&2; exit 1; }
[ -r "$PLATFORM_ENV" ] || { echo "ERROR: missing platform overlay: $PLATFORM_ENV" >&2; exit 1; }
[ -r "$MODEL_ENV"    ] || { echo "ERROR: missing model env: $MODEL_ENV" >&2; exit 1; }

# ---------------------------------------------------------------------------
# Source the platform overlay in a subshell to extract the debug EDF name
# and GRES/CPU defaults without polluting the current shell.
# ---------------------------------------------------------------------------
# shellcheck disable=SC1090
( source "$PLATFORM_ENV"; declare -p \
    VLLM_DEBUG_EDF SBATCH_GRES SBATCH_CPUS_PER_TASK \
    SBATCH_ACCOUNT SBATCH_PARTITION SBATCH_CONSTRAINT SBATCH_EXTRA \
    2>/dev/null ) > /tmp/.dbg_platform.$$ || true
# shellcheck disable=SC1091
source /tmp/.dbg_platform.$$ 2>/dev/null || true
rm -f /tmp/.dbg_platform.$$

: "${VLLM_DEBUG_EDF:?platform overlay must set VLLM_DEBUG_EDF}"

EDF_TOML="${MODEL_DIR}/${PLATFORM}/edf/${VLLM_DEBUG_EDF}.toml"
[ -r "$EDF_TOML" ] || {
    echo "ERROR: debug EDF not found: $EDF_TOML" >&2
    exit 1
}

# Default time limit if user didn't pass --time
[ "$HAS_TIME" -eq 0 ] && PASSTHROUGH+=("--time=${TIME_DEFAULT}")

# GRES and CPUs from the platform overlay (user can override via --gres= etc.)
[ -n "${SBATCH_GRES:-}" ]            && PASSTHROUGH+=("--gres=${SBATCH_GRES}")
[ -n "${SBATCH_CPUS_PER_TASK:-}" ]   && PASSTHROUGH+=("--cpus-per-task=${SBATCH_CPUS_PER_TASK}")
[ -n "${SBATCH_ACCOUNT:-}"    ]      && PASSTHROUGH+=("--account=${SBATCH_ACCOUNT}")
[ -n "${SBATCH_PARTITION:-}"  ]      && PASSTHROUGH+=("--partition=${SBATCH_PARTITION}")
[ -n "${SBATCH_CONSTRAINT:-}" ]      && PASSTHROUGH+=("--constraint=${SBATCH_CONSTRAINT}")
if [ -n "${SBATCH_EXTRA:-}" ]; then
    # shellcheck disable=SC2206
    PASSTHROUGH+=( ${SBATCH_EXTRA} )
fi

PASSTHROUGH+=("--job-name=vllm-debug-${MODEL_NAME}")

export EDF_PATH="${MODEL_DIR}/${PLATFORM}/edf:${HERE}/edf${EDF_PATH:+:$EDF_PATH}"
mkdir -p "${HERE}/logs"

echo "+ EDF_PATH=$EDF_PATH"
echo "+ sbatch ${PASSTHROUGH[*]} \\"
echo "         --export=ALL,VLLM_DEBUG_EDF=${VLLM_DEBUG_EDF},VLLM_SSH_PORT=${SSH_PORT},VLLM_PLATFORM_ENV=${PLATFORM_ENV},VLLM_MODEL_ENV=${MODEL_ENV} \\"
echo "         ${HERE}/debug-shell.sbatch"

exec sbatch \
    "${PASSTHROUGH[@]}" \
    --export="ALL,VLLM_DEBUG_EDF=${VLLM_DEBUG_EDF},VLLM_SSH_PORT=${SSH_PORT},VLLM_PLATFORM_ENV=${PLATFORM_ENV},VLLM_MODEL_ENV=${MODEL_ENV}" \
    "${HERE}/debug-shell.sbatch"

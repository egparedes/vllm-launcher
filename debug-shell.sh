#!/bin/bash
# debug-shell.sh — submit debug-shell.sbatch with the right EDF for
# the chosen platform.
#
# Usage:
#     ./debug-shell.sh --platform=nvidia-gh200 --account=<proj>
#     ./debug-shell.sh --platform=amd-mi300a --time=02:00:00 --account=<proj>
#     ./debug-shell.sh --platform=nvidia-gh200 --ssh-port=22222
#
# All --foo=bar arguments not consumed below are forwarded to sbatch.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PLATFORM=""
SSH_PORT="15263"
TIME_DEFAULT="04:00:00"
declare -a PASSTHROUGH=()
HAS_TIME=0

for arg in "$@"; do
    case "$arg" in
        --platform=*)  PLATFORM="${arg#*=}" ;;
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

case "$PLATFORM" in
    nvidia-gh200) EDF_NAME="vllm-shell-gh200" ;;
    amd-mi300a)   EDF_NAME="vllm-shell-mi300a" ;;
    "")
        echo "ERROR: --platform=<nvidia-gh200|amd-mi300a> required" >&2
        exit 1
        ;;
    *)
        echo "ERROR: unknown platform: $PLATFORM" >&2
        exit 1
        ;;
esac

[ -r "${HERE}/edf/${EDF_NAME}.toml" ] || {
    echo "ERROR: EDF not found: ${HERE}/edf/${EDF_NAME}.toml" >&2
    exit 1
}

# Default time limit if user didn't pass --time
[ "$HAS_TIME" -eq 0 ] && PASSTHROUGH+=("--time=${TIME_DEFAULT}")

# Same GRES heuristics as submit.sh — the platform overlay holds them
# but we don't need the rest of it, so keep this simple.
case "$PLATFORM" in
    nvidia-gh200) GRES_DEFAULT="gpu:4"; CPUS_DEFAULT="288" ;;
    amd-mi300a)   GRES_DEFAULT="gpu:4"; CPUS_DEFAULT="48"  ;;
esac
PASSTHROUGH+=("--gres=${GRES_DEFAULT}" "--cpus-per-task=${CPUS_DEFAULT}")

export EDF_PATH="${HERE}/edf${EDF_PATH:+:$EDF_PATH}"
mkdir -p "${HERE}/logs"

echo "+ EDF_PATH=$EDF_PATH"
echo "+ sbatch ${PASSTHROUGH[*]} \\"
echo "         --export=ALL,VLLM_DEBUG_EDF=${EDF_NAME},VLLM_SSH_PORT=${SSH_PORT} \\"
echo "         ${HERE}/debug-shell.sbatch"

exec sbatch \
    "${PASSTHROUGH[@]}" \
    --export="ALL,VLLM_DEBUG_EDF=${EDF_NAME},VLLM_SSH_PORT=${SSH_PORT}" \
    "${HERE}/debug-shell.sbatch"

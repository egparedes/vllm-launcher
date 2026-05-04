#!/bin/bash
# submit.sh — convenience wrapper around `sbatch vllm-serve.sbatch`.
#
# Resolves model and platform config from configs/<model>/, prepends the
# model's edf/ dir and the shared edf/ dir to $EDF_PATH, and submits.
#
# Usage:
#     ./submit.sh --model=glm-5.1 --platform=nvidia-gh200
#     ./submit.sh --model=glm-5.1 --platform=amd-mi300a --nodes=4 --time=04:00:00
#     ./submit.sh --model=glm-5.1 --platform=nvidia-gh200 --account=myproj
#
# VLLM_MODEL env var is an alternative to --model=.
#
# Any --foo=bar pair that isn't consumed below is forwarded verbatim to
# sbatch, so SLURM directives can be overridden ad-hoc.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PLATFORM=""
MODEL_NAME="${VLLM_MODEL:-}"
declare -a PASSTHROUGH=()

# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------
for arg in "$@"; do
    case "$arg" in
        --platform=*)   PLATFORM="${arg#*=}" ;;
        --model=*)      MODEL_NAME="${arg#*=}" ;;
        -h|--help)
            sed -n '2,15p' "$0"
            exit 0
            ;;
        --*)
            PASSTHROUGH+=("$arg")
            ;;
        *)
            echo "Unrecognised arg: $arg" >&2
            exit 1
            ;;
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
MODEL_ENV="${MODEL_DIR}/${MODEL_NAME}.env"
PLATFORM_ENV="${MODEL_DIR}/${PLATFORM}/${PLATFORM}.env"

[ -d "$MODEL_DIR"    ] || { echo "ERROR: unknown model '$MODEL_NAME' (expected dir: $MODEL_DIR)" >&2; exit 1; }
[ -r "$PLATFORM_ENV" ] || { echo "ERROR: missing platform overlay: $PLATFORM_ENV" >&2; exit 1; }
[ -r "$MODEL_ENV"    ] || { echo "ERROR: missing model env: $MODEL_ENV" >&2; exit 1; }

# ---------------------------------------------------------------------------
# EDF resolution: model-specific EDFs first, then shared base (vllm-common).
# ---------------------------------------------------------------------------
export EDF_PATH="${MODEL_DIR}/${PLATFORM}/edf:${HERE}/edf${EDF_PATH:+:$EDF_PATH}"

# ---------------------------------------------------------------------------
# Read SBATCH_* directives from the platform overlay in a subshell, then
# re-source them into the current shell to use in the sbatch command.
# (Subshell isolates side effects; `declare -p` round-trips the values.)
# ---------------------------------------------------------------------------
# shellcheck disable=SC1090
( source "$PLATFORM_ENV"; declare -p \
    SBATCH_NODES SBATCH_TIME SBATCH_PARTITION SBATCH_ACCOUNT \
    SBATCH_CPUS_PER_TASK SBATCH_MEM SBATCH_GRES SBATCH_CONSTRAINT \
    SBATCH_EXTRA 2>/dev/null ) > /tmp/.platform_sbatch.$$ || true
# shellcheck disable=SC1091
source /tmp/.platform_sbatch.$$ 2>/dev/null || true
rm -f /tmp/.platform_sbatch.$$

declare -a SBATCH_ARGS=()
[ -n "${SBATCH_NODES:-}"        ]  && SBATCH_ARGS+=("--nodes=${SBATCH_NODES}")
[ -n "${SBATCH_TIME:-}"         ]  && SBATCH_ARGS+=("--time=${SBATCH_TIME}")
[ -n "${SBATCH_PARTITION:-}"    ]  && SBATCH_ARGS+=("--partition=${SBATCH_PARTITION}")
[ -n "${SBATCH_ACCOUNT:-}"      ]  && SBATCH_ARGS+=("--account=${SBATCH_ACCOUNT}")
[ -n "${SBATCH_CPUS_PER_TASK:-}" ]  && SBATCH_ARGS+=("--cpus-per-task=${SBATCH_CPUS_PER_TASK}")
[ -n "${SBATCH_MEM:-}"          ]  && SBATCH_ARGS+=("--mem=${SBATCH_MEM}")
[ -n "${SBATCH_GRES:-}"         ]  && SBATCH_ARGS+=("--gres=${SBATCH_GRES}")
[ -n "${SBATCH_CONSTRAINT:-}"   ]  && SBATCH_ARGS+=("--constraint=${SBATCH_CONSTRAINT}")

if [ -n "${SBATCH_EXTRA:-}" ]; then
    # shellcheck disable=SC2206
    SBATCH_ARGS+=( ${SBATCH_EXTRA} )
fi

SBATCH_ARGS+=("--job-name=vllm-${MODEL_NAME}")

# CLI passthroughs override platform defaults (sbatch takes the last one).
SBATCH_ARGS+=( "${PASSTHROUGH[@]}" )

mkdir -p "${HERE}/logs"

# ---------------------------------------------------------------------------
# Submit. EDF_PATH is in the exported env so the sbatch script and the
# srun --environment= inside it find the model's edf/ and the shared edf/.
# ---------------------------------------------------------------------------
echo "+ EDF_PATH=$EDF_PATH"
echo "+ sbatch ${SBATCH_ARGS[*]} \\"
echo "         --export=ALL,VLLM_PLATFORM_ENV=${PLATFORM_ENV},VLLM_MODEL_ENV=${MODEL_ENV} \\"
echo "         ${HERE}/vllm-serve.sbatch"

exec sbatch \
    "${SBATCH_ARGS[@]}" \
    --export="ALL,VLLM_PLATFORM_ENV=${PLATFORM_ENV},VLLM_MODEL_ENV=${MODEL_ENV}" \
    "${HERE}/vllm-serve.sbatch"

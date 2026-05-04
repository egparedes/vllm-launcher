#!/bin/bash
# vllm-serve.sbatch — platform-agnostic launcher for an OpenAI-compatible
# vLLM API server using the multiprocessing distributed-executor backend
# on CSCS Alps (Container Engine + EDF).
#
# Container concerns (image, mounts, hooks, baseline env) are defined
# declaratively in EDF files under ./edf/ and selected via the
# `--environment=` flag on the workload srun. Slurm and vLLM concerns
# (topology, ports, rendezvous, --headless, recipe flags) stay here.
#
#SBATCH --job-name=vllm
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --ntasks-per-node=1
#SBATCH --exclusive

set -euo pipefail
trap 'rc=$?; echo "[$(date -Is)] sbatch aborted at line $LINENO (rc=$rc)" >&2; exit $rc' ERR

# ---------------------------------------------------------------------------
# Inputs (set by submit.sh)
# ---------------------------------------------------------------------------
: "${VLLM_PLATFORM_ENV:?required: path to a <platform>/platform.env file}"
: "${VLLM_MODEL_ENV:?required: path to a configs/<model>/model.env file}"

mkdir -p logs

# Platform overlay (SBATCH dirs already consumed by submit.sh; we only
# need the topology, EDF name, ports, and HF cache from here).
# shellcheck disable=SC1090
source "$VLLM_PLATFORM_ENV"
# Model recipe (vLLM CLI flags).
# shellcheck disable=SC1090
source "$VLLM_MODEL_ENV"

# ---------------------------------------------------------------------------
# Required variables
# ---------------------------------------------------------------------------
: "${VLLM_PLATFORM_NAME:?platform overlay must set VLLM_PLATFORM_NAME}"
: "${VLLM_EDF:?platform overlay must set VLLM_EDF (EDF name in \$EDF_PATH)}"
: "${VLLM_GPUS_PER_NODE:?platform overlay must set VLLM_GPUS_PER_NODE}"
: "${VLLM_TP_SIZE:?platform overlay must set VLLM_TP_SIZE}"
: "${VLLM_PP_SIZE:?platform overlay must set VLLM_PP_SIZE}"
: "${VLLM_MODEL:?model env must set VLLM_MODEL (HF id or absolute path)}"

# Defaults
: "${VLLM_API_PORT:=8000}"
: "${VLLM_MASTER_PORT:=29500}"
: "${VLLM_HF_HOME:=${SCRATCH}/hf-cache}"
: "${VLLM_EXTRA_ARGS:=}"
: "${VLLM_LOG_LEVEL:=INFO}"

# ---------------------------------------------------------------------------
# Topology sanity check
# ---------------------------------------------------------------------------
NNODES="$SLURM_JOB_NUM_NODES"
WORLD_REQUIRED=$(( VLLM_TP_SIZE * VLLM_PP_SIZE ))
WORLD_AVAILABLE=$(( NNODES * VLLM_GPUS_PER_NODE ))
if [ "$WORLD_REQUIRED" -ne "$WORLD_AVAILABLE" ]; then
    echo "ERROR: parallelism mismatch" >&2
    echo "  TP=$VLLM_TP_SIZE * PP=$VLLM_PP_SIZE = $WORLD_REQUIRED ranks needed" >&2
    echo "  but allocation has $NNODES nodes * $VLLM_GPUS_PER_NODE accel = $WORLD_AVAILABLE" >&2
    exit 2
fi

# ---------------------------------------------------------------------------
# Rendezvous discovery (scontrol — independent of Cray MPI version)
# ---------------------------------------------------------------------------
mapfile -t NODE_LIST < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
HEAD_NODE="${NODE_LIST[0]}"
if [ -z "${VLLM_MASTER_ADDR:-}" ]; then
    # Run on the head node *outside* the container to get the host's
    # primary (Slingshot) IP. EDF is intentionally not attached here.
    VLLM_MASTER_ADDR=$(srun --nodes=1 --ntasks=1 -w "$HEAD_NODE" \
        bash -c 'hostname --ip-address | awk "{print \$1}"')
fi

mkdir -p "$VLLM_HF_HOME"

cat <<INFO
===================== vLLM job info =====================
Time             : $(date -Is)
Job ID           : $SLURM_JOB_ID
Platform         : $VLLM_PLATFORM_NAME
EDF              : $VLLM_EDF (resolved via \$EDF_PATH)
Nodes            : $NNODES
Node list        : ${NODE_LIST[*]}
Head node        : $HEAD_NODE  (master_addr=$VLLM_MASTER_ADDR)
TP / PP          : $VLLM_TP_SIZE / $VLLM_PP_SIZE
Accel/node       : $VLLM_GPUS_PER_NODE
World size       : $WORLD_REQUIRED
Model            : $VLLM_MODEL
HF cache         : $VLLM_HF_HOME
API endpoint     : http://$HEAD_NODE:$VLLM_API_PORT/v1
Tunnel from your laptop:
    ssh -L $VLLM_API_PORT:$HEAD_NODE:$VLLM_API_PORT <login_node>
    curl http://localhost:$VLLM_API_PORT/v1/models
=========================================================
INFO

# ---------------------------------------------------------------------------
# Export variables that EDF [env] entries reference, plus everything
# the in-container shell needs.
# ---------------------------------------------------------------------------
export VLLM_HF_HOME VLLM_LOG_LEVEL
export VLLM_MODEL VLLM_API_PORT VLLM_MASTER_PORT VLLM_MASTER_ADDR
export VLLM_TP_SIZE VLLM_PP_SIZE VLLM_EXTRA_ARGS

# Forward any additional variables declared via VLLM_PASSTHROUGH_VARS in
# the platform or model env files (e.g. NCCL_DEBUG, VLLM_LOGGING_LEVEL).
# shellcheck disable=SC2086
for _var in ${VLLM_PASSTHROUGH_VARS:-}; do
    [[ -v "${_var}" ]] && export "${_var?}"
done
unset _var

# ---------------------------------------------------------------------------
# Launch one vllm serve per node via Container Engine + EDF.
# Rank-aware: only NODE_RANK 0 omits --headless and binds the OpenAI HTTP
# server. All ranks rendezvous on the head node's TCP address/port.
# ---------------------------------------------------------------------------
srun \
    --nodes="$NNODES" \
    --ntasks-per-node=1 \
    --cpu-bind=none \
    --environment="$VLLM_EDF" \
    bash -c '
        set -euo pipefail
        NODE_RANK="$SLURM_NODEID"
        HEADLESS_FLAG=""
        [ "$NODE_RANK" -ne 0 ] && HEADLESS_FLAG="--headless"

        echo "[rank=$NODE_RANK host=$(hostname)] starting vllm serve"

        # Word-splitting on $VLLM_EXTRA_ARGS is intentional.
        # shellcheck disable=SC2086
        exec vllm serve "$VLLM_MODEL" \
            --host 0.0.0.0 \
            --port "$VLLM_API_PORT" \
            --distributed-executor-backend mp \
            --tensor-parallel-size "$VLLM_TP_SIZE" \
            --pipeline-parallel-size "$VLLM_PP_SIZE" \
            --nnodes "$SLURM_JOB_NUM_NODES" \
            --node-rank "$NODE_RANK" \
            --master-addr "$VLLM_MASTER_ADDR" \
            --master-port "$VLLM_MASTER_PORT" \
            $HEADLESS_FLAG \
            $VLLM_EXTRA_ARGS
    '

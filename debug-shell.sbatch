#!/bin/bash
# debug-shell.sbatch — allocate a single node, start the vllm-shell-*
# container with the Dropbear SSH hook enabled, and keep it alive for
# remote attach (VS Code Remote-SSH, plain ssh, etc.).
#
#SBATCH --job-name=vllm-debug-shell
#SBATCH --output=logs/vllm-debug-shell-%j.out
#SBATCH --error=logs/vllm-debug-shell-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --exclusive

set -euo pipefail
trap 'rc=$?; echo "[$(date -Is)] aborted at line $LINENO (rc=$rc)" >&2; exit $rc' ERR

: "${VLLM_DEBUG_EDF:?required: VLLM_DEBUG_EDF (e.g. vllm-shell-gh200)}"
: "${VLLM_SSH_PORT:=15263}"

mkdir -p logs

mapfile -t NODE_LIST < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
HOST="${NODE_LIST[0]}"
TIME_LEFT=$(squeue -j "$SLURM_JOB_ID" -h -o %L 2>/dev/null || echo "?")

cat <<INFO
========== vLLM debug shell (SSH hook) ==========
Time      : $(date -Is)
Job ID    : $SLURM_JOB_ID
Node      : $HOST
EDF       : $VLLM_DEBUG_EDF
SSH port  : $VLLM_SSH_PORT
Time left : $TIME_LEFT

To connect from your laptop:

    # 1. Tunnel the SSH-hook port from the compute node via a login node
    ssh -L $VLLM_SSH_PORT:$HOST:$VLLM_SSH_PORT <login_node>

    # 2. In another terminal, ssh into the container
    ssh -p $VLLM_SSH_PORT $USER@localhost

    # 3. (Optional) VS Code Remote-SSH: add to ~/.ssh/config on your laptop
    Host alps-vllm-debug
      HostName localhost
      Port $VLLM_SSH_PORT
      User $USER
      StrictHostKeyChecking no
      UserKnownHostsFile /dev/null

VS Code Remote-SSH note
    The Dropbear server provided by the SSH hook needs scp inside the
    container for VS Code to push its server. The vllm/vllm-openai
    image does not ship scp by default; if VS Code attach hangs at
    "Setting up VS Code Server", install openssh-client inside the
    container once after attach with: apt-get install -y openssh-client

Container will run until time limit or 'scancel $SLURM_JOB_ID'.
=================================================
INFO

# srun --pty is required by the SSH hook initialisation per CSCS docs.
# `sleep infinity` keeps the container alive; cancel the job to stop.
exec srun \
    --nodes=1 \
    --ntasks=1 \
    --environment="$VLLM_DEBUG_EDF" \
    --pty \
    sleep infinity

#!/bin/bash
# prefetch.sh — run on a login node to pre-stage the model weights and
# the vLLM container images onto $SCRATCH so compute nodes can run
# offline.
#
# After staging each image the matching EDF file is updated automatically
# so that its `image =` line points to the local .sqsh path.
#
# Usage:
#     ./prefetch.sh --model=glm-5.1                     # weights + both images
#     ./prefetch.sh --model=glm-5.1 --weights-only
#     ./prefetch.sh --model=glm-5.1 --image-only=nvidia  # or: amd
#
# VLLM_MODEL env var is an alternative to --model=.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_NAME="${VLLM_MODEL:-}"
WANT_WEIGHTS=1
WANT_IMAGE_NV=1
WANT_IMAGE_AMD=1

for a in "$@"; do
    case "$a" in
        --model=*)           MODEL_NAME="${a#*=}" ;;
        --weights-only)      WANT_IMAGE_NV=0 ; WANT_IMAGE_AMD=0 ;;
        --image-only=nvidia) WANT_WEIGHTS=0 ; WANT_IMAGE_AMD=0 ;;
        --image-only=amd)    WANT_WEIGHTS=0 ; WANT_IMAGE_NV=0 ;;
        -h|--help)
            sed -n '2,13p' "$0"; exit 0 ;;
        *) echo "Unrecognised arg: $a" >&2; exit 1 ;;
    esac
done

if [ -z "$MODEL_NAME" ]; then
    echo "ERROR: --model=<name> is required (or set VLLM_MODEL)" >&2
    echo "       Available: $(ls "${HERE}/configs/" | xargs)" >&2
    exit 1
fi

MODEL_ENV="${HERE}/configs/${MODEL_NAME}/${MODEL_NAME}.env"
[ -r "$MODEL_ENV" ] || { echo "ERROR: missing model env: $MODEL_ENV" >&2; exit 1; }

# Load model config to get prefetch metadata.
# shellcheck disable=SC1090
source "$MODEL_ENV"

: "${VLLM_HF_REPO:?model env must set VLLM_HF_REPO}"
: "${VLLM_LOCAL_WEIGHTS_DIR:?model env must set VLLM_LOCAL_WEIGHTS_DIR}"
: "${VLLM_NVIDIA_GH200_IMAGE:?model env must set VLLM_NVIDIA_GH200_IMAGE}"
: "${VLLM_NVIDIA_GH200_IMAGE_SQSH:?model env must set VLLM_NVIDIA_GH200_IMAGE_SQSH}"
: "${VLLM_AMD_MI300A_IMAGE:?model env must set VLLM_AMD_MI300A_IMAGE}"
: "${VLLM_AMD_MI300A_IMAGE_SQSH:?model env must set VLLM_AMD_MI300A_IMAGE_SQSH}"
: "${SCRATCH:?set SCRATCH first}"

MODEL_DEST="${SCRATCH}/models/${VLLM_LOCAL_WEIGHTS_DIR}"
IMAGES_DIR="${SCRATCH}/ce-images"
mkdir -p "${IMAGES_DIR}"

# CSCS recommendation: stripe images directory across Lustre OSTs so
# large container squashfs files distribute well.
if command -v lfs >/dev/null; then
    lfs setstripe -E 4M -c 1 -E 64M -c 4 -E -1 -c -1 -S 4M "${IMAGES_DIR}" 2>/dev/null || true
fi

# ---------------------------------------------------------------------------
# Model weights
# ---------------------------------------------------------------------------
if [ "$WANT_WEIGHTS" -eq 1 ]; then
    mkdir -p "$MODEL_DEST"

    uvx hf auth login  # one-time

    echo "==> Downloading $VLLM_HF_REPO -> $MODEL_DEST"
    uvx hf download "$VLLM_HF_REPO" \
        --local-dir "$MODEL_DEST" \
        --max-workers 16

    echo "==> Weights staged."
    du -sh "$MODEL_DEST" || true
fi

# ---------------------------------------------------------------------------
# Container images (pre-pulled to a SquashFS file via enroot, so
# subsequent compute-node launches don't hit the registry).
# ---------------------------------------------------------------------------
pull_image() {
    local docker_ref="$1"
    local sqsh_name="$2"
    local out="${IMAGES_DIR}/${sqsh_name}"
    if [ -e "$out" ]; then
        echo "==> Image already present: $out"
        return 0
    fi
    if ! command -v enroot >/dev/null; then
        echo "WARNING: enroot not on PATH; skipping image pre-pull."
        echo "         CE will fall back to auto-pull on first job."
        return 0
    fi
    echo "==> Pulling ${docker_ref} -> ${out}"
    ( cd "$IMAGES_DIR" && enroot import -x mount -o "$sqsh_name" "docker://${docker_ref}" )
    ls -lh "$out"
}

# Update the `image =` line in an EDF file to point to the staged .sqsh.
# Called only when the sqsh file exists so we never write a broken path.
sync_edf_image() {
    local edf_file="$1"
    local sqsh_path="$2"

    [ -f "$edf_file" ] || {
        echo "WARNING: EDF not found, skipping sync: $edf_file" >&2
        return 0
    }

    local current
    current=$(grep -m1 '^image = ' "$edf_file" | sed 's/^image = "\(.*\)"/\1/')

    if [ "$current" = "$sqsh_path" ]; then
        echo "==> EDF already in sync: $(basename "$edf_file")"
        return 0
    fi

    sed -i "s|^image = .*|image = \"${sqsh_path}\"|" "$edf_file"
    echo "==> Updated $(basename "$edf_file"):"
    echo "      was: ${current}"
    echo "      now: ${sqsh_path}"
}

if [ "$WANT_IMAGE_NV" -eq 1 ]; then
    pull_image "$VLLM_NVIDIA_GH200_IMAGE" "$VLLM_NVIDIA_GH200_IMAGE_SQSH"
    NV_SQSH="${IMAGES_DIR}/${VLLM_NVIDIA_GH200_IMAGE_SQSH}"
    if [ -f "$NV_SQSH" ]; then
        sync_edf_image \
            "${HERE}/configs/${MODEL_NAME}/nvidia-gh200/edf/vllm-gh200.toml" \
            "$NV_SQSH"
    fi
fi

if [ "$WANT_IMAGE_AMD" -eq 1 ]; then
    pull_image "$VLLM_AMD_MI300A_IMAGE" "$VLLM_AMD_MI300A_IMAGE_SQSH"
    AMD_SQSH="${IMAGES_DIR}/${VLLM_AMD_MI300A_IMAGE_SQSH}"
    if [ -f "$AMD_SQSH" ]; then
        sync_edf_image \
            "${HERE}/configs/${MODEL_NAME}/amd-mi300a/edf/vllm-mi300a.toml" \
            "$AMD_SQSH"
    fi
fi

cat <<EOF

Done.
  Weights : ${MODEL_DEST}
  Images  : ${IMAGES_DIR}

EDF files under configs/${MODEL_NAME}/<platform>/edf/ have been updated to point to
the staged .sqsh images.  To submit a job:

  export SCRATCH=${SCRATCH}
  ./submit.sh --model=${MODEL_NAME} --platform=nvidia-gh200 --account=<proj>
EOF

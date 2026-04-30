#!/bin/bash
# prefetch.sh — run on a login node to pre-stage the model weights and
# the vLLM container images onto $SCRATCH so compute nodes can run
# offline.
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
            sed -n '2,11p' "$0"; exit 0 ;;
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
: "${VLLM_NVIDIA_IMAGE:?model env must set VLLM_NVIDIA_IMAGE}"
: "${VLLM_NVIDIA_IMAGE_SQSH:?model env must set VLLM_NVIDIA_IMAGE_SQSH}"
: "${VLLM_AMD_IMAGE:?model env must set VLLM_AMD_IMAGE}"
: "${VLLM_AMD_IMAGE_SQSH:?model env must set VLLM_AMD_IMAGE_SQSH}"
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
    if ! command -v huggingface-cli >/dev/null; then
        echo "Installing huggingface_hub into ~/.venvs/hf ..."
        python3 -m venv "$HOME/.venvs/hf"
        # shellcheck disable=SC1091
        source "$HOME/.venvs/hf/bin/activate"
        pip install --quiet --upgrade pip "huggingface_hub[cli]>=0.34"
    fi
    echo "==> Downloading $VLLM_HF_REPO -> $MODEL_DEST"
    huggingface-cli download "$VLLM_HF_REPO" \
        --local-dir "$MODEL_DEST" \
        --local-dir-use-symlinks False \
        --resume-download \
        --max-workers 8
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

if [ "$WANT_IMAGE_NV" -eq 1 ]; then
    pull_image "$VLLM_NVIDIA_IMAGE" "$VLLM_NVIDIA_IMAGE_SQSH"
fi
if [ "$WANT_IMAGE_AMD" -eq 1 ]; then
    pull_image "$VLLM_AMD_IMAGE" "$VLLM_AMD_IMAGE_SQSH"
fi

cat <<EOF

Done. To use a pre-pulled image instead of pulling on first launch,
edit the matching EDF in configs/${MODEL_NAME}/edf/ and replace the
docker:// reference with a path:

    image = "${IMAGES_DIR}/${VLLM_NVIDIA_IMAGE_SQSH}"

Set the model location in configs/${MODEL_NAME}/${MODEL_NAME}.env:

    VLLM_MODEL="${MODEL_DEST}"
EOF

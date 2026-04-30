#!/bin/bash
# prefetch.sh — run on a login node to pre-stage the model weights and
# the vLLM container image onto $SCRATCH so compute nodes can run
# offline.
#
# Usage:
#     ./prefetch.sh                                # weights + both images
#     ./prefetch.sh --weights-only
#     ./prefetch.sh --image-only nvidia            # or: amd
#     ./prefetch.sh --repo zai-org/GLM-5.1         # BF16 variant

set -euo pipefail

REPO="zai-org/GLM-5.1-FP8"
WANT_WEIGHTS=1
WANT_IMAGE_NV=1
WANT_IMAGE_AMD=1

for a in "$@"; do
    case "$a" in
        --repo=*)        REPO="${a#*=}" ;;
        --weights-only)  WANT_IMAGE_NV=0 ; WANT_IMAGE_AMD=0 ;;
        --image-only=nvidia) WANT_WEIGHTS=0 ; WANT_IMAGE_AMD=0 ;;
        --image-only=amd)    WANT_WEIGHTS=0 ; WANT_IMAGE_NV=0 ;;
        -h|--help)
            sed -n '2,12p' "$0"; exit 0 ;;
        *) echo "Unrecognised arg: $a" >&2; exit 1 ;;
    esac
done

: "${SCRATCH:?set SCRATCH first}"
MODEL_DEST="${SCRATCH}/models/${REPO##*/}"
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
    echo "==> Downloading $REPO -> $MODEL_DEST"
    echo "    (~744 GB for GLM-5.1-FP8; resumable — re-run on failure)"
    huggingface-cli download "$REPO" \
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
    pull_image "vllm/vllm-openai:glm51"          "vllm-openai+glm51.sqsh"
fi
if [ "$WANT_IMAGE_AMD" -eq 1 ]; then
    # Update this tag to whatever your site has actually mirrored.
    pull_image "rocm/vllm:rocm6.4-vllm0.19.0"    "rocm-vllm+rocm6.4-vllm0.19.0.sqsh"
fi

cat <<EOF

Done. To use a pre-pulled image instead of pulling on first launch,
edit the matching EDF and replace the docker:// reference with a path:

    image = "${IMAGES_DIR}/vllm-openai+glm51.sqsh"

Set the model location in config/glm-5.1.env:

    VLLM_MODEL="${MODEL_DEST}"
EOF

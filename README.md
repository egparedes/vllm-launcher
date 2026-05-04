# vLLM inference server launcher for CSCS Alps

A small, layered set of scripts to spin up a multi-node, multi-accelerator
vLLM OpenAI-compatible API server on **CSCS Alps**, on either **NVIDIA GH200**
or **AMD MI300A** nodes. Container concerns are described declaratively in **EDF**
files (Container Engine); SLURM / vLLM concerns live in the bash launcher.
Model-specific configuration lives entirely under `configs/<model>/`.

The `glm-5.1` model is included as a reference configuration.

## Layout

```
vllm-launcher/
├── README.md
├── submit.sh                    # user wrapper: picks model+platform, exports EDF_PATH, sbatchs
├── vllm-serve.sbatch            # platform-agnostic launcher (rendezvous + per-rank vllm serve)
├── debug-shell.sh               # wrapper: allocate node, start ssh-hooked container
├── debug-shell.sbatch           # the sbatch invoked by debug-shell.sh
├── prefetch.sh                  # login-node helper: pre-stage weights + container images
├── edf/
│   └── vllm-common.toml         # base: mounts, hooks, baseline env (no image)
├── configs/
│   └── <model>/                 # one directory per supported model
│       ├── <model>.env          # vLLM CLI flags, HF repo, image references
│       ├── <platform>/          # one directory per supported platform
│       │   ├── platform.env           # SBATCH directives + topology + EDF names
│       │   └── edf/
│       │       ├── vllm.toml          # inherits common + platform hook + image
│       │       └── vllm-shell.toml    # inherits above + Dropbear SSH hook
│       ├── nvidia-gh200/        # (example)
│       │   ├── platform.env
│       │   └── edf/
│       │       ├── vllm.toml
│       │       └── vllm-shell.toml
│       └── amd-mi300a/          # (example)
│           ├── platform.env
│           └── edf/
│               ├── vllm.toml
│               └── vllm-shell.toml
└── client/
    ├── README.md
    └── smoke_test.py            # PEP 723 + uv: end-to-end + per-feature verification
```

## Why EDF

EDFs are the canonical declarative interface for the Alps Container
Engine. Three concrete wins over hand-rolled pyxis flags:

1. **The AWS OFI NCCL hook replaces a pile of NCCL/libfabric env vars.**
   `com.hooks.aws_ofi_nccl.enabled = "true"` injects the right plugin,
   sets `NCCL_NET_PLUGIN`, and implicitly enables the CXI hook for
   Slingshot. The variant attribute (`cuda12` / `rocm6`) is the *only*
   part that varies between platforms.
2. **Inheritance maps onto base+overlay cleanly.** `vllm-common.toml`
   carries everything cross-platform; each platform's `vllm.toml`
   inherits and adds platform-specific bits; `vllm-shell.toml` inherits
   the runtime EDF and adds only the SSH hook. Mounts and `[env]` from
   base EDFs are appended, not overwritten.
3. **Reusable for interactive debugging.**
   `srun --environment=vllm --pty bash` for a quick poke (with
   `EDF_PATH` pointing at the right platform dir), or
   `./debug-shell.sh --model=<model> --platform=nvidia-gh200` for VS Code Remote-SSH.

## Design

* **Multi-node `mp` distributed-executor backend, no Ray.** Modern
  vLLM accepts `--nnodes`, `--node-rank`, `--master-addr`,
  `--master-port` for `mp`. Rank 0 binds the OpenAI HTTP server; ranks
  ≥ 1 launch with `--headless`.
* **TP intra-node, PP inter-node.** TP allreduces hidden states every
  layer and wants the fastest fabric (NVLink-C2C / Infinity Fabric).
  PP only ships activations between adjacent stages, which Slingshot
  handles fine. So `TP = gpus_per_node = 4` on both platforms;
  `PP = number of nodes`.
* **Rendezvous via `scontrol`.** `scontrol show hostnames` returns the
  node list; the head node's IP is read with `hostname --ip-address`
  on the head node. No Cray-MPI / PMIx coupling.

## Default node budget per platform

Defaults are set per model in `configs/<model>/<platform>/`. The values
below are for the included `glm-5.1` configuration.

|              | GH200            | MI300A           |
|--------------|------------------|------------------|
| Memory/node  | 4 × 96 GB        | 4 × 128 GB unified |
| Default nodes| **4**            | **2**            |
| TP / PP      | 4 / 4            | 4 / 2            |
| Total HBM    | 1.5 TB           | 1 TB             |

Override with `./submit.sh --model=<model> --platform=amd-mi300a --nodes=4`.

## Quickstart

```bash
# 1. (Once, from a login node) pre-stage weights and the container image
./prefetch.sh --model=glm-5.1 --image-only=nvidia   # if targeting GH200
./prefetch.sh --model=glm-5.1 --weights-only         # always

# 2. Submit
export SCRATCH=/capstor/scratch/cscs/$USER
./submit.sh --model=glm-5.1 --platform=nvidia-gh200 --account=<proj>
# ... or
./submit.sh --model=glm-5.1 --platform=amd-mi300a --nodes=4 --time=04:00:00 --account=<proj>

# 3. Watch the .out file — connection info is printed before model load:
#    API endpoint     : http://nidNNNNNN:8000/v1
#    Tunnel: ssh -L 8000:nidNNNNNN:8000 <login_node>

# 4. Verify (from your laptop after tunneling, or from a login node)
./client/smoke_test.py --base-url http://localhost:8000
```

## Smoke testing the deployment

`client/smoke_test.py` is a single-file PEP 723 script (run with
`uv run` or via the `#!/usr/bin/env -S uv run --script` shebang) that
covers: health, model list, basic + streaming completion, and one test
per configured model feature. Tests degrade gracefully with `WARN` if
the corresponding metric or field is missing, and exit code is the count
of *hard* failures only. See `client/README.md` for full options.

## Interactive debugging — VS Code Remote-SSH attach

`./debug-shell.sh` allocates a single node and starts a long-running
container with the Dropbear SSH hook enabled. The hook listens on port
15263 (override with `--ssh-port=`).

```bash
./debug-shell.sh --model=glm-5.1 --platform=nvidia-gh200 --account=<proj> --time=02:00:00
# Inspect the .out file for the exact tunnel command.

# On your laptop:
ssh -L 15263:nidNNNNNN:15263 <login_node>
ssh -p 15263 $USER@localhost              # plain shell into container

# Or, in ~/.ssh/config on your laptop:
#   Host alps-vllm-debug
#     HostName localhost
#     Port 15263
#     User <your_username>
# then VS Code Remote-SSH -> alps-vllm-debug.
```

Two caveats from CSCS docs:

* **Container must be writable** for the SSH hook (it is, via
  `vllm-common.toml`).
* **VS Code Remote-SSH needs `scp` inside the container.** If the image
  does not ship `scp` and VS Code attach hangs at "Setting up VS Code
  Server", attach via plain ssh first and `apt-get install -y
  openssh-client` once. For a permanent fix, build a derived image with
  `openssh-client` baked in.

For a *non*-attached interactive shell (no VS Code, no tunneling), use
the runtime EDF directly:

```bash
export EDF_PATH=configs/glm-5.1/nvidia-gh200/edf:edf
srun -A <proj> --environment=vllm --pty bash
```

(`EDF_PATH` must point at the platform's `edf/` dir so the CE resolves
`vllm.toml` from the correct platform.)

## Adding a new model

1. Create `configs/<model-name>/`
2. Add `README.md` with:
   - Link to the model description card (e.g. HuggingFace model page)
   - Links to the available weight variants (FP8, BF16, …) with their HF repo IDs
   - A node budget table showing the recommended TP/PP split, default node count,
     per-rank memory footprint, and KV-cache headroom for each supported platform
3. Add `<model-name>.env` with prefetch metadata (`VLLM_HF_REPO`,
   `VLLM_LOCAL_WEIGHTS_DIR`, `VLLM_NVIDIA_GH200_IMAGE`,
   `VLLM_NVIDIA_GH200_IMAGE_SQSH`, `VLLM_AMD_MI300A_IMAGE`,
   `VLLM_AMD_MI300A_IMAGE_SQSH`) and runtime config
   (`VLLM_MODEL`, `VLLM_SERVED_MODEL_NAME`, `VLLM_RECIPE_ARGS`).
4. For each supported platform, create `configs/<model-name>/<platform>/`:
   - Copy `configs/glm-5.1/<platform>/platform.env` and adapt SBATCH
     directives, parallelism, and EDF names.
   - Copy `configs/glm-5.1/<platform>/edf/` and update the image variables
     in `<model-name>.env` (`VLLM_NVIDIA_GH200_IMAGE` etc.); `prefetch.sh`
     will rewrite the `image =` lines in the EDF files automatically.

## Resolution order for env vars

Per the EDF spec, in increasing precedence: container image env →
host env → EDF `[env]`. So:

* Set platform-stable defaults in EDF `[env]`.
* Override at submit time with `export VAR=value` before `./submit.sh`.

## Site-specific things to verify on first run

1. **`SCRATCH` is set** before sourcing platform overlays.
2. **EDFs are resolvable.** `submit.sh` and `debug-shell.sh` both
   prepend `configs/<model>/<platform>/edf/` (and the shared `edf/`) to
   `EDF_PATH`. Verify with `EDF_PATH=configs/<model>/<platform>/edf:edf
   srun --environment=vllm --pty bash` interactively.
3. **Container image tags.** Set `VLLM_NVIDIA_GH200_IMAGE`,
   `VLLM_NVIDIA_GH200_IMAGE_SQSH`, `VLLM_AMD_MI300A_IMAGE`, and
   `VLLM_AMD_MI300A_IMAGE_SQSH` in `configs/<model>/<model>.env`.
   After running `./prefetch.sh`, the EDF `image =` lines are updated
   automatically to point to the staged `.sqsh` files.
4. **GRES key.** Some MI300A deployments expose APUs as `apu:4`
   instead of `gpu:4`; override `SBATCH_GRES` in the AMD platform overlay.
5. **`/dev/kfd` and `/dev/dri` mounts on AMD.** If your site's CE
   auto-binds them, the lines in `amd-mi300a/edf/vllm.toml` are redundant
   but harmless.

## Known-tricky bits

* **AMD multi-node `mp` is less battle-tested than CUDA.** If
  rendezvous hangs, set `NCCL_DEBUG=INFO` on the host
  (`export NCCL_DEBUG=INFO` before `./submit.sh`) — RCCL emits the
  same INFO traces as NCCL and the AWS-OFI-NCCL hook prints its setup.
* **Cold start.** Loading large model weights from Lustre takes
  several minutes. The connection-info banner is printed *before*
  model loading begins, so the SSH tunnel can be opened in parallel.
* **`#SBATCH --environment` is discouraged on Alps** (CSCS docs note
  it as experimental). We use `--environment` on the workload `srun`
  only.

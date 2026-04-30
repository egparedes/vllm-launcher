# vLLM OpenAI server for GLM-5.1 on CSCS Alps

A small, layered set of scripts to spin up a multi-node, multi-accelerator
vLLM OpenAI-compatible API server for `zai-org/GLM-5.1-FP8` (744 B MoE,
native FP8) on **CSCS Alps**, on either **NVIDIA GH200** or **AMD MI300A**
nodes. Container concerns are described declaratively in **EDF** files
(Container Engine); SLURM / vLLM concerns live in the bash launcher.

## Layout

```
vllm-glm51/
├── README.md
├── submit.sh                    # user wrapper: picks platform, exports EDF_PATH, sbatchs
├── vllm-serve.sbatch            # platform-agnostic launcher (rendezvous + per-rank vllm serve)
├── debug-shell.sh               # wrapper: allocate node, start ssh-hooked container
├── debug-shell.sbatch           # the sbatch invoked by debug-shell.sh
├── prefetch.sh                  # login-node helper: pre-stage weights + container images
├── edf/
│   ├── vllm-common.toml         # base: mounts, hooks, baseline env (no image)
│   ├── vllm-gh200.toml          # inherits common + cuda12 hook variant + image
│   ├── vllm-mi300a.toml         # inherits common + rocm6 hook variant + ROCm env + image
│   ├── vllm-shell-gh200.toml    # inherits gh200 + Dropbear SSH hook
│   └── vllm-shell-mi300a.toml   # inherits mi300a + Dropbear SSH hook
├── platforms/
│   ├── nvidia-gh200.env         # SBATCH directives + topology + EDF name
│   └── amd-mi300a.env           # same shape for AMD
├── config/
│   └── glm-5.1.env              # vLLM CLI flags (recipe args, served-model-name, MTP, ...)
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
   carries everything cross-platform; `vllm-gh200.toml` and
   `vllm-mi300a.toml` inherit and add platform-specific bits;
   `vllm-shell-*.toml` inherit a runtime EDF and add only the SSH
   hook. Mounts and `[env]` from base EDFs are appended, not
   overwritten.
3. **Reusable for interactive debugging.**
   `srun --environment=vllm-gh200 --pty bash` for a quick poke,
   `./debug-shell.sh --platform=nvidia-gh200` for VS Code Remote-SSH.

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

|              | GH200            | MI300A           |
|--------------|------------------|------------------|
| Memory/node  | 4 × 96 GB        | 4 × 128 GB unified |
| Default nodes| **4**            | **2**            |
| TP / PP      | 4 / 4            | 4 / 2            |
| Total HBM    | 1.5 TB           | 1 TB             |
| Weights/rank | ≈46 GB           | ≈93 GB           |
| KV-cache headroom | comfortable | tight; bump to 3–4 nodes for high concurrency |

Override with `./submit.sh --platform=amd-mi300a --nodes=4`.

## Quickstart

```bash
# 1. (Once, from a login node) pre-stage weights and (optionally) the container image
./prefetch.sh --image-only=nvidia      # if you're targeting GH200
./prefetch.sh --weights-only           # always

# 2. Submit
export SCRATCH=/capstor/scratch/cscs/$USER
./submit.sh --platform=nvidia-gh200 --account=<proj>
# ... or
./submit.sh --platform=amd-mi300a --nodes=4 --time=04:00:00 --account=<proj>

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
per recipe feature so a regression is visible:

| Test | Verifies |
|---|---|
| `reasoning_parser` | `--reasoning-parser glm45` populates `reasoning_content` |
| `tool_calling` | `--tool-call-parser glm47` populates `tool_calls` with valid JSON args |
| `prefix_cache` | `--enable-prefix-caching` hit counter increments on repeated prefix |
| `mtp_speculative` | MTP `vllm:spec_decode_*` counters show non-zero accepted tokens |
| `throughput` | end-to-end tok/s on a 256-token completion (informational) |

Tests degrade gracefully with `WARN` if the corresponding metric or
field is missing (e.g. across vLLM versions where metric names shift),
and exit code is the count of *hard* failures only. See
`client/README.md` for full options.

## Interactive debugging — VS Code Remote-SSH attach

`./debug-shell.sh` allocates a single node and starts a long-running
container with the Dropbear SSH hook enabled. The hook listens on port
15263 (override with `--ssh-port=`).

```bash
./debug-shell.sh --platform=nvidia-gh200 --account=<proj> --time=02:00:00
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
* **VS Code Remote-SSH needs `scp` inside the container.** The
  vllm-openai image does not ship `scp` by default; if VS Code
  attach hangs at "Setting up VS Code Server", attach via plain ssh
  first and `apt-get install -y openssh-client` once. For a permanent
  fix, build a derived image with `openssh-client` baked in.

For a *non*-attached interactive shell (no VS Code, no tunneling), just
use the runtime EDF directly:

```bash
srun -A <proj> --environment=vllm-gh200 --pty bash
```

## Recipe features enabled

From `vllm-project/recipes` GLM-5.1, set in `config/glm-5.1.env`:

* `--tool-call-parser glm47`
* `--reasoning-parser glm45`
* `--enable-auto-tool-choice`
* `--chat-template-content-format=string`
* `--enable-prefix-caching`
* `--speculative-config '{"method":"mtp","num_speculative_tokens":3}'`

## Resolution order for env vars

Per the EDF spec, in increasing precedence: container image env →
host env → EDF `[env]`. So:

* Set platform-stable defaults in EDF `[env]`.
* Override at submit time with `export VAR=value` before `./submit.sh`.

## Site-specific things to verify on first run

1. **`SCRATCH` is set** before sourcing platform overlays.
2. **EDFs are resolvable.** `submit.sh` and `debug-shell.sh` both
   prepend `./edf` to `EDF_PATH`. Verify with
   `srun --environment=vllm-gh200 --pty bash` interactively.
3. **Container image tags.** Update `image =` in
   `edf/vllm-gh200.toml` / `edf/vllm-mi300a.toml` to whatever's
   actually been pulled to your registry / pre-staged in
   `$SCRATCH/ce-images`.
4. **GRES key.** Some MI300A deployments expose APUs as `apu:4`
   instead of `gpu:4`; override `SBATCH_GRES` in the AMD overlay.
5. **`/dev/kfd` and `/dev/dri` mounts on AMD.** If your site's CE
   auto-binds them, the lines in `vllm-mi300a.toml` are redundant
   but harmless.

## Known-tricky bits

* **AMD multi-node `mp` is less battle-tested than CUDA.** If
  rendezvous hangs, set `NCCL_DEBUG=INFO` on the host
  (`export NCCL_DEBUG=INFO` before `./submit.sh`) — RCCL emits the
  same INFO traces as NCCL and the AWS-OFI-NCCL hook prints its setup.
* **MoE expert balancing.** GLM-5.1's MoE means PP layer counts may
  not divide evenly. vLLM auto-balances; PP=3 is slightly less
  efficient than PP=2 or PP=4.
* **Cold start.** Loading 744 GB of FP8 weights from Lustre takes
  several minutes. The connection-info banner is printed *before*
  model loading begins, so the SSH tunnel can be opened in parallel.
* **`#SBATCH --environment` is discouraged on Alps** (CSCS docs note
  it as experimental). We use `--environment` on the workload `srun`
  only.

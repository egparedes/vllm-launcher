# Agent guidance for alps-vllm-launcher

See `README.md` for architecture, layout, quickstart, and site-specific setup.
This file covers the invariants an AI agent needs to avoid breaking things.

## Verification

There is no automated test suite. The check for every change to `.sh` / `.sbatch` files is:

```bash
shellcheck -S warning submit.sh debug-shell.sh vllm-serve.sbatch debug-shell.sbatch
```

The baseline has four pre-existing warnings (SC2011 ×2, SC2154 ×2). A correct change introduces zero new warnings. Suppress unavoidable new warnings with a scoped `# shellcheck disable=SCxxxx` directive on the preceding line — never at file level.

For `.env` files: `bash -n configs/<model>/model.env` and `bash -n configs/<model>/<platform>/platform.env`.

## What is and isn't model/platform-specific

**Generic (never touch for a new model or platform):**
`submit.sh`, `vllm-serve.sbatch`, `debug-shell.sh`, `debug-shell.sbatch`, `edf/vllm-common.toml`

**Model/platform-specific (where all new work goes):**
`configs/<model>/model.env`, `configs/<model>/<platform>/platform.env`, `configs/<model>/<platform>/edf/`

## Env file contract

Both wrapper scripts (`submit.sh`, `debug-shell.sh`) source `platform.env` then
`model.env` directly before calling `sbatch --export=ALL`. This means:

- `SBATCH_*` variables from `platform.env` are in scope to build the sbatch
  command line, but are **not exported** and do not reach the job.
- `VLLM_*` variables marked `export` in either env file are in the wrapper's
  environment and flow through `--export=ALL` into the job, and from there
  into the container via `srun` environment inheritance.

`vllm-serve.sbatch` and `debug-shell.sbatch` source no files. They consume
`VLLM_*` purely from the inherited environment. The only exception is
`VLLM_MASTER_ADDR`, which `vllm-serve.sbatch` computes at job time and exports.

**Variable ownership:**
- `SBATCH_*` — plain assignments in `platform.env`; consumed by the wrapper
  scripts only. Never `export` these.
- Container-bound `VLLM_*` — declared with `export` in `platform.env` or
  `model.env`. The `export` is the contract; if it's missing the var won't
  reach the container.

**To inject an arbitrary variable into the container** (e.g. a debug flag),
add an `export` line in the relevant env file — no changes to generic scripts
needed:

```bash
# In platform.env or model.env:
export NCCL_DEBUG=INFO
```

## EDF rules

- `edf/vllm-common.toml` — cross-platform base; mounts, hooks, baseline `[env]`. Edits here affect all platforms.
- Per-platform `edf/vllm.toml` inherits `vllm-common` and adds the image and the `aws_ofi_nccl` variant annotation.
- `edf/vllm-shell.toml` inherits the platform `vllm.toml` and adds only the Dropbear SSH hook.
- **Do not edit `image =` lines manually.** `prefetch.sh` rewrites them automatically after staging a `.sqsh` file.
- EDF `[env]` entries resolve from the **host** environment (the srun process), not from other `[env]` entries. Variables must be exported (in an env file or a sbatch script) before `srun` is called to be visible inside the container.

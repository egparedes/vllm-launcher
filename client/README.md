# Smoke test client

`smoke_test.py` is a single-file Python script that verifies a deployed
vLLM OpenAI-compatible server end-to-end and probes each enabled server
feature individually so a regression in any of them is visible.

## What it checks

| Test               | Pass condition                                                  |
|:------------------ | --------------------------------------------------------------- |
| `health`           | `GET /health` returns 200                                       |
| `list_models`      | `--served-model-name` appears in `/v1/models`                   |
| `simple_chat`      | Non-streaming completion returns expected text                  |
| `streaming`        | At least one SSE chunk arrives with content                     |
| `reasoning_parser` | Response contains `reasoning_content` (if reasoning parser active) |
| `tool_calling`     | Response has `tool_calls`, args parse as JSON (if tool-call parser active) |
| `prefix_cache`     | `vllm:prefix_cache_*` hit counter increments on repeated prefix |
| `mtp_speculative`  | `vllm:spec_decode_*` shows non-zero accepted draft tokens       |
| `throughput`       | Reports tokens/s on a 256-token completion (informational)      |

The reasoning, tool-calling, prefix-cache and MTP tests degrade gracefully:
if the corresponding metric is absent or the parser didn't fire, the test
prints a `WARN:` and the suite still returns success. Hard failures are
reserved for "the server says it's doing X but the result is malformed",
which means there's a real bug to investigate.

## Running it

The script uses [PEP 723 inline metadata][pep723] and `uv` so dependencies
are managed per-script. From a login node (or your laptop after SSH
tunneling):

```bash
# direct invocation via the uv shebang
./smoke_test.py --base-url http://nidNNNNNN:8000

# or, if uv isn't on $PATH yet
uv run smoke_test.py --base-url http://localhost:8000
```

[pep723]: https://peps.python.org/pep-0723/

Useful flags:

```bash
# Run only specific tests
./smoke_test.py --only mtp_speculative --only throughput

# Override the auto-detected model name
./smoke_test.py --model my-served-model-name

# Bigger timeout for cold-start / slow cluster
./smoke_test.py --timeout 600
```

Exit code is the number of hard failures (warnings don't count).

## SSH-tunnel reminder

To reach a compute node from your laptop:

```bash
ssh -L 8000:nidNNNNNN:8000 <login_node>
./smoke_test.py --base-url http://localhost:8000
```

The compute-node hostname is printed in the sbatch `.out` file on startup.

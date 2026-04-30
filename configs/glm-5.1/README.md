# GLM 5.1

GLM-5.1 is a Mixture-of-Experts model from Zhipu AI, series successor to GLM-4.

## Links

- **Model description card:** https://huggingface.co/zai-org/GLM-5.1-FP8
- **FP8 weights** (default, ~744 GB): `zai-org/GLM-5.1-FP8`
- **BF16 weights** (~1.5 TB): `zai-org/GLM-5.1`
- **vllm-project recipe:** https://github.com/vllm-project/recipes/tree/main/examples/glm-5.1

## Default node budget per platform

|                     | GH200                 | MI300A                  |
|---------------------|-----------------------|-------------------------|
| Memory/node         | 4 × 96 GB             | 4 × 128 GB unified      |
| Default nodes       | **4**                 | **2**                   |
| TP / PP             | 4 / 4                 | 4 / 2                   |
| Total HBM           | 1.5 TB                | 1 TB                    |
| FP8 weights/rank    | ≈46 GB                | ≈93 GB                  |
| KV-cache headroom   | comfortable           | tight — bump to 3–4 nodes for high concurrency |

Override defaults with `./submit.sh --model=glm-5.1 --platform=<platform> --nodes=<n>`.

## Recipe features enabled

Set in `glm-5.1.env`, following the official vllm-project recipe:

- `--tool-call-parser glm47` — GLM-4.7-style tool-call parsing
- `--reasoning-parser glm45` — GLM-4.5-style reasoning trace in `reasoning_content`
- `--enable-auto-tool-choice` — model decides when to invoke tools
- `--chat-template-content-format=string`
- `--enable-prefix-caching` — major win for repeated system prompts
- `--speculative-config '{"method":"mtp","num_speculative_tokens":3}'` — MTP speculative decoding (typically 1.5–2× tokens/s on agentic workloads; disable under extreme concurrency)
- `--max-model-len 131072` — 128 k context window

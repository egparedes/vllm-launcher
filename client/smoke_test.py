#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "openai>=1.55.0",
#     "httpx>=0.27.0",
#     "typer>=0.15.0",
# ]
# ///
"""End-to-end smoke test for a vLLM OpenAI-compatible server.

Verifies the deployment end-to-end and probes each enabled server feature:

  * /health and /v1/models reachable
  * basic and streaming chat completion
  * --reasoning-parser (any)     -> response has `reasoning_content`
  * --tool-call-parser (any)     -> tool_calls populated, args parse as JSON
  * --enable-prefix-caching      -> hit counter increments on second request
  * MTP speculative decoding     -> /metrics shows accepted draft tokens
  * end-to-end throughput        -> tokens/s on a 256-token completion

Run from anywhere that can reach the API (login node, your laptop after
SSH-tunneling, etc.):

    ./smoke_test.py --base-url http://nidNNNNNN:8000
    ./smoke_test.py --base-url http://localhost:8000   # via tunnel

The model name is auto-detected from /v1/models unless --model is given.

Exit code is the number of failed tests. WARN-level findings (parser
inactive, metric missing) do not count as failures — they print but
return zero so the suite stays usable across vLLM versions.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Annotated, Any, Callable, Optional

import httpx
import typer
from openai import OpenAI
from rich import print as rprint
from rich.console import Console
from rich.markup import escape

err_console = Console(stderr=True)


# ---------------------------------------------------------------------------
# Tiny test runner — no pytest dep; each test returns a detail string and
# raises on hard failure.
# ---------------------------------------------------------------------------
@dataclass
class TestRun:
    name: str
    ok: bool
    detail: str = ""
    elapsed: float = 0.0


@dataclass
class Suite:
    base_url: str
    model: str
    timeout: float = 180.0
    runs: list[TestRun] = field(default_factory=list)
    _client: OpenAI = field(init=False)
    _http: httpx.Client = field(init=False)

    def __post_init__(self) -> None:
        self._client = OpenAI(
            base_url=f"{self.base_url}/v1",
            api_key="not-needed",
            timeout=self.timeout,
        )
        self._http = httpx.Client(base_url=self.base_url, timeout=self.timeout)

    @property
    def client(self) -> OpenAI:
        return self._client

    @property
    def http(self) -> httpx.Client:
        return self._http

    def run(self, name: str, fn: Callable[[Suite], str | None]) -> None:
        t0 = time.perf_counter()
        try:
            detail = fn(self) or ""
            elapsed = time.perf_counter() - t0
            is_warn = detail.startswith("WARN")
            self.runs.append(TestRun(name, ok=True, detail=detail, elapsed=elapsed))
            mark = "[yellow]⚠[/yellow]" if is_warn else "[green]✔[/green]"
            rprint(f"  {mark} {name}  ({elapsed:.2f}s)")
            if detail:
                for line in detail.splitlines():
                    rprint(f"    {escape(line)}")
        except Exception as e:
            elapsed = time.perf_counter() - t0
            self.runs.append(TestRun(name, ok=False, detail=repr(e), elapsed=elapsed))
            rprint(f"  [red]✘[/red] {name}  ({elapsed:.2f}s)")
            rprint(f"    [red dim]{escape(repr(e))}[/red dim]")


# ---------------------------------------------------------------------------
# Reachability
# ---------------------------------------------------------------------------
def test_health(s: Suite) -> str:
    r = s.http.get("/health")
    r.raise_for_status()
    return f"GET /health -> {r.status_code}"


def test_list_models(s: Suite) -> str:
    models = s.client.models.list()
    ids = [m.id for m in models.data]
    if s.model not in ids:
        raise AssertionError(f"served model {s.model!r} not in {ids}")
    return f"served models: {ids}"


# ---------------------------------------------------------------------------
# Chat completion (non-streaming + streaming)
# ---------------------------------------------------------------------------
def test_simple_chat(s: Suite) -> str:
    resp = s.client.chat.completions.create(
        model=s.model,
        messages=[{"role": "user", "content": "Reply with exactly: OK"}],
        max_tokens=8,
        temperature=0.0,
    )
    text = (resp.choices[0].message.content or "").strip()
    if "OK" not in text:
        raise AssertionError(f"expected 'OK' in response, got {text!r}")
    return f"completion: {text!r}"


def test_streaming(s: Suite) -> str:
    chunks: list[str] = []
    stream = s.client.chat.completions.create(
        model=s.model,
        messages=[{"role": "user",
                   "content": "Count from 1 to 5, just the digits separated by commas."}],
        max_tokens=32,
        temperature=0.0,
        stream=True,
    )
    for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            chunks.append(delta)
    if not chunks:
        raise AssertionError("no chunks received")
    full = "".join(chunks)
    return f"{len(chunks)} chunks, {len(full)} chars: {full[:60]!r}"


# ---------------------------------------------------------------------------
# Server features (gracefully degrade when not configured)
# ---------------------------------------------------------------------------
def test_reasoning_parser(s: Suite) -> str:
    """If --reasoning-parser is active, the response should include reasoning_content."""
    resp = s.client.chat.completions.create(
        model=s.model,
        messages=[{
            "role": "user",
            "content": (
                "If a train travels 60 km in 45 minutes, what is its "
                "speed in km/h? Think step by step."
            ),
        }],
        max_tokens=512,
        temperature=0.0,
    )
    # `reasoning_content` is a vLLM extension; reach via model_dump so we
    # don't depend on the openai SDK adding it as a typed attribute.
    raw = resp.model_dump()
    msg = raw["choices"][0]["message"]
    reasoning = msg.get("reasoning_content")
    content = (msg.get("content") or "").strip()
    if not reasoning:
        return (
            "WARN: no reasoning_content field returned — reasoning parser "
            "may be inactive, or the model didn't emit reasoning "
            "for this prompt.\n"
            f"  content excerpt: {content[:120]!r}"
        )
    return (
        f"reasoning_content: {len(reasoning)} chars\n"
        f"final answer: {content[:120]!r}"
    )


def test_tool_calling(s: Suite) -> str:
    """If --tool-call-parser + --enable-auto-tool-choice are active, the model should invoke tools."""
    tools: list[dict[str, Any]] = [{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "unit": {"type": "string",
                             "enum": ["celsius", "fahrenheit"]},
                },
                "required": ["city"],
            },
        },
    }]
    resp = s.client.chat.completions.create(
        model=s.model,
        messages=[{"role": "user",
                   "content": "What is the current weather in Lugano? Use the tool."}],
        tools=tools,
        tool_choice="auto",
        max_tokens=256,
        temperature=0.0,
    )
    msg = resp.choices[0].message
    if not msg.tool_calls:
        return (f"WARN: no tool_calls in response — tool-call parser may be "
                f"inactive.\n  content: {(msg.content or '')[:120]!r}")
    tc = msg.tool_calls[0]
    name = tc.function.name
    try:
        args = json.loads(tc.function.arguments)
    except json.JSONDecodeError as e:
        raise AssertionError(
            f"tool args not valid JSON: {tc.function.arguments!r} ({e})"
        ) from e
    if name != "get_weather":
        raise AssertionError(f"unexpected function name: {name!r}")
    if "city" not in args:
        raise AssertionError(f"tool args missing 'city': {args}")
    return f"called {name}({args})"


# ---------------------------------------------------------------------------
# /metrics scraping
# ---------------------------------------------------------------------------
# Prometheus exposition format:
#   metric_name{label="x"} 42.0 1234567890
# The optional {labels} block, optional _total suffix on counters, and
# optional trailing timestamp all need to be permitted.
_PROM_LINE_RE = re.compile(
    r"^(?P<name>vllm:[a-zA-Z0-9_:]+?)(?:_total)?"
    r"(?:\{[^}]*\})?\s+(?P<val>[\d.eE+-]+)(?:\s+\d+)?\s*$",
    re.MULTILINE,
)


def _scrape_metrics(s: Suite, prefix: str) -> dict[str, float]:
    r = s.http.get("/metrics")
    r.raise_for_status()
    out: dict[str, float] = {}
    for m in _PROM_LINE_RE.finditer(r.text):
        name = m.group("name")
        if not name.startswith(prefix):
            continue
        # Sum over labelsets so we get totals regardless of label cardinality.
        out[name] = out.get(name, 0.0) + float(m.group("val"))
    return out


def test_mtp_speculative(s: Suite) -> str:
    """MTP draft tokens should be generated and at least some accepted."""
    before = _scrape_metrics(s, "vllm:spec_decode_")
    if not before:
        return ("WARN: no vllm:spec_decode_* counters on /metrics — MTP may "
                "not be enabled or this build uses different metric names. "
                "Check server log for 'Speculative metrics' lines.")
    s.client.chat.completions.create(
        model=s.model,
        messages=[{"role": "user",
                   "content": "Write a 200-word essay about the Swiss Alps."}],
        max_tokens=300,
        temperature=0.7,
    )
    after = _scrape_metrics(s, "vllm:spec_decode_")
    diff = {k: after.get(k, 0.0) - before.get(k, 0.0) for k in after}
    drafts = diff.get("vllm:spec_decode_num_draft_tokens", 0.0)
    accepted = diff.get("vllm:spec_decode_num_accepted_tokens", 0.0)
    if drafts <= 0:
        raise AssertionError(
            f"no draft tokens generated during request; deltas: {diff}"
        )
    rate = accepted / drafts
    return (
        f"draft_tokens={int(drafts)} accepted={int(accepted)} "
        f"acceptance_rate={rate:.1%}\n"
        f"all spec_decode deltas: {{ "
        + ", ".join(f"{k.split(':')[1]}={v:g}" for k, v in diff.items())
        + " }"
    )


def test_prefix_cache(s: Suite) -> str:
    """--enable-prefix-caching: a repeated prefix should hit the cache."""
    before = _scrape_metrics(s, "vllm:prefix_cache_")
    if not before:
        return ("WARN: no vllm:prefix_cache_* counters on /metrics — prefix "
                "caching may not be enabled, or this build uses different "
                "metric names.")
    long_system = (
        "You are a helpful assistant. " * 100
        + "\nFollow these rules carefully and respond concisely."
    )
    msgs: list[dict[str, str]] = [
        {"role": "system", "content": long_system},
        {"role": "user", "content": "Say hi."},
    ]
    # First request — populates the cache.
    s.client.chat.completions.create(
        model=s.model, messages=msgs, max_tokens=8, temperature=0.0,
    )
    mid = _scrape_metrics(s, "vllm:prefix_cache_")
    # Second request with the same system prefix.
    s.client.chat.completions.create(
        model=s.model,
        messages=[*msgs[:1], {"role": "user", "content": "Say hello."}],
        max_tokens=8, temperature=0.0,
    )
    after = _scrape_metrics(s, "vllm:prefix_cache_")
    hits_key = next((k for k in after if "hit" in k.lower()), None)
    queries_key = next((k for k in after if "quer" in k.lower()
                        or "lookup" in k.lower()), None)
    if not hits_key:
        return f"WARN: no obvious hit counter; available: {sorted(after.keys())}"
    hits_delta = after[hits_key] - mid.get(hits_key, 0.0)
    if hits_delta <= 0:
        raise AssertionError(
            f"second request didn't increment {hits_key} "
            f"(before={mid.get(hits_key, 0)}, after={after[hits_key]})"
        )
    detail = f"{hits_key} +{hits_delta:g} on second request"
    if queries_key:
        q_delta = after[queries_key] - mid.get(queries_key, 0.0)
        if q_delta:
            detail += f"  ({hits_delta / q_delta:.1%} of {queries_key} delta)"
    return detail


# ---------------------------------------------------------------------------
# Throughput
# ---------------------------------------------------------------------------
def test_throughput(s: Suite) -> str:
    n_tokens = 256
    t0 = time.perf_counter()
    resp = s.client.chat.completions.create(
        model=s.model,
        messages=[{"role": "user",
                   "content": "Continue the story: It was a dark and stormy night..."}],
        max_tokens=n_tokens,
        temperature=0.7,
    )
    elapsed = time.perf_counter() - t0
    completion = resp.usage.completion_tokens if resp.usage else 0
    tps = completion / elapsed if elapsed else 0.0
    out = (resp.choices[0].message.content or "")[:80]
    return (f"{completion} tokens in {elapsed:.2f}s = {tps:.1f} tok/s "
            f"(end-to-end, includes network)\n"
            f"  excerpt: {out!r}...")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
TESTS: list[tuple[str, Callable[[Suite], str | None]]] = [
    ("health",            test_health),
    ("list_models",       test_list_models),
    ("simple_chat",       test_simple_chat),
    ("streaming",         test_streaming),
    ("reasoning_parser",  test_reasoning_parser),
    ("tool_calling",      test_tool_calling),
    ("prefix_cache",      test_prefix_cache),
    ("mtp_speculative",   test_mtp_speculative),
    ("throughput",        test_throughput),
]

_TEST_NAMES = ", ".join(n for n, _ in TESTS)


def main(
    base_url: Annotated[str, typer.Option(
        help="API base URL (without /v1).",
    )] = "http://localhost:8000",
    model: Annotated[Optional[str], typer.Option(
        help="Served model name. Auto-detected from /v1/models if omitted.",
    )] = None,
    timeout: Annotated[float, typer.Option(
        help="Per-request timeout in seconds.",
    )] = 180.0,
    only: Annotated[Optional[list[str]], typer.Option(
        "--only",
        help=f"Run only this test (repeatable). Available: {_TEST_NAMES}",
    )] = None,
) -> None:
    """End-to-end smoke test for a vLLM OpenAI-compatible server.

    Exit code is the number of hard failures (WARN findings don't count).
    """
    base_url = base_url.rstrip("/")

    if not model:
        try:
            r = httpx.get(f"{base_url}/v1/models", timeout=timeout)
            r.raise_for_status()
            data = r.json().get("data", [])
            if not data:
                err_console.print("[red]ERROR:[/red] /v1/models returned no models")
                raise typer.Exit(1)
            model = data[0]["id"]
            rprint(f"Auto-detected model: [cyan]{escape(model)}[/cyan]")
        except typer.Exit:
            raise
        except Exception as exc:
            err_console.print(
                f"[red]ERROR:[/red] could not auto-detect model "
                f"from {base_url}/v1/models: {escape(str(exc))}"
            )
            raise typer.Exit(1)

    selected = TESTS if not only else [(n, f) for n, f in TESTS if n in only]
    if only and not selected:
        err_console.print(f"[red]ERROR:[/red] no tests match --only={only}")
        raise typer.Exit(2)

    s = Suite(base_url=base_url, model=model, timeout=timeout)
    rprint(f"Smoke testing [bold]{escape(s.base_url)}/v1[/bold]"
           f"  (model=[cyan]{escape(s.model)}[/cyan])")
    rprint()
    for name, fn in selected:
        s.run(name, fn)

    failed = sum(1 for r in s.runs if not r.ok)
    warned = sum(1 for r in s.runs if r.ok and r.detail.startswith("WARN"))
    passed = len(s.runs) - failed - warned

    rprint()
    if failed:
        rprint(f"[red]{passed} passed, {warned} warned, {failed} failed "
               f"(of {len(s.runs)})[/red]")
    elif warned:
        rprint(f"[yellow]{passed} passed, {warned} warned, {failed} failed "
               f"(of {len(s.runs)})[/yellow]")
    else:
        rprint(f"[green]{passed} passed, {warned} warned, {failed} failed "
               f"(of {len(s.runs)})[/green]")

    raise typer.Exit(failed)


if __name__ == "__main__":
    typer.run(main)

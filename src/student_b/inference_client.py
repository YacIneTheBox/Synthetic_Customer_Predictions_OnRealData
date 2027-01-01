"""Async OpenAI-compatible inference client supporting local Ollama and Colab vLLM."""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import yaml

from src.shared.paths import CONFIGS_DIR

DEFAULT_MODELS_CONFIG = CONFIGS_DIR / "models.yaml"
_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class InferenceRequest:
    messages: list[dict[str, str]]
    metadata: dict[str, Any] = field(default_factory=dict)
    temperature: float | None = None
    max_tokens: int | None = None
    json_mode: bool = True
    logprobs: bool = False


@dataclass(frozen=True)
class InferenceResponse:
    model_name: str
    model_size_b: float
    provider_model_id: str
    raw_text: str
    parsed_json: dict[str, Any] | None
    parse_ok: bool
    latency_ms: float
    logprobs: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


def load_models_config(path: Path | None = None) -> dict[str, Any]:
    cfg_path = path or DEFAULT_MODELS_CONFIG
    with cfg_path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def extract_json_object(text: str) -> dict[str, Any] | None:
    if not text:
        return None
    stripped = text.strip()
    candidates = [stripped]
    fenced = _FENCED_JSON_RE.search(stripped)
    if fenced:
        candidates.append(fenced.group(1).strip())
    start, end = stripped.find("{"), stripped.rfind("}")
    if 0 <= start < end:
        candidates.append(stripped[start : end + 1])

    for candidate in candidates:
        try:
            obj = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


class AsyncInferenceClient:
    def __init__(
        self,
        model_key: str,
        backend: str = "local_ollama",
        base_url: str | None = None,
        max_concurrency: int | None = None,
        config_path: Path | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        cfg = load_models_config(config_path)
        if backend not in cfg["backends"]:
            raise ValueError(f"Unknown backend {backend!r}. Available: {sorted(cfg['backends'])}.")
        if model_key not in cfg["models"]:
            raise ValueError(f"Unknown model_key {model_key!r}. Available: {sorted(cfg['models'])}.")

        defaults = cfg["defaults"]
        backend_cfg = cfg["backends"][backend]
        model_cfg = cfg["models"][model_key]

        self.model_name: str = model_cfg["model_name"]
        self.model_size_b: float = float(model_cfg["model_size_b"])
        self.provider_model_id: str = model_cfg["provider_ids"][backend]
        self.backend = backend
        self.base_url = (base_url or backend_cfg["base_url"]).rstrip("/")
        self.api_key = backend_cfg["api_key"]
        self.timeout_s = float(backend_cfg["timeout_s"])
        self.max_concurrency = int(max_concurrency or backend_cfg["max_concurrency"])
        self.default_temperature = float(defaults["temperature"])
        self.default_max_tokens = int(defaults["max_tokens"])
        self.max_retries = int(defaults["max_retries"])
        self._transport = transport

    def _build_payload(self, req: InferenceRequest) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.provider_model_id,
            "messages": req.messages,
            "temperature": self.default_temperature if req.temperature is None else req.temperature,
            "max_tokens": self.default_max_tokens if req.max_tokens is None else req.max_tokens,
        }
        if req.json_mode:
            payload["response_format"] = {"type": "json_object"}
        if req.logprobs:
            payload["logprobs"] = True
            payload["top_logprobs"] = 5
        return payload

    async def _send_one(
        self,
        http_client: httpx.AsyncClient,
        sem: asyncio.Semaphore,
        req: InferenceRequest,
    ) -> InferenceResponse:
        payload = self._build_payload(req)
        async with sem:
            t0 = time.perf_counter()
            last_error: str | None = None
            for attempt in range(self.max_retries + 1):
                try:
                    resp = await http_client.post("/chat/completions", json=payload)
                    if resp.status_code >= 500:
                        raise httpx.HTTPStatusError(
                            f"Server error {resp.status_code}",
                            request=resp.request,
                            response=resp,
                        )
                    resp.raise_for_status()
                    data = resp.json()
                    choice = data["choices"][0]
                    raw_text = choice["message"].get("content") or ""
                    parsed = extract_json_object(raw_text) if req.json_mode else None
                    parse_ok = parsed is not None if req.json_mode else True
                    return InferenceResponse(
                        model_name=self.model_name,
                        model_size_b=self.model_size_b,
                        provider_model_id=self.provider_model_id,
                        raw_text=raw_text,
                        parsed_json=parsed,
                        parse_ok=parse_ok,
                        latency_ms=(time.perf_counter() - t0) * 1000.0,
                        logprobs=choice.get("logprobs"),
                        metadata=dict(req.metadata),
                    )
                except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
                    last_error = str(exc)
                    # Only retry transient network / 5xx errors.
                    retryable = isinstance(exc, httpx.RequestError) or (
                        isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code >= 500
                    )
                    if retryable and attempt < self.max_retries:
                        await asyncio.sleep(0.2 * (attempt + 1))
                        continue
                    break

            return InferenceResponse(
                model_name=self.model_name,
                model_size_b=self.model_size_b,
                provider_model_id=self.provider_model_id,
                raw_text="",
                parsed_json=None,
                parse_ok=False,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                metadata=dict(req.metadata),
                error=last_error,
            )

    async def complete(self, req: InferenceRequest) -> InferenceResponse:
        return (await self.run_batch([req]))[0]

    async def run_batch(self, requests: list[InferenceRequest]) -> list[InferenceResponse]:
        if not requests:
            return []
        sem = asyncio.Semaphore(self.max_concurrency)
        headers = {"Authorization": f"Bearer {self.api_key}"}
        async with httpx.AsyncClient(
            base_url=self.base_url,
            headers=headers,
            timeout=self.timeout_s,
            transport=self._transport,
        ) as http_client:
            tasks = [self._send_one(http_client, sem, req) for req in requests]
            return list(await asyncio.gather(*tasks))


async def _run_benchmark(backend: str, models: list[str], n: int) -> None:
    prompt = (
        'You are simulating a retail customer. Respond ONLY with valid JSON: '
        '{"pred_visit": 0 or 1, "pred_conversion": 0 or 1}. '
        "A customer who last bought 3 months ago receives a Men's collection e-mail. Decide."
    )
    requests = [
        InferenceRequest(messages=[{"role": "user", "content": prompt}], metadata={"i": i})
        for i in range(n)
    ]
    for model_key in models:
        client = AsyncInferenceClient(model_key=model_key, backend=backend)
        t0 = time.perf_counter()
        responses = await client.run_batch(requests)
        wall_s = time.perf_counter() - t0
        ok_rate = sum(r.parse_ok for r in responses) / len(responses)
        mean_lat = sum(r.latency_ms for r in responses) / len(responses)
        print(
            f"[{backend}] {client.model_name} ({client.provider_model_id}): "
            f"n={n}, parse_ok={ok_rate:.0%}, mean_latency={mean_lat:.1f}ms, "
            f"wall={wall_s:.2f}s, throughput={n / max(wall_s, 1e-6):.2f} req/s"
        )
        errors = [r.error for r in responses if r.error]
        if errors:
            print(f"  sample error: {errors[0]}")
        elif responses:
            print(f"  sample output: {responses[0].parsed_json}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark / smoke-test inference backend.")
    parser.add_argument("--backend", default="local_ollama", choices=["local_ollama", "colab_vllm"])
    parser.add_argument("--models", nargs="+", default=["qwen2.5-3b", "qwen2.5-7b"])
    parser.add_argument("--n", type=int, default=3)
    args = parser.parse_args()
    asyncio.run(_run_benchmark(args.backend, args.models, args.n))


if __name__ == "__main__":
    main()

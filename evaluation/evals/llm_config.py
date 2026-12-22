"""Global LLM provider config and shared judge/generator helpers for all evals."""

import asyncio
import os
import time
from typing import Any

import httpx
from deepeval.models import DeepEvalBaseLLM
from groq import RateLimitError

from app.aws import answer as groq_answer, get_groq_client
from app.config import settings

# Single global config shared with the main app (.env: LLM_PROVIDER=ollama|groq).
# Can also be overridden per command with env var EVAL_PROVIDER=ollama|groq.
GROQ_JUDGE_MODEL = "openai/gpt-oss-120b"
OLLAMA_URL = settings().ollama_url
OLLAMA_MODEL = settings().ollama_model


def get_provider(override: str | None = None) -> str:
    provider = (
        override or os.getenv("EVAL_PROVIDER") or settings().llm_provider
    ).strip().lower()
    if provider not in ("ollama", "groq"):
        raise ValueError(f"Unsupported LLM provider '{provider}'. Use 'ollama' or 'groq'.")
    return provider


def _with_groq_retry(fn):
    for attempt in range(6):
        try:
            return fn()
        except RateLimitError:
            if attempt == 5:
                raise
            wait = 3 * 2**attempt
            print(f"  [Groq 429] retrying in {wait}s...", flush=True)
            time.sleep(wait)


class OllamaJudge(DeepEvalBaseLLM):
    def __init__(self, model: str = OLLAMA_MODEL, url: str = OLLAMA_URL):
        self.url = url
        super().__init__(model=model)

    def load_model(self):
        return httpx.Client(timeout=300.0)

    def get_model_name(self):
        return self.name

    def generate(self, prompt: str, schema=None) -> Any:
        payload: dict[str, Any] = {
            "model": self.name,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": {"temperature": 0},
        }
        if schema is not None:
            payload["format"] = schema.model_json_schema()
        start = time.perf_counter()
        response = self.model.post(self.url, json=payload)
        response.raise_for_status()
        print(f"  [judge:{self.name}] {time.perf_counter() - start:.1f}s", flush=True)
        text = response.json()["message"]["content"]
        return schema.model_validate_json(text) if schema else text

    async def a_generate(self, prompt: str, schema=None) -> Any:
        return await asyncio.to_thread(self.generate, prompt, schema)


class GroqJudge(DeepEvalBaseLLM):
    def __init__(self, model: str = GROQ_JUDGE_MODEL):
        super().__init__(model=model)

    def load_model(self):
        return get_groq_client().with_options(max_retries=2)

    def get_model_name(self):
        return self.name

    def generate(self, prompt: str, schema=None) -> Any:
        kwargs = {"response_format": {"type": "json_object"}} if schema else {}
        start = time.perf_counter()
        response = _with_groq_retry(
            lambda: self.model.chat.completions.create(
                model=self.name,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                **kwargs,
            )
        )
        print(f"  [judge:{self.name}] {time.perf_counter() - start:.1f}s", flush=True)
        text = response.choices[0].message.content
        return schema.model_validate_json(text) if schema else text

    async def a_generate(self, prompt: str, schema=None) -> Any:
        return await asyncio.to_thread(self.generate, prompt, schema)


def build_judge(provider: str | None = None) -> tuple[DeepEvalBaseLLM, str]:
    active = get_provider(provider)
    if active == "ollama":
        return OllamaJudge(OLLAMA_MODEL), OLLAMA_MODEL
    return GroqJudge(GROQ_JUDGE_MODEL), GROQ_JUDGE_MODEL


def get_generator_model(provider: str | None = None) -> str:
    active = get_provider(provider)
    return OLLAMA_MODEL if active == "ollama" else settings().groq_model


def generate_text(
    system_prompt: str, user_prompt: str, provider: str | None = None
) -> str:
    active = get_provider(provider)
    if active == "ollama":
        response = httpx.post(
            OLLAMA_URL,
            json={
                "model": OLLAMA_MODEL,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "stream": False,
                "options": {"temperature": 0.1},
            },
            timeout=300.0,
        )
        response.raise_for_status()
        return response.json()["message"]["content"].strip()
    return _with_groq_retry(
        lambda: groq_answer(user_prompt, system=system_prompt).strip()
    )

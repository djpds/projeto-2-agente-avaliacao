"""
Adaptadores para LLMs. Interface única `generate(system, user) -> (texto, stats)`.

Providers suportados:
    - anthropic (Claude)
    - openai
    - ollama (local, sem key)

Stats incluem tokens estimados e custo quando disponível.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Protocol

import httpx

from src.config import (
    ANTHROPIC_API_KEY,
    ANTHROPIC_MODEL,
    AZURE_OPENAI_API_KEY,
    AZURE_OPENAI_API_VERSION,
    AZURE_OPENAI_DEPLOYMENT_NAME,
    AZURE_OPENAI_ENDPOINT,
    LLM_PROVIDER,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    OPENAI_API_KEY,
    OPENAI_MODEL,
)

logger = logging.getLogger(__name__)


@dataclass
class Resposta:
    texto: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    custo_usd: float | None = None
    modelo: str = ""
    latencia_s: float | None = None


class LLM(Protocol):
    def generate(self, system: str, user: str, max_tokens: int = 600) -> Resposta: ...


class ClaudeLLM:
    def __init__(self, model: str = ANTHROPIC_MODEL) -> None:
        self.model = model

    def generate(self, system: str, user: str, max_tokens: int = 600) -> Resposta:
        import time

        from anthropic import Anthropic

        if not ANTHROPIC_API_KEY:
            raise RuntimeError("ANTHROPIC_API_KEY não configurado.")

        client = Anthropic(api_key=ANTHROPIC_API_KEY)
        t0 = time.perf_counter()
        msg = client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        dt = time.perf_counter() - t0
        texto = "".join(b.text for b in msg.content if hasattr(b, "text"))
        return Resposta(
            texto=texto,
            input_tokens=msg.usage.input_tokens,
            output_tokens=msg.usage.output_tokens,
            modelo=self.model,
            latencia_s=dt,
        )


class OpenAILLM:
    def __init__(self, model: str = OPENAI_MODEL) -> None:
        self.model = model

    def generate(self, system: str, user: str, max_tokens: int = 600) -> Resposta:
        import time

        from openai import OpenAI

        if not OPENAI_API_KEY:
            raise RuntimeError("OPENAI_API_KEY não configurado.")

        client = OpenAI(api_key=OPENAI_API_KEY)
        t0 = time.perf_counter()
        r = client.chat.completions.create(
            model=self.model,
            max_tokens=max_tokens,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        dt = time.perf_counter() - t0
        return Resposta(
            texto=r.choices[0].message.content or "",
            input_tokens=r.usage.prompt_tokens if r.usage else None,
            output_tokens=r.usage.completion_tokens if r.usage else None,
            modelo=self.model,
            latencia_s=dt,
        )


class AzureOpenAILLM:
    """Adaptador para Azure OpenAI. O `model` é o nome do deployment, não do modelo base."""

    def __init__(
        self,
        deployment: str = AZURE_OPENAI_DEPLOYMENT_NAME,
        endpoint: str = AZURE_OPENAI_ENDPOINT,
        api_version: str = AZURE_OPENAI_API_VERSION,
    ) -> None:
        self.model = deployment
        self.endpoint = endpoint
        self.api_version = api_version

    def generate(self, system: str, user: str, max_tokens: int = 600) -> Resposta:
        import time

        from openai import AzureOpenAI

        if not AZURE_OPENAI_API_KEY:
            raise RuntimeError("AZURE_OPENAI_API_KEY não configurado.")
        if not self.endpoint:
            raise RuntimeError("AZURE_OPENAI_ENDPOINT não configurado.")

        client = AzureOpenAI(
            api_key=AZURE_OPENAI_API_KEY,
            azure_endpoint=self.endpoint,
            api_version=self.api_version,
        )
        t0 = time.perf_counter()
        r = client.chat.completions.create(
            model=self.model,
            max_tokens=max_tokens,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        dt = time.perf_counter() - t0
        return Resposta(
            texto=r.choices[0].message.content or "",
            input_tokens=r.usage.prompt_tokens if r.usage else None,
            output_tokens=r.usage.completion_tokens if r.usage else None,
            modelo=self.model,
            latencia_s=dt,
        )


class OllamaLLM:
    def __init__(self, model: str = OLLAMA_MODEL, base_url: str = OLLAMA_BASE_URL) -> None:
        self.model = model
        self.base_url = base_url

    def generate(self, system: str, user: str, max_tokens: int = 600) -> Resposta:
        import time

        t0 = time.perf_counter()
        r = httpx.post(
            f"{self.base_url}/api/chat",
            json={
                "model": self.model,
                "stream": False,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "options": {"num_predict": max_tokens},
            },
            timeout=120,
        )
        r.raise_for_status()
        dt = time.perf_counter() - t0
        data = r.json()
        return Resposta(
            texto=data["message"]["content"],
            modelo=self.model,
            latencia_s=dt,
        )


def get_llm(provider: str | None = None) -> LLM:
    p = (provider or LLM_PROVIDER).lower()
    if p == "anthropic":
        return ClaudeLLM()
    if p == "openai":
        return OpenAILLM()
    if p == "azure":
        return AzureOpenAILLM()
    if p == "ollama":
        return OllamaLLM()
    raise ValueError(f"Provider desconhecido: {p}")

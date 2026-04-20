"""Diagnóstico isolado do Azure OpenAI. Corre fora do Streamlit para apanhar erros sem caches."""
from __future__ import annotations

import sys
from pathlib import Path

_RAIZ = Path(__file__).resolve().parents[1]
if str(_RAIZ) not in sys.path:
    sys.path.insert(0, str(_RAIZ))

from src.config import (  # noqa: E402
    AZURE_OPENAI_API_KEY,
    AZURE_OPENAI_API_VERSION,
    AZURE_OPENAI_DEPLOYMENT_NAME,
    AZURE_OPENAI_ENDPOINT,
)


def mascara(s: str) -> str:
    if not s:
        return "(vazio)"
    if len(s) < 10:
        return "***"
    return f"{s[:6]}...{s[-4:]}"


print("=== Valores lidos do .env ===")
print(f"AZURE_OPENAI_ENDPOINT        = {AZURE_OPENAI_ENDPOINT!r}")
print(f"AZURE_OPENAI_DEPLOYMENT_NAME = {AZURE_OPENAI_DEPLOYMENT_NAME!r}")
print(f"AZURE_OPENAI_API_VERSION     = {AZURE_OPENAI_API_VERSION!r}")
print(f"AZURE_OPENAI_API_KEY         = {mascara(AZURE_OPENAI_API_KEY)}")
print()

from openai import AzureOpenAI  # noqa: E402

client = AzureOpenAI(
    api_key=AZURE_OPENAI_API_KEY,
    azure_endpoint=AZURE_OPENAI_ENDPOINT,
    api_version=AZURE_OPENAI_API_VERSION,
)

print("=== Teste de chamada ===")
print(f"Deployment alvo: {AZURE_OPENAI_DEPLOYMENT_NAME}")
try:
    r = client.chat.completions.create(
        model=AZURE_OPENAI_DEPLOYMENT_NAME,
        max_tokens=20,
        messages=[{"role": "user", "content": "Diz 'ok' em pt-PT."}],
    )
    print("Sucesso!")
    print(f"Resposta: {r.choices[0].message.content!r}")
    print(f"Modelo: {r.model}")
except Exception as e:
    print(f"FALHOU: {type(e).__name__}: {e}")

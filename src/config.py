"""Config partilhada do Projeto 2. Standalone, sem dependência do P1."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
DOCS_DIR = DATA_DIR / "docs"
INDEX_DIR = DATA_DIR / "index"
PROMPTS_DIR = ROOT / "prompts"
EVALS_DIR = ROOT / "evals"

for d in (RAW_DIR, PROCESSED_DIR, DOCS_DIR, INDEX_DIR, EVALS_DIR / "results"):
    d.mkdir(parents=True, exist_ok=True)

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "anthropic").lower()
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1")

# Azure OpenAI. Usa o SDK openai com AzureOpenAI; o "modelo" é o deployment name.
AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY", "")
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT", "")
AZURE_OPENAI_DEPLOYMENT_NAME = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME", "gpt-4o-mini")
AZURE_OPENAI_API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-15-preview")

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "paraphrase-multilingual-MiniLM-L12-v2")

USER_AGENT = os.getenv(
    "USER_AGENT",
    "agente-avaliacao-imobiliaria/0.1 (contacto: exemplo@exemplo.pt)",
)
HTTP_HEADERS = {
    "User-Agent": USER_AGENT,
    "Accept": "application/json",
}

# Onde o cleaning escreve o parquet canónico consumido pelo corpus.
PROCESSED_PATH = PROCESSED_DIR / "habitacao.parquet"

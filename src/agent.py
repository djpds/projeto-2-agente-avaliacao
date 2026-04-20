"""
Orquestrador: query → retrieve → prompt → LLM → resposta com citações.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

from src.config import PROMPTS_DIR
from src.llm import Resposta, get_llm
from src.retrieve import Doc, Retriever

logger = logging.getLogger(__name__)


def carregar_prompt(versao: str = "v2") -> str:
    path = PROMPTS_DIR / f"system_{versao}.txt"
    return path.read_text(encoding="utf-8")


def formatar_contexto(docs: list[Doc]) -> str:
    if not docs:
        return "(Sem factos relevantes encontrados.)"
    linhas = []
    for d in docs:
        linhas.append(
            f"- {d.texto} (doc_id={d.doc_id}, score={d.score:.2f})"
        )
    return "\n".join(linhas)


@dataclass
class Interacao:
    pergunta: str
    resposta: Resposta
    docs: list[Doc]
    prompt_versao: str
    provider: str | None


class Agent:
    def __init__(self, provider: str | None = None, prompt_versao: str = "v2", top_k: int = 6) -> None:
        self.llm = get_llm(provider)
        self.retriever = Retriever(top_k=top_k)
        self.system = carregar_prompt(prompt_versao)
        self.prompt_versao = prompt_versao
        self.provider = provider

    def responder(self, pergunta: str) -> Interacao:
        docs = self.retriever.query(pergunta)
        contexto = formatar_contexto(docs)

        user_msg = (
            "# Factos disponíveis\n\n"
            f"{contexto}\n\n"
            "# Pergunta do utilizador\n\n"
            f"{pergunta}\n"
        )

        if not docs:
            # Fallback antes de bater no LLM: poupa custo.
            resposta = Resposta(
                texto="Não tenho dados suficientes para avaliar.",
                modelo=self.llm.__class__.__name__,
            )
        else:
            resposta = self.llm.generate(self.system, user_msg)

        return Interacao(
            pergunta=pergunta,
            resposta=resposta,
            docs=docs,
            prompt_versao=self.prompt_versao,
            provider=self.provider,
        )

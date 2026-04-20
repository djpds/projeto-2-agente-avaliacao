"""CLI simples para testar o agente no terminal."""
from __future__ import annotations

import argparse
import logging

from src.agent import Agent


def main() -> None:
    parser = argparse.ArgumentParser(description="Agente RAG de avaliação imobiliária")
    parser.add_argument("pergunta", nargs="+", help="Pergunta em linguagem natural")
    parser.add_argument("--provider", default=None, help="anthropic | openai | ollama")
    parser.add_argument("--prompt", default="v2", help="Versão de prompt (v1 ou v2)")
    parser.add_argument("-k", type=int, default=6, help="Top-k de retrieval")
    args = parser.parse_args()

    pergunta = " ".join(args.pergunta)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    agent = Agent(provider=args.provider, prompt_versao=args.prompt, top_k=args.k)
    r = agent.responder(pergunta)

    print("=" * 60)
    print("Pergunta:", pergunta)
    print("-" * 60)
    print(r.resposta.texto)
    print("-" * 60)
    print(f"Modelo: {r.resposta.modelo}")
    if r.resposta.input_tokens:
        print(f"Tokens: input={r.resposta.input_tokens}, output={r.resposta.output_tokens}")
    if r.resposta.latencia_s:
        print(f"Latência: {r.resposta.latencia_s:.2f}s")
    print(f"Documentos usados: {len(r.docs)}")
    print("=" * 60)


if __name__ == "__main__":
    main()

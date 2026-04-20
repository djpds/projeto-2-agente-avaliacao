"""
Eval harness. Corre `golden.jsonl` contra o agente e regista métricas.

Métricas:
    - contem_substrings: fração de perguntas em que a resposta contém todas as
      substrings esperadas (case-insensitive).
    - cita_fonte: fração de perguntas em que a resposta cita pelo menos uma
      fonte no formato `[fonte: ...]` quando esperado.
    - custo_medio, latencia_mediana, tokens_medio.

Saída: evals/results/<timestamp>.json + sumário na consola.
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import statistics
import time
from pathlib import Path

from src.agent import Agent
from src.config import EVALS_DIR

logger = logging.getLogger(__name__)

GOLDEN = EVALS_DIR / "golden.jsonl"
RE_FONTE = re.compile(r"\[fonte:\s*[^\]]+\]", re.IGNORECASE)


def avaliar_resposta(esperado_contem: list[str], deve_citar_fonte: bool, resposta: str) -> dict:
    texto = resposta.lower()
    contem = all(s.lower() in texto for s in esperado_contem) if esperado_contem else True
    cita = bool(RE_FONTE.search(resposta))
    ok_fonte = cita if deve_citar_fonte else True
    return {"contem": contem, "cita_fonte": cita, "ok": contem and ok_fonte}


def run(provider: str | None = None, prompt_versao: str = "v2", limite: int | None = None) -> dict:
    if not GOLDEN.exists():
        raise FileNotFoundError(f"Golden ausente: {GOLDEN}")

    perguntas = [json.loads(l) for l in GOLDEN.read_text(encoding="utf-8").splitlines() if l.strip()]
    if limite:
        perguntas = perguntas[:limite]

    agent = Agent(provider=provider, prompt_versao=prompt_versao)

    resultados = []
    latencias = []
    tokens_in = []
    tokens_out = []

    for p in perguntas:
        try:
            r = agent.responder(p["pergunta"])
        except Exception as e:
            resultados.append({**p, "erro": str(e), "ok": False})
            continue

        av = avaliar_resposta(p.get("esperado_contem", []), p.get("deve_citar_fonte", False), r.resposta.texto)
        resultados.append({
            **p,
            "resposta": r.resposta.texto,
            "docs_usados": len(r.docs),
            "modelo": r.resposta.modelo,
            "input_tokens": r.resposta.input_tokens,
            "output_tokens": r.resposta.output_tokens,
            "latencia_s": r.resposta.latencia_s,
            **av,
        })
        if r.resposta.latencia_s:
            latencias.append(r.resposta.latencia_s)
        if r.resposta.input_tokens:
            tokens_in.append(r.resposta.input_tokens)
        if r.resposta.output_tokens:
            tokens_out.append(r.resposta.output_tokens)

    sumario = {
        "n": len(resultados),
        "taxa_ok": sum(1 for r in resultados if r.get("ok")) / max(len(resultados), 1),
        "taxa_contem": sum(1 for r in resultados if r.get("contem")) / max(len(resultados), 1),
        "taxa_cita_fonte": sum(1 for r in resultados if r.get("cita_fonte")) / max(len(resultados), 1),
        "latencia_mediana_s": statistics.median(latencias) if latencias else None,
        "input_tokens_medio": statistics.mean(tokens_in) if tokens_in else None,
        "output_tokens_medio": statistics.mean(tokens_out) if tokens_out else None,
        "provider": provider,
        "prompt_versao": prompt_versao,
    }

    out_path = EVALS_DIR / "results" / f"{int(time.time())}_{provider or 'default'}_{prompt_versao}.json"
    out_path.write_text(json.dumps({"sumario": sumario, "detalhe": resultados}, ensure_ascii=False, indent=2))
    logger.info("Resultados em %s", out_path)

    print(json.dumps(sumario, ensure_ascii=False, indent=2))
    return sumario


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", default=None)
    parser.add_argument("--prompt", default="v2")
    parser.add_argument("--limite", type=int, default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(provider=args.provider, prompt_versao=args.prompt, limite=args.limite)

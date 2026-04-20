"""
Recolha de indicadores do INE para o agente de avaliação. Standalone: o
Projeto 2 não depende do Projeto 1 para correr em produção.

Usa a API JSON pública do INE (endpoints pindica.jsp e pindicaMeta.jsp).
Faz lotes de períodos porque a chamada simples `op=2` só devolve o último
trimestre.

Indicadores (confirmados em abril 2026):
    - 0011364  Valor mediano €/m² por concelho, Metodologia 2022.
               Congelado em 4T 2023 pelo INE. Base de preços do agente.
    - 0014341  IPHab taxa de variação homóloga (%). Cobertura 4T 2025.
               Usado para compor ajuste temporal.
    - 0009201  IPHab em índice (base 2015). Cobertura 4T 2025. Ajuste
               temporal directo (rácio Q_recente / Q_ancora).

Saída: data/raw/ine/{indicador}.parquet e {indicador}.raw.json.
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass

import pandas as pd
import requests
from tenacity import retry, stop_after_attempt, wait_exponential

from src.config import HTTP_HEADERS, RAW_DIR

logger = logging.getLogger(__name__)

INE_API = "https://www.ine.pt/ine/json_indicador/pindica.jsp"
INE_META = "https://www.ine.pt/ine/json_indicador/pindicaMeta.jsp"


@dataclass(frozen=True)
class Indicador:
    chave: str
    varcd: str
    descricao: str


INDICADORES: list[Indicador] = [
    Indicador(
        "mediana_preco_m2_concelho",
        "0011364",
        "Valor mediano (€/m²) das vendas de alojamentos familiares nos últimos "
        "12 meses, Metodologia 2022, por concelho. Trimestral. "
        "Cobertura: até 4T 2023 (congelado pelo INE).",
    ),
    Indicador(
        "iphab_var_homologa",
        "0014341",
        "Índice de preços da habitação, taxa de variação homóloga (%), "
        "base 2015, trimestral. Cobertura: até 4T 2025.",
    ),
    Indicador(
        "iphab_indice",
        "0009201",
        "Índice de Preços da Habitação (IPHab, base 2015), trimestral.",
    ),
]


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
def _http_get_json(url: str, params: dict):
    r = requests.get(url, params=params, headers=HTTP_HEADERS, timeout=30)
    r.raise_for_status()
    return r.json()


def fetch_periodos(varcd: str, lang: str = "PT") -> list[str]:
    """Enumera códigos de período (dimensão Tempo) de um indicador INE."""
    params = {"varcd": varcd, "lang": lang}
    try:
        payload = _http_get_json(INE_META, params)
    except (requests.HTTPError, requests.ConnectionError, ValueError) as e:
        logger.warning("INE meta falhou para %s: %s", varcd, e)
        return []

    if not isinstance(payload, list) or not payload:
        return []

    bloco = payload[0]
    dims = bloco.get("Dimensoes") or {}
    descricoes = dims.get("Descricao_Dim") or []
    categorias = dims.get("Categoria_Dim") or []

    tempo_dim_num: str | None = None
    for desc in descricoes:
        if not isinstance(desc, dict):
            continue
        abrv = (desc.get("abrv") or "").lower()
        if (
            "período" in abrv
            or "periodo" in abrv
            or "trimestre" in abrv
            or "tempo" in abrv
        ):
            tempo_dim_num = desc.get("dim_num")
            break
    if tempo_dim_num is None:
        if descricoes and isinstance(descricoes[0], dict):
            tempo_dim_num = descricoes[0].get("dim_num") or "1"
        else:
            tempo_dim_num = "1"

    periodos: list[str] = []
    seen: set[str] = set()
    for bucket in categorias:
        if not isinstance(bucket, dict):
            continue
        for lista in bucket.values():
            if not isinstance(lista, list) or not lista:
                continue
            item = lista[0]
            if not isinstance(item, dict):
                continue
            if str(item.get("dim_num")) != str(tempo_dim_num):
                continue
            codigo = item.get("categ_cod") or item.get("cat_id")
            if codigo and codigo not in seen:
                seen.add(codigo)
                periodos.append(codigo)
    return periodos


def fetch_indicador(varcd: str, lang: str = "PT", chunk: int = 20) -> list:
    """Chama a API JSON do INE para todos os períodos disponíveis, em lotes."""
    logger.info("INE: varcd=%s", varcd)
    periodos = fetch_periodos(varcd, lang)

    if not periodos:
        logger.warning(
            "INE %s: sem lista de períodos (fallback para chamada simples, "
            "provavelmente só último período)",
            varcd,
        )
        payload = _http_get_json(
            INE_API, {"op": "2", "varcd": varcd, "lang": lang}
        )
        if not isinstance(payload, list):
            raise ValueError(f"Resposta inesperada do INE para {varcd}: {type(payload)}")
        return payload

    logger.info(
        "INE %s: %d períodos detetados (amostra: %s)",
        varcd,
        len(periodos),
        periodos[:5],
    )

    bloco_consolidado: dict | None = None
    dados_consolidado: dict = {}

    for i in range(0, len(periodos), chunk):
        lote = periodos[i : i + chunk]
        params = {
            "op": "2",
            "varcd": varcd,
            "lang": lang,
            "Dim1": ",".join(lote),
        }
        try:
            payload = _http_get_json(INE_API, params)
        except (requests.HTTPError, requests.ConnectionError, ValueError) as e:
            logger.warning(
                "INE %s: lote %d-%d falhou: %s", varcd, i, i + len(lote), e
            )
            continue

        if not isinstance(payload, list) or not payload:
            continue

        bloco = payload[0]
        if bloco_consolidado is None:
            bloco_consolidado = {k: v for k, v in bloco.items() if k != "Dados"}
        dados_lote = bloco.get("Dados") or {}
        for periodo, observacoes in dados_lote.items():
            dados_consolidado.setdefault(periodo, []).extend(observacoes)

        time.sleep(0.5)

    if bloco_consolidado is None:
        raise ValueError(f"Nenhum lote devolveu dados para {varcd}")

    bloco_consolidado["Dados"] = dados_consolidado
    return [bloco_consolidado]


def json_para_dataframe(payload: list, chave: str) -> pd.DataFrame:
    """Normaliza a resposta do INE num DataFrame longo."""
    linhas = []
    for bloco in payload:
        unidade = bloco.get("UnidadeMedida")
        for periodo, observacoes in bloco.get("Dados", {}).items():
            for obs in observacoes:
                valor_raw = obs.get("valor")
                try:
                    valor = float(valor_raw) if valor_raw not in (None, "", "x") else None
                except ValueError:
                    valor = None
                linhas.append(
                    {
                        "indicador": chave,
                        "periodo": periodo,
                        "geo_codigo": obs.get("geocod"),
                        "geo_nome": obs.get("geodsg"),
                        "dim_extra": obs.get("dim_3") or obs.get("dim_3_t"),
                        "valor": valor,
                        "sinal": obs.get("sinal_conv"),
                        "unidade": unidade,
                    }
                )
    return pd.DataFrame(linhas)


def run() -> None:
    out_dir = RAW_DIR / "ine"
    out_dir.mkdir(parents=True, exist_ok=True)

    for ind in INDICADORES:
        try:
            payload = fetch_indicador(ind.varcd)
        except (requests.HTTPError, requests.ConnectionError, ValueError) as e:
            logger.error("Falha INE %s (%s): %s", ind.chave, ind.varcd, e)
            continue

        (out_dir / f"{ind.chave}.raw.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        df = json_para_dataframe(payload, ind.chave)
        df.to_parquet(out_dir / f"{ind.chave}.parquet", index=False)
        logger.info(
            "INE %s guardado: %d linhas, %d períodos distintos",
            ind.chave,
            len(df),
            df["periodo"].nunique() if not df.empty else 0,
        )

        time.sleep(1)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run()

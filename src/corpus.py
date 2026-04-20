"""
Gera o corpus textual a partir do dataset de features do Projeto 1.

Produz dois tipos de documentos:

1. **Factos por concelho e trimestre** (a maioria): "Concelho de Lisboa,
   período 2023T4: preço mediano 3.450 €/m²...".

2. **Factos agregados** (um por período): "Q4 2023: top 10 concelhos mais
   caros: Lisboa 3.450 €/m², Cascais 3.200...". São essenciais para
   perguntas tipo "3 concelhos mais caros" ou "maior variação" que o
   retrieval individual não consegue cobrir com top-k.

Filtros defensivos:
    - `nivel_geo == "concelho"`: o parquet do P1 guarda concelhos e
      freguesias; só os concelhos têm série utilizável.
    - `categoria == "Total"`: evita duplicar com novos/existentes.
    - `valor` não nulo: só guardamos factos com número.

Saída: data/docs/factos.jsonl (uma linha por documento).
"""
from __future__ import annotations

import json
import logging

import pandas as pd

from src.config import DOCS_DIR, PROCESSED_PATH

logger = logging.getLogger(__name__)

TOP_N_RANKING = 10

# Último período em que o INE publicou €/m² por concelho (indicador 0011364).
# Factos de €/m² ficam ancorados aqui, e a correcção temporal é calculada a partir
# deste ponto usando o IPHab nacional (0014341 e/ou 0009201).
PERIODO_ANCORA_PRECO = "2023T4"


def _fmt_preco(v: float) -> str:
    """Formata €/m² em pt-PT: 3 450 €/m²."""
    return f"{v:,.0f}".replace(",", " ") + " €/m²"


def _fmt_pct(v: float) -> str:
    return f"{v * 100:+.1f}%".replace(".", ",")


def formatar_facto_concelho(row: pd.Series) -> dict:
    """Cria documento atómico para um concelho num trimestre."""
    valor = row.get("valor")
    vh = row.get("var_homologa")
    ma = row.get("ma4")
    partes = [f"Concelho de {row['geo_nome']}, período {row['periodo']}:"]
    if pd.notna(valor):
        partes.append(f"preço mediano de {_fmt_preco(valor)}.")
    if pd.notna(vh):
        partes.append(f"Variação homóloga {_fmt_pct(vh)}.")
    if pd.notna(ma):
        partes.append(f"Média móvel 4 trimestres: {_fmt_preco(ma)}.")
    texto = " ".join(partes)

    return {
        "doc_id": f"{row['geo_codigo']}_{row['periodo']}",
        "tipo": "concelho_trimestre",
        "concelho": row["geo_nome"],
        "periodo": row["periodo"],
        "valor": float(valor) if pd.notna(valor) else None,
        "var_homologa": float(vh) if pd.notna(vh) else None,
        "ma4": float(ma) if pd.notna(ma) else None,
        "texto": texto,
        "fonte": "INE 0011364 via Projeto 1",
    }


def formatar_top_caros(periodo: str, sub: pd.DataFrame) -> dict:
    """Agregado: top N concelhos mais caros num período."""
    top = sub.dropna(subset=["valor"]).sort_values("valor", ascending=False).head(TOP_N_RANKING)
    if top.empty:
        return {}
    linhas = [f"{r['geo_nome']} {_fmt_preco(r['valor'])}" for _, r in top.iterrows()]
    texto = (
        f"Ranking nacional, período {periodo}: top {len(top)} concelhos "
        f"mais caros por preço mediano €/m². "
        + "; ".join(linhas) + "."
    )
    return {
        "doc_id": f"ranking_caros_{periodo}",
        "tipo": "ranking_caros",
        "periodo": periodo,
        "texto": texto,
        "fonte": "INE 0011364 via Projeto 1",
    }


def formatar_top_variacao(periodo: str, sub: pd.DataFrame, subida: bool = True) -> dict:
    """Agregado: top N concelhos com maior variação homóloga (subida ou descida)."""
    ordenado = (
        sub.dropna(subset=["var_homologa"])
        .sort_values("var_homologa", ascending=not subida)
        .head(TOP_N_RANKING)
    )
    if ordenado.empty:
        return {}
    direcao = "subida" if subida else "descida"
    linhas = [f"{r['geo_nome']} {_fmt_pct(r['var_homologa'])}" for _, r in ordenado.iterrows()]
    texto = (
        f"Ranking nacional, período {periodo}: top {len(ordenado)} concelhos "
        f"com maior {direcao} homóloga. "
        + "; ".join(linhas) + "."
    )
    return {
        "doc_id": f"ranking_{direcao}_{periodo}",
        "tipo": f"ranking_{direcao}",
        "periodo": periodo,
        "texto": texto,
        "fonte": "INE 0011364 via Projeto 1",
    }


def formatar_nacional(periodo: str, sub: pd.DataFrame) -> dict:
    """Agregado: resumo nacional (mediana das medianas e alguns agregados)."""
    sub_validos = sub.dropna(subset=["valor"])
    if sub_validos.empty:
        return {}
    mediana = float(sub_validos["valor"].median())
    n_concelhos = int(sub_validos["geo_codigo"].nunique())
    vh_validos = sub.dropna(subset=["var_homologa"])
    vh_mediana = float(vh_validos["var_homologa"].median()) if not vh_validos.empty else None

    partes = [
        f"Retrato nacional, período {periodo}:",
        f"{n_concelhos} concelhos com dados;",
        f"mediana das medianas {_fmt_preco(mediana)};",
    ]
    if vh_mediana is not None:
        partes.append(f"variação homóloga mediana {_fmt_pct(vh_mediana)}.")
    texto = " ".join(partes)
    return {
        "doc_id": f"nacional_{periodo}",
        "tipo": "resumo_nacional",
        "periodo": periodo,
        "valor": mediana,
        "var_homologa": vh_mediana,
        "texto": texto,
        "fonte": "INE 0011364 via Projeto 1",
    }


def _filtrar_nacional(df: pd.DataFrame) -> pd.DataFrame:
    """Restringe IPHab a série nacional e, quando existe, categoria Total.

    O IPHab às vezes vem com geo_codigo="PT" (classificado como 'pais' pelo P1)
    e outras vezes com geo_codigo="1" (classificado como 'nuts1', porque NUTS1
    de Portugal é só Portugal Continental + ilhas agregadas). Ambos são válidos
    como série nacional, por isso tentamos primeiro 'pais' e caímos para 'nuts1'
    quando 'pais' não existe.
    """
    out = df
    if "nivel_geo" in out.columns:
        for nivel_preferido in ("pais", "nuts1"):
            candidato = out[out["nivel_geo"] == nivel_preferido]
            if not candidato.empty:
                out = candidato
                break
    if "geo_codigo" in out.columns:
        candidato = out[out["geo_codigo"].astype(str).isin(["PT", "1", "0"])]
        if not candidato.empty:
            out = candidato
    if "categoria" in out.columns:
        cats = out["categoria"].dropna().unique().tolist()
        for preferida in ("Total", "Total do País"):
            if preferida in cats:
                out = out[out["categoria"] == preferida]
                break
    return out.dropna(subset=["valor"])


def _periodo_canonico(ano, trimestre) -> str:
    """Converte (ano, trimestre) num rótulo canónico 'YYYYTN'. Aceita Int64/NaN."""
    try:
        return f"{int(ano)}T{int(trimestre)}"
    except (TypeError, ValueError):
        return ""


def formatar_ajuste_temporal(df_parquet: pd.DataFrame) -> dict:
    """
    Calcula a variação cumulativa do IPHab entre PERIODO_ANCORA_PRECO e o
    último trimestre disponível. Tenta primeiro o índice (0009201); se falhar,
    compõe a partir das variações homólogas anuais (0014341, só trimestres T4).

    Usa as colunas `ano`/`trimestre` calculadas pelo P1 em features/build.py,
    que são robustas aos vários formatos de `periodo` do INE
    ("2023T4", "4.º Trimestre de 2023", etc.).
    """
    ancora_ano = int(PERIODO_ANCORA_PRECO[:4])
    ancora_tri = int(PERIODO_ANCORA_PRECO[-1])

    # Estratégia 1: rácio directo do índice.
    idx = df_parquet[df_parquet["indicador"] == "iphab_indice"]
    idx_nac = _filtrar_nacional(idx) if not idx.empty else pd.DataFrame()
    idx_nac = idx_nac.dropna(subset=["ano", "trimestre"]) if not idx_nac.empty else idx_nac

    if not idx_nac.empty and "ano" in idx_nac.columns and "trimestre" in idx_nac.columns:
        ancora_rows = idx_nac[
            (idx_nac["ano"] == ancora_ano) & (idx_nac["trimestre"] == ancora_tri)
        ]
        if not ancora_rows.empty:
            ordenado = idx_nac.sort_values(["ano", "trimestre"])
            ultimo_row = ordenado.iloc[-1]
            idx_ancora = float(ancora_rows["valor"].iloc[0])
            idx_ultimo = float(ultimo_row["valor"])
            if idx_ancora > 0:
                cum = idx_ultimo / idx_ancora - 1
                ultimo_periodo = _periodo_canonico(
                    ultimo_row["ano"], ultimo_row["trimestre"]
                )
                return _doc_ajuste(
                    cum=cum,
                    ultimo_periodo=ultimo_periodo,
                    metodo="índice IPHab (0009201)",
                )

    # Estratégia 2: compor variações homólogas anuais (trimestres T4).
    vh = df_parquet[df_parquet["indicador"] == "iphab_var_homologa"]
    vh_nac = _filtrar_nacional(vh) if not vh.empty else pd.DataFrame()
    vh_nac = vh_nac.dropna(subset=["ano", "trimestre"]) if not vh_nac.empty else vh_nac

    if not vh_nac.empty and "ano" in vh_nac.columns:
        alvos = vh_nac[
            (vh_nac["trimestre"] == 4) & (vh_nac["ano"] > ancora_ano)
        ].sort_values(["ano", "trimestre"])
        if not alvos.empty:
            factor = 1.0
            for _, r in alvos.iterrows():
                factor *= 1 + float(r["valor"]) / 100  # 0014341 vem em %
            cum = factor - 1
            ultimo = alvos.iloc[-1]
            return _doc_ajuste(
                cum=cum,
                ultimo_periodo=_periodo_canonico(ultimo["ano"], ultimo["trimestre"]),
                metodo="composição de variações homólogas T4 do IPHab (0014341)",
            )

    logger.warning("Sem IPHab disponível. Facto de ajuste temporal não foi gerado.")
    return {}


def _doc_ajuste(cum: float, ultimo_periodo: str, metodo: str) -> dict:
    """Formata o facto do ajuste temporal para consumo pelo LLM."""
    pct = f"{cum * 100:+.1f}%".replace(".", ",")
    texto = (
        f"Ajuste temporal nacional: entre {PERIODO_ANCORA_PRECO} (último trimestre "
        f"com dados €/m² por concelho do INE 0011364) e {ultimo_periodo}, o IPHab "
        f"nacional variou {pct} cumulativamente. "
        f"Método: {metodo}. "
        f"Interpretação: preços observados em 2023T4 devem ser escalados por um "
        f"factor ~{(1 + cum):.3f} para aproximar o nível {ultimo_periodo}. "
        f"Este factor é nacional e não distingue concelhos; usar como orientação, "
        f"não como valor exacto."
    )
    return {
        "doc_id": f"ajuste_temporal_{PERIODO_ANCORA_PRECO}_{ultimo_periodo}",
        "tipo": "ajuste_temporal",
        "periodo_ancora": PERIODO_ANCORA_PRECO,
        "periodo_alvo": ultimo_periodo,
        "variacao_cumulativa": cum,
        "factor_multiplicativo": 1 + cum,
        "texto": texto,
        "fonte": "INE IPHab via Projeto 1",
    }


def _escrever(out, factos: list[dict]) -> int:
    n = 0
    for facto in factos:
        if not facto:
            continue
        out.write(json.dumps(facto, ensure_ascii=False) + "\n")
        n += 1
    return n


def run() -> None:
    if not PROCESSED_PATH.exists():
        raise FileNotFoundError(
            f"Dataset processado não encontrado em {PROCESSED_PATH}. "
            "Correr `python -m src.ingest.ine` e depois `python -m src.clean` primeiro."
        )

    df_all = pd.read_parquet(PROCESSED_PATH)
    df = df_all[df_all["indicador"] == "mediana_preco_m2_concelho"]
    if "nivel_geo" in df.columns:
        df = df[df["nivel_geo"] == "concelho"]
    if "categoria" in df.columns:
        df = df[df["categoria"] == "Total"]
    df = df.dropna(subset=["geo_nome", "periodo", "valor"])
    # Usar forma canónica "YYYYTN" como rótulo estável do período.
    if "periodo_canonico" in df.columns:
        df = df.copy()
        df["periodo"] = df["periodo_canonico"].fillna(df["periodo"])

    logger.info("Base para corpus: %d linhas (pós-filtros)", len(df))

    out_path = DOCS_DIR / "factos.jsonl"
    n_concelhos = 0
    n_agregados = 0
    n_ajuste = 0
    with out_path.open("w", encoding="utf-8") as out:
        # 1) Factos atómicos por concelho e trimestre.
        for _, row in df.iterrows():
            n_concelhos += _escrever(out, [formatar_facto_concelho(row)])

        # 2) Factos agregados por período.
        for periodo, sub in df.groupby("periodo"):
            n_agregados += _escrever(out, [
                formatar_top_caros(periodo, sub),
                formatar_top_variacao(periodo, sub, subida=True),
                formatar_top_variacao(periodo, sub, subida=False),
                formatar_nacional(periodo, sub),
            ])

        # 3) Facto de ajuste temporal (IPHab nacional desde Q4 2023).
        n_ajuste += _escrever(out, [formatar_ajuste_temporal(df_all)])

    logger.info(
        "Corpus com %d documentos (%d atómicos, %d agregados, %d ajuste) em %s",
        n_concelhos + n_agregados + n_ajuste, n_concelhos, n_agregados, n_ajuste, out_path,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run()

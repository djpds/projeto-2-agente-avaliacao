"""
Cleaning mínimo que o agente de avaliação precisa.

Lê os parquets crus em data/raw/ine/, concatena, parseia períodos,
classifica nível geográfico, uniformiza a categoria de alojamento e
escreve data/processed/habitacao.parquet.

Não faz merges macro/eurostat/Pordata como o P1 faz, porque o agente só
usa:
    - €/m² por concelho (0011364) para factos atómicos.
    - IPHab nacional (0014341 e/ou 0009201) para calcular o factor de
      ajuste temporal entre 2023T4 e o último trimestre publicado.

Saída: data/processed/habitacao.parquet
"""
from __future__ import annotations

import logging

import pandas as pd

from src.config import PROCESSED_PATH, RAW_DIR

logger = logging.getLogger(__name__)


_CATEGORIAS = {
    "H1": "Total",
    "H11": "Novos",
    "H12": "Existentes",
    "Total": "Total",
    "Novos": "Novos",
    "Existentes": "Existentes",
}


def _nivel_geo(cod: str) -> str:
    """Classifica um código geográfico do INE pelo seu comprimento.

    Exemplos:
        "PT"         -> pais
        "1"          -> nuts1 (Portugal Continental + ilhas agregadas)
        "11"         -> nuts2
        "16J"        -> nuts3
        "16J0904"    -> concelho
    """
    if not cod or cod == "PT":
        return "pais"
    n = len(str(cod))
    if n <= 2:
        return "nuts1" if n == 1 else "nuts2"
    if n == 3:
        return "nuts3"
    if n == 7:
        return "concelho"
    if n >= 9:
        return "freguesia"
    return "outro"


def parse_periodo(df: pd.DataFrame, col: str = "periodo") -> pd.DataFrame:
    """Converte a coluna de período num trio (ano, trimestre, data).

    Suporta múltiplos formatos do INE:
        "2024T4", "2024Q4", "2024-T4", "2024-Q4"
        Código INE "S5A20244" (trimestre = último dígito)
        Por extenso: "4.º Trimestre de 2024"
    """
    df = df.copy()
    s = df[col].astype(str)

    ano = pd.Series(pd.NA, index=df.index, dtype="Int64")
    trimestre = pd.Series(pd.NA, index=df.index, dtype="Int64")

    m1 = s.str.upper().str.extract(r"(?P<a>\d{4})[-]?[TQ](?P<t>[1-4])")
    ano = ano.fillna(pd.to_numeric(m1["a"], errors="coerce").astype("Int64"))
    trimestre = trimestre.fillna(pd.to_numeric(m1["t"], errors="coerce").astype("Int64"))

    m2 = s.str.upper().str.extract(r"^S\d?A(?P<a>\d{4})(?P<t>[1-4])$")
    ano = ano.fillna(pd.to_numeric(m2["a"], errors="coerce").astype("Int64"))
    trimestre = trimestre.fillna(pd.to_numeric(m2["t"], errors="coerce").astype("Int64"))

    m3 = s.str.extract(
        r"(?P<t>[1-4])\W*(?:º|o)?\s*Trimestre\s*de\s*(?P<a>\d{4})",
        flags=0,
    )
    ano = ano.fillna(pd.to_numeric(m3["a"], errors="coerce").astype("Int64"))
    trimestre = trimestre.fillna(pd.to_numeric(m3["t"], errors="coerce").astype("Int64"))

    df["ano"] = ano
    df["trimestre"] = trimestre
    df["data"] = pd.to_datetime(
        df["ano"].astype("string") + "-"
        + ((df["trimestre"].astype("Int64") - 1) * 3 + 1).astype("string") + "-01",
        errors="coerce",
    )
    # Forma canónica "YYYYTN" para casamento com factos atómicos.
    df["periodo_canonico"] = (
        df["ano"].astype("string") + "T" + df["trimestre"].astype("string")
    )
    return df


def _normalizar(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "geo_codigo" in df.columns:
        df["geo_codigo"] = df["geo_codigo"].astype(str)
        df["nivel_geo"] = df["geo_codigo"].apply(_nivel_geo)
    if "dim_extra" in df.columns:
        df["categoria"] = df["dim_extra"].map(_CATEGORIAS).fillna(df["dim_extra"])
    return df


def variacao_homologa(df: pd.DataFrame, grupo: list[str], valor: str = "valor") -> pd.Series:
    df = df.sort_values(grupo + ["data"])
    return df.groupby(grupo)[valor].pct_change(periods=4)


def media_movel(df: pd.DataFrame, grupo: list[str], valor: str = "valor", janela: int = 4) -> pd.Series:
    df = df.sort_values(grupo + ["data"])
    return (
        df.groupby(grupo)[valor]
        .transform(lambda x: x.rolling(janela, min_periods=1).mean())
    )


def run() -> None:
    d = RAW_DIR / "ine"
    ficheiros = sorted(d.glob("*.parquet"))
    if not ficheiros:
        raise FileNotFoundError(
            f"Sem ficheiros em {d}. Correr `python -m src.ingest.ine` primeiro."
        )

    frames = [pd.read_parquet(f) for f in ficheiros]
    df = pd.concat(frames, ignore_index=True)
    logger.info("Raw INE: %d linhas de %d ficheiros", len(df), len(ficheiros))

    df = _normalizar(df)
    df = parse_periodo(df)
    df = df.dropna(subset=["valor", "data", "geo_codigo"])

    # Só queremos a categoria Total para o corpus.
    if "categoria" in df.columns:
        antes = len(df)
        df = df[df["categoria"] == "Total"].copy()
        logger.info("Filtro categoria=Total: %d -> %d linhas", antes, len(df))

    # Variação homóloga e média móvel só para a série de concelho.
    mask_concelho = (df["indicador"] == "mediana_preco_m2_concelho") & (
        df["nivel_geo"] == "concelho"
    )
    concelho = df[mask_concelho].copy()
    concelho["var_homologa"] = variacao_homologa(concelho, ["geo_codigo", "indicador"])
    concelho["ma4"] = media_movel(concelho, ["geo_codigo", "indicador"], janela=4)

    outros = df[~mask_concelho].copy()
    outros["var_homologa"] = pd.NA
    outros["ma4"] = pd.NA

    final = pd.concat([concelho, outros], ignore_index=True)

    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    final.to_parquet(PROCESSED_PATH, index=False)
    logger.info(
        "Guardado %s: %d linhas, %d colunas",
        PROCESSED_PATH,
        len(final),
        final.shape[1],
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run()

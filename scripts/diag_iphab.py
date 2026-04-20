"""Diagnóstico do IPHab no parquet local do P2.

Confirma que o cleaning expõe corretamente as colunas `ano`, `trimestre`,
`nivel_geo` e `categoria` para o corpus calcular o factor de ajuste
temporal entre 4T 2023 e o último trimestre publicado.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

_P2_RAIZ = Path(__file__).resolve().parents[1]
if str(_P2_RAIZ) not in sys.path:
    sys.path.insert(0, str(_P2_RAIZ))

from src.config import PROCESSED_PATH  # noqa: E402

if not PROCESSED_PATH.exists():
    raise SystemExit(
        f"Sem parquet em {PROCESSED_PATH}. "
        "Correr `python -m src.ingest.ine` e `python -m src.clean` primeiro."
    )

df = pd.read_parquet(PROCESSED_PATH)
print(f"Parquet total: {len(df)} linhas, {df.shape[1]} colunas")
print(f"Indicadores presentes: {sorted(df['indicador'].unique())}")
print()

iph = df[df["indicador"].isin(["iphab_indice", "iphab_var_homologa"])].copy()
print(f"IPHab: {len(iph)} linhas")

if "nivel_geo" in iph.columns:
    print(f"   níveis geo: {iph['nivel_geo'].unique().tolist()}")
if "categoria" in iph.columns:
    print(f"   categorias: {iph['categoria'].unique().tolist()}")

print()
print("Últimas 5 linhas (por ano/trimestre):")
cols = ["indicador", "geo_codigo", "geo_nome", "ano", "trimestre", "periodo", "categoria", "valor"]
cols = [c for c in cols if c in iph.columns]
print(
    iph.sort_values(["ano", "trimestre"])
    .tail(5)[cols]
    .to_string(index=False)
)

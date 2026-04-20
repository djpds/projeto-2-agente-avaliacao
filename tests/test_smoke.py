"""Smoke tests. Não chamam LLMs nem precisam de índice real."""
from __future__ import annotations

import importlib


def test_imports():
    for mod in (
        "src.config", "src.corpus", "src.retrieve",
        "src.agent", "src.llm", "src.evals",
        "src.app.tema",
    ):
        importlib.import_module(mod)


def test_formatar_facto_concelho():
    import pandas as pd
    from src.corpus import formatar_facto_concelho

    row = pd.Series({
        "geo_codigo": "1106", "geo_nome": "Lisboa", "periodo": "2023T4",
        "valor": 3500.0, "var_homologa": 0.042, "ma4": 3380.0,
    })
    f = formatar_facto_concelho(row)
    assert f["doc_id"] == "1106_2023T4"
    assert f["tipo"] == "concelho_trimestre"
    assert "Lisboa" in f["texto"]
    # Formato pt-PT: 3 500 €/m² (espaço como separador de milhares).
    assert "3 500 €/m²" in f["texto"]
    assert "+4,2%" in f["texto"]


def test_formatar_top_caros():
    import pandas as pd
    from src.corpus import formatar_top_caros

    sub = pd.DataFrame([
        {"geo_nome": "Lisboa", "valor": 3500.0, "var_homologa": 0.04},
        {"geo_nome": "Cascais", "valor": 3200.0, "var_homologa": 0.05},
        {"geo_nome": "Seixal", "valor": 1800.0, "var_homologa": 0.03},
    ])
    f = formatar_top_caros("2023T4", sub)
    assert f["tipo"] == "ranking_caros"
    assert "Lisboa" in f["texto"]
    assert "Cascais" in f["texto"]
    # Ordem decrescente.
    assert f["texto"].index("Lisboa") < f["texto"].index("Cascais")

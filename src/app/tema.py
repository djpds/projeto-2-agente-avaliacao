"""Helpers visuais do Streamlit do P2. Paleta alinhada com o P1."""
from __future__ import annotations

from pathlib import Path

import streamlit as st


_ESTILO = (Path(__file__).parent / "estilo.css").read_text(encoding="utf-8")


def aplicar_estilo() -> None:
    """Injecta o CSS partilhado do P2. Chamar no topo do main.py."""
    st.markdown(f"<style>{_ESTILO}</style>", unsafe_allow_html=True)


def meta_pills(provider: str, modelo: str, prompt_versao: str, latencia_s: float | None = None) -> str:
    """Formata as pills de provider/modelo/prompt/latência no topo da resposta."""
    partes = [
        f'<span class="meta-pill">{provider}</span>',
        f'<span class="meta-pill meta-pill-soft">{modelo}</span>',
        f'<span class="meta-pill meta-pill-soft">prompt {prompt_versao}</span>',
    ]
    if latencia_s is not None:
        partes.append(f'<span class="meta-pill meta-pill-soft">{latencia_s:.1f}s</span>')
    return " ".join(partes)


def fonte_chip(doc_id: str, score: float) -> str:
    """Chip compacto para apresentar um doc_id citado."""
    return f'<span class="fonte-chip">{doc_id} · {score:.2f}</span>'

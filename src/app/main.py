"""Streamlit do agente de avaliação. Visual alinhado com o P1."""
from __future__ import annotations

import sys
from pathlib import Path

_RAIZ = Path(__file__).resolve().parents[2]
if str(_RAIZ) not in sys.path:
    sys.path.insert(0, str(_RAIZ))

import streamlit as st  # noqa: E402

from src.agent import Agent  # noqa: E402
from src.app.tema import aplicar_estilo, fonte_chip, meta_pills  # noqa: E402

st.set_page_config(
    page_title="Agente Imobiliário",
    page_icon=":material/home_work:",
    layout="centered",
)
aplicar_estilo()

st.title("Agente de Avaliação Imobiliária")
st.caption(
    "RAG sobre dados oficiais do INE (indicador 0011364, 4T 2019 a 4T 2023). "
    "Cita fontes. Não inventa."
)

with st.sidebar:
    st.subheader("Configuração")
    provider = st.selectbox(
        "LLM",
        ["azure", "anthropic", "openai", "ollama"],
        help="O provider tem de estar configurado no `.env`.",
    )
    prompt_versao = st.selectbox("Prompt", ["v2", "v1"])
    top_k = st.slider("Top-k retrieval", 3, 12, 6)

    st.subheader("Como correr")
    st.markdown(
        "1. `make index` para gerar corpus e embeddings.\n"
        "2. Preencher o `.env` com a API key do provider.\n"
        "3. Perguntar em linguagem natural."
    )

pergunta = st.text_input(
    "Pergunta",
    placeholder="Ex: Um T2 a 350.000 € com 80 m² em Oeiras está caro?",
)

submeter = st.button("Avaliar", type="primary", use_container_width=True)

if submeter and pergunta:
    try:
        agent = Agent(provider=provider, prompt_versao=prompt_versao, top_k=top_k)
        with st.spinner("A consultar dados e modelo..."):
            r = agent.responder(pergunta)

        st.markdown(
            meta_pills(
                provider=provider,
                modelo=r.resposta.modelo,
                prompt_versao=r.prompt_versao,
                latencia_s=r.resposta.latencia_s,
            ),
            unsafe_allow_html=True,
        )

        st.markdown(
            f'<div class="resposta-agente">{r.resposta.texto}</div>',
            unsafe_allow_html=True,
        )

        if r.docs:
            st.markdown("##### Fontes usadas")
            chips = " ".join(fonte_chip(d.doc_id, d.score) for d in r.docs)
            st.markdown(chips, unsafe_allow_html=True)

            with st.expander(f"Ver factos ({len(r.docs)})"):
                for d in r.docs:
                    st.markdown(f"**`{d.doc_id}`** · score {d.score:.2f}")
                    st.markdown(d.texto)
                    st.markdown("---")

        with st.expander("Métricas da chamada"):
            st.json({
                "modelo": r.resposta.modelo,
                "input_tokens": r.resposta.input_tokens,
                "output_tokens": r.resposta.output_tokens,
                "latencia_s": round(r.resposta.latencia_s or 0, 2),
                "prompt_versao": r.prompt_versao,
                "provider": provider,
                "top_k": top_k,
            })
    except FileNotFoundError as e:
        st.error(
            f"Dados em falta: {e}. Correr `make index` no terminal antes de usar o agente."
        )
    except RuntimeError as e:
        st.error(
            f"Configuração em falta: {e}. Verificar `.env` (`ANTHROPIC_API_KEY` ou equivalente)."
        )

elif submeter and not pergunta:
    st.info("Escreve uma pergunta primeiro.")

st.markdown("")
st.caption(
    "Base oficial €/m² por concelho: INE 0011364, último trimestre publicado 4T 2023. "
    "Correcção para o presente via IPHab nacional (INE 0014341/0009201, até 4T 2025) "
    "quando disponível no corpus."
)

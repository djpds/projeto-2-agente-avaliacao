# Projeto 2: Agente RAG de Avaliação Imobiliária

LLM com propósito, standalone, alimentado por dados oficiais do INE.

## Problema

Perguntas sobre habitação chegam em linguagem natural ("Este T2 a 350k em Oeiras está caro?"), mas a resposta honesta obriga a cruzar estatísticas oficiais, tendência e contexto. Um chatbot genérico responde qualquer coisa; o que falta é um agente que:

1. Recebe descrição de um imóvel (zona, tipologia, preço pedido).
2. Vai buscar dados oficiais para aquela zona.
3. Compara o preço pedido com a mediana, ajustada para o presente.
4. Produz um relatório curto com argumentos e fontes citadas.

**Para quem:** comprador ou analista junior que quer uma segunda opinião sustentada em dados.

## Dados

Este projeto é **standalone**. Descarrega directamente do INE:

- **INE 0011364** (Valor mediano €/m² por concelho, Metodologia 2022). Trimestral. Congelado pelo INE em 4T 2023 (é a série que há).
- **INE 0014341** (IPHab taxa de variação homóloga, %). Trimestral, cobertura até 4T 2025. Usado para compor o ajuste temporal.
- **INE 0009201** (IPHab em índice, base 2015). Trimestral, cobertura até 4T 2025. Ajuste temporal directo por rácio.

Da combinação destes três constrói-se o corpus RAG:

- Factos atómicos por concelho e trimestre ("Lisboa, 2023T4: mediana 3.450 €/m²...").
- Factos agregados por período (top caros, maiores subidas, resumo nacional).
- **Facto de ajuste temporal**: IPHab nacional cumulativo entre 4T 2023 e o trimestre mais recente, com factor multiplicativo a aplicar sobre os €/m² de 4T 2023 para aproximar o presente.

Embeddings locais (`sentence-transformers`, `paraphrase-multilingual-MiniLM-L12-v2`). LLM configurável via `.env` (Anthropic, OpenAI, Azure OpenAI, Ollama).

## Abordagem

1. **RAG em vez de fine-tuning.** Dados INE atualizam trimestralmente; fine-tuning seria caro e obsoleto rápido.
2. **Grounding estrito.** O modelo tem de citar pelo menos uma fonte por afirmação numérica.
3. **Fallback explícito.** Sem retrieval relevante, responder "Não tenho dados" em vez de inventar.
4. **Ajuste temporal forçado.** O facto IPHab é injectado em todas as queries, porque é crítico para raciocinar sobre o hiato entre 4T 2023 e o presente.
5. **Multi-LLM.** Interface única com 4 backends (Anthropic, OpenAI, Azure OpenAI, Ollama) para comparar qualidade, custo e latência.

## Trade-offs

- **Sem dependência de scraping.** Só fontes oficiais. Portais imobiliários mudam de layout e os T&C não autorizam crawls.
- **€/m² ficou congelado em 4T 2023.** O INE não publicou sucessor directo com a mesma granularidade. Usa-se IPHab nacional como proxy temporal.
- **Factor de ajuste é nacional.** Não distingue concelhos. É orientação, não valor exacto.
- **Embeddings locais.** Perde-se qualidade marginal, ganha-se reprodutibilidade sem custos.
- **Sem reranking.** Primeiro passe sem cross-encoder.
- **Sem histórico conversacional.** Cada query é independente.
- **Agente leve.** Sem LangChain ou LlamaIndex. `sentence-transformers` + `faiss` + chamada HTTP ao LLM.

## Como correr

### Linux / macOS

```bash
cd projeto-2-agente-avaliacao

python -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
# Preencher credenciais do provider escolhido em LLM_PROVIDER

# Descarrega INE -> processa -> gera corpus -> indexa
make all

# Testar no terminal
python -m src.cli "O T2 a 350.000€ em Oeiras está sobrevalorizado?"

# Dashboard
make run

# Evals
make eval
```

### Windows (PowerShell)

```powershell
cd projeto-2-agente-avaliacao

python -m venv .venv
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
copy .env.example .env
# Preencher credenciais

# Pipeline completo
.\run.ps1 -Etapa all

# Dashboard
.\run.ps1 -Etapa run

# Só re-correr uma etapa
.\run.ps1 -Etapa ingest
.\run.ps1 -Etapa corpus
```

## Estrutura

```
projeto-2-agente-avaliacao/
├── data/
│   ├── raw/ine/      # Parquets INE descarregados
│   ├── processed/    # habitacao.parquet (cleaned)
│   ├── docs/         # Corpus textual (factos.jsonl)
│   └── index/        # Índice FAISS + metadata
├── prompts/
│   ├── system_v1.txt
│   └── system_v2.txt
├── evals/
│   ├── golden.jsonl
│   └── results/
├── src/
│   ├── config.py
│   ├── ingest/ine.py  # API JSON do INE
│   ├── clean.py       # parse_periodo, nivel_geo, categoria
│   ├── corpus.py      # Gera documentos (factos atómicos + ajuste temporal)
│   ├── index.py       # Embeddings + FAISS
│   ├── retrieve.py    # Top-k retrieval + injecção do ajuste temporal
│   ├── llm.py         # Adaptadores Anthropic / OpenAI / Azure / Ollama
│   ├── agent.py       # query -> retrieve -> prompt -> LLM
│   ├── evals.py
│   ├── cli.py
│   └── app/main.py    # Streamlit
├── scripts/
│   ├── diag_azure.py
│   └── diag_iphab.py
├── tests/
├── .env.example
├── Makefile
├── run.ps1            # Runner Windows
├── requirements.txt
└── README.md
```

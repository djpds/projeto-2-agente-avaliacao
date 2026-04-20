"""
Constrói o índice FAISS a partir do corpus.jsonl.

Processo:
    1. Carregar corpus linha a linha.
    2. Embedar com sentence-transformers.
    3. Normalizar embeddings (cosine similarity via produto interno).
    4. Guardar FAISS + metadata paralela (mesmo índice de linha).
"""
from __future__ import annotations

import json
import logging

import numpy as np

from src.config import DOCS_DIR, EMBEDDING_MODEL, INDEX_DIR

logger = logging.getLogger(__name__)

CORPUS = DOCS_DIR / "factos.jsonl"
INDEX_FILE = INDEX_DIR / "faiss.index"
META_FILE = INDEX_DIR / "meta.jsonl"


def carregar_corpus() -> list[dict]:
    if not CORPUS.exists():
        raise FileNotFoundError(f"Corpus ausente em {CORPUS}. Correr `make corpus`.")
    linhas = []
    with CORPUS.open(encoding="utf-8") as f:
        for linha in f:
            linhas.append(json.loads(linha))
    return linhas


def run() -> None:
    import faiss  # import tardio para não forçar dependência em testes
    from sentence_transformers import SentenceTransformer

    docs = carregar_corpus()
    textos = [d["texto"] for d in docs]
    logger.info("A embedar %d documentos com %s", len(textos), EMBEDDING_MODEL)

    modelo = SentenceTransformer(EMBEDDING_MODEL)
    emb = modelo.encode(textos, batch_size=64, show_progress_bar=True, normalize_embeddings=True)
    emb = np.asarray(emb, dtype="float32")

    dim = emb.shape[1]
    index = faiss.IndexFlatIP(dim)  # produto interno (equivale a cosine se normalizado)
    index.add(emb)

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(INDEX_FILE))

    with META_FILE.open("w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    logger.info("Índice guardado em %s", INDEX_FILE)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run()

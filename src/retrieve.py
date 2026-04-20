"""Retrieval: dado uma query, devolve top-k documentos do índice."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass

from src.config import EMBEDDING_MODEL, INDEX_DIR

logger = logging.getLogger(__name__)

INDEX_FILE = INDEX_DIR / "faiss.index"
META_FILE = INDEX_DIR / "meta.jsonl"


@dataclass
class Doc:
    doc_id: str
    texto: str
    score: float
    metadata: dict


class Retriever:
    """Carrega FAISS + metadata uma vez e responde a queries.

    Além do top-k por similaridade, injecta sempre o facto do tipo
    `ajuste_temporal` (se existir no corpus), porque ele é crítico para o
    agente raciocinar sobre o hiato temporal entre os dados €/m² (4T 2023)
    e o presente, e raramente fica no top-k por similaridade directa.
    """

    def __init__(self, top_k: int = 6, score_min: float = 0.25) -> None:
        self.top_k = top_k
        self.score_min = score_min
        self._modelo = None
        self._index = None
        self._meta: list[dict] = []
        self._ajuste_temporal: dict | None = None

    def _carregar(self) -> None:
        if self._index is not None:
            return
        import faiss
        from sentence_transformers import SentenceTransformer

        if not INDEX_FILE.exists() or not META_FILE.exists():
            raise FileNotFoundError(
                f"Índice em falta ({INDEX_FILE}). Correr `make index`."
            )
        self._index = faiss.read_index(str(INDEX_FILE))
        with META_FILE.open(encoding="utf-8") as f:
            self._meta = [json.loads(l) for l in f]
        for m in self._meta:
            if m.get("tipo") == "ajuste_temporal":
                self._ajuste_temporal = m
                break
        self._modelo = SentenceTransformer(EMBEDDING_MODEL)

    def query(self, texto: str, k: int | None = None) -> list[Doc]:
        self._carregar()
        k = k or self.top_k
        emb = self._modelo.encode([texto], normalize_embeddings=True)
        scores, idxs = self._index.search(emb, k)

        docs: list[Doc] = []
        vistos: set[str] = set()
        for score, idx in zip(scores[0], idxs[0]):
            if idx < 0 or score < self.score_min:
                continue
            meta = self._meta[idx]
            docs.append(Doc(
                doc_id=meta["doc_id"],
                texto=meta["texto"],
                score=float(score),
                metadata=meta,
            ))
            vistos.add(meta["doc_id"])

        # Força o facto de ajuste temporal se ainda não entrou no top-k.
        if self._ajuste_temporal and self._ajuste_temporal["doc_id"] not in vistos:
            m = self._ajuste_temporal
            docs.append(Doc(
                doc_id=m["doc_id"],
                texto=m["texto"],
                score=1.0,  # marcador: injecção sistemática, não similaridade real.
                metadata=m,
            ))
        return docs

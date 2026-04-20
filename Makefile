.PHONY: help install ingest clean corpus index data all run eval test lint

help:
	@echo "Targets disponíveis:"
	@echo "  install    Instala dependências"
	@echo "  ingest     Descarrega indicadores INE"
	@echo "  clean      Constrói parquet processado a partir do raw"
	@echo "  corpus     Gera corpus textual"
	@echo "  index      Constrói índice FAISS"
	@echo "  data       ingest + clean"
	@echo "  all        data + corpus + index"
	@echo "  run        Lança dashboard Streamlit"
	@echo "  eval       Corre evals contra golden.jsonl"
	@echo "  test       pytest"
	@echo "  lint       ruff"

install:
	pip install -r requirements.txt

ingest:
	python -m src.ingest.ine

clean:
	python -m src.clean

data: ingest clean

corpus: data
	python -m src.corpus

index: corpus
	python -m src.index

all: data corpus index

run:
	streamlit run src/app/main.py

eval:
	python -m src.evals

test:
	pytest tests/ -v

lint:
	ruff check src/ tests/

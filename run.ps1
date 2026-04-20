# Runner para Windows: faz ingest -> clean -> corpus -> index -> streamlit.
# Uso: .\run.ps1 [-Etapa all|data|corpus|index|run]
# Sem argumentos, corre tudo.
param(
    [ValidateSet("ingest", "clean", "data", "corpus", "index", "all", "run", "eval")]
    [string]$Etapa = "all"
)

$ErrorActionPreference = "Stop"

function Run-Step($cmd, $label) {
    Write-Host ""
    Write-Host "==> $label" -ForegroundColor Cyan
    Write-Host "    $cmd" -ForegroundColor DarkGray
    Invoke-Expression $cmd
    if ($LASTEXITCODE -ne 0) { throw "Falhou: $label" }
}

switch ($Etapa) {
    "ingest" { Run-Step "python -m src.ingest.ine" "Ingest INE" }
    "clean"  { Run-Step "python -m src.clean" "Clean" }
    "data"   {
        Run-Step "python -m src.ingest.ine" "Ingest INE"
        Run-Step "python -m src.clean" "Clean"
    }
    "corpus" {
        Run-Step "python -m src.ingest.ine" "Ingest INE"
        Run-Step "python -m src.clean" "Clean"
        Run-Step "python -m src.corpus" "Corpus"
    }
    "index" {
        Run-Step "python -m src.ingest.ine" "Ingest INE"
        Run-Step "python -m src.clean" "Clean"
        Run-Step "python -m src.corpus" "Corpus"
        Run-Step "python -m src.index" "Index FAISS"
    }
    "all" {
        Run-Step "python -m src.ingest.ine" "Ingest INE"
        Run-Step "python -m src.clean" "Clean"
        Run-Step "python -m src.corpus" "Corpus"
        Run-Step "python -m src.index" "Index FAISS"
    }
    "run"  { Run-Step "streamlit run src/app/main.py" "Streamlit" }
    "eval" { Run-Step "python -m src.evals" "Evals" }
}

# Trains the models and (re)saves the artifacts the API serves (Windows PowerShell).
# Usage, from the project root, with the venv active:   .\scripts\run_models.ps1
# Needs the data pipeline first (.\scripts\run_pipeline.ps1).
$env:PYTHONUTF8 = "1"                                  # review texts contain emoji: avoid Windows console (cp1252) crashes
$env:PYTHONWARNINGS = "ignore::FutureWarning"          # scikit-learn deprecation notices only look like errors in PowerShell
try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch {}
if (-not $env:VIRTUAL_ENV) {
    Write-Host "Activate the virtual environment first:  .\venv\Scripts\Activate.ps1" -ForegroundColor Red
    exit 1
}
New-Item -ItemType Directory -Force -Path "docs\run_logs" | Out-Null

$steps = @()
# These need the public Kaggle reviews (data\processed\reviews_split.csv).
if (Test-Path "data\processed\reviews_split.csv") {
    $steps += @("review_baseline", "review_models", "review_daraz_eval")
} else {
    Write-Host "No data\processed\reviews_split.csv (Kaggle file missing): skipping the public-data review experiments." -ForegroundColor Yellow
}
# Served review model uses only the hand-labeled Daraz CSV; seller and product models use synthetic data. Always run.
$steps += @("save_review_model", "weak_supervision", "seller_models", "product_models", "product_image_hash_demo", "graph_analysis", "explain_models", "trust_engine_eval")

foreach ($s in $steps) {
    Write-Host "=== $s ===" -ForegroundColor Cyan
    python "ml\$s.py" 2>&1 | Tee-Object -Variable log
    $log | Out-File -Encoding utf8 "docs\run_logs\$s.txt"   # Tee-Object -FilePath would save UTF-16
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Step failed: $s  (read the message above)" -ForegroundColor Red
        exit 1
    }
}
Write-Host "Models finished. Optional: python ml\review_embeddings.py (needs requirements-embeddings.txt)" -ForegroundColor Green

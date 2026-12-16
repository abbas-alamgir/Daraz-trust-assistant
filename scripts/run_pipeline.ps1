# Data pipeline: synthetic data, EDA, leakage-safe splits (Windows PowerShell).
# Usage, from the project root, with the venv active:   .\scripts\run_pipeline.ps1
# The public Kaggle review file is OPTIONAL here: without data\raw\fake_reviews_dataset.csv the
# review EDA / split steps are skipped and everything else still runs.
$env:PYTHONUTF8 = "1"                                  # review texts contain emoji: avoid Windows console (cp1252) crashes
$env:PYTHONWARNINGS = "ignore::FutureWarning"          # scikit-learn deprecation notices only look like errors in PowerShell
try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch {}
if (-not $env:VIRTUAL_ENV) {
    Write-Host "Activate the virtual environment first:  .\venv\Scripts\Activate.ps1" -ForegroundColor Red
    exit 1
}
New-Item -ItemType Directory -Force -Path "docs\run_logs" | Out-Null

$steps = @("synthetic_sellers", "synthetic_products")
if (Test-Path "data\raw\fake_reviews_dataset.csv") {
    $steps += @("load_public_reviews", "eda_reviews")
} else {
    Write-Host "Kaggle file data\raw\fake_reviews_dataset.csv not found: skipping review EDA and review split." -ForegroundColor Yellow
}
$steps += @("eda_sellers", "eda_products", "make_splits")

foreach ($s in $steps) {
    Write-Host "=== $s ===" -ForegroundColor Cyan
    python "ml\$s.py" 2>&1 | Tee-Object -Variable log
    $log | Out-File -Encoding utf8 "docs\run_logs\$s.txt"   # Tee-Object -FilePath would save UTF-16
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Step failed: $s  (read the message above)" -ForegroundColor Red
        exit 1
    }
}
Write-Host "Pipeline finished. Figures: docs\figures   Logs: docs\run_logs" -ForegroundColor Green

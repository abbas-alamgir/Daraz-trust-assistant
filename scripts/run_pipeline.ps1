# Runs the whole data pipeline in order (Windows PowerShell).
# Usage, from the project root, with the venv active:   .\scripts\run_pipeline.ps1
if (-not $env:VIRTUAL_ENV) {
    Write-Host "Activate the virtual environment first:  .\venv\Scripts\Activate.ps1" -ForegroundColor Red
    exit 1
}
New-Item -ItemType Directory -Force -Path "docs\run_logs" | Out-Null

$steps = @(
    "synthetic_sellers",
    "synthetic_products",
    "load_public_reviews",
    "eda_reviews",
    "eda_sellers",
    "eda_products",
    "make_splits"
)

foreach ($s in $steps) {
    Write-Host "=== $s ===" -ForegroundColor Cyan
    python "ml\$s.py" 2>&1 | Tee-Object -FilePath "docs\run_logs\$s.txt"
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Step failed: $s  (read the message above)" -ForegroundColor Red
        exit 1
    }
}
Write-Host "Pipeline finished. Figures: docs\figures   Logs: docs\run_logs" -ForegroundColor Green

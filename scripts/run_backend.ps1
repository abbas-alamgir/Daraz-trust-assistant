# Starts the API (Windows PowerShell). From the project root, venv active:   .\scripts\run_backend.ps1
# Docs page: http://127.0.0.1:8000/docs
# First it checks that the app can start, so a stale model file gives a clear message instead of a long error.
$check = python -c "import backend.app.main" 2>&1
if ($LASTEXITCODE -ne 0) {
    Write-Host "The server cannot start." -ForegroundColor Red
    Write-Host "If the message below mentions a model file, scikit-learn or '__cinit__', create the models on this computer first:" -ForegroundColor Yellow
    Write-Host "    .\scripts\run_models.ps1      (first time: .\scripts\run_all.ps1)" -ForegroundColor Yellow
    $check | Select-Object -Last 6
    exit 1
}
python -m uvicorn backend.app.main:app --reload

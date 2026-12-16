# Everything in order: data pipeline, models, tests. From the project root, venv active:   .\scripts\run_all.ps1
# Then start the API with   .\scripts\run_backend.ps1
$env:PYTHONUTF8 = "1"                                  # review texts contain emoji: avoid Windows console (cp1252) crashes
$env:PYTHONWARNINGS = "ignore::FutureWarning"          # scikit-learn deprecation notices only look like errors in PowerShell
try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch {}
& "$PSScriptRoot\run_pipeline.ps1"; if ($LASTEXITCODE -ne 0) { exit 1 }
& "$PSScriptRoot\run_models.ps1";   if ($LASTEXITCODE -ne 0) { exit 1 }
& "$PSScriptRoot\run_tests.ps1";    if ($LASTEXITCODE -ne 0) { exit 1 }
Write-Host "All steps passed. Start the API:  .\scripts\run_backend.ps1" -ForegroundColor Green

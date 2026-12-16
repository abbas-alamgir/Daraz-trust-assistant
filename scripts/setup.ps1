# One-time setup (Windows PowerShell). Usage, from the project root:   .\scripts\setup.ps1
# Creates the Python 3.12 virtual environment and installs requirements.txt.
if (-not (Test-Path "venv")) {
    py -3.12 -m venv venv
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Python 3.12 not found. Install it from python.org, then run this again." -ForegroundColor Red
        exit 1
    }
}
& ".\venv\Scripts\python.exe" -m pip install --upgrade pip
& ".\venv\Scripts\python.exe" -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { Write-Host "Install failed: read the message above." -ForegroundColor Red; exit 1 }
Write-Host "Setup done. Next:  .\venv\Scripts\Activate.ps1   then   .\scripts\run_all.ps1" -ForegroundColor Green

# Runs the browser-extension tests (needs Node.js 18+). From the project root:   .\scripts\test_extension.ps1
if (-not (Get-Command node -ErrorAction SilentlyContinue)) {
    Write-Host "Node.js is not installed (https://nodejs.org). Skipping the extension tests." -ForegroundColor Yellow
    exit 0
}
Push-Location extension
if (-not (Test-Path "node_modules")) { npm install }
npm test
$code = $LASTEXITCODE
Pop-Location
exit $code

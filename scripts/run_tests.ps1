# Runs the backend tests (Windows PowerShell). From the project root, venv active:   .\scripts\run_tests.ps1
python -m pytest backend/tests -q
exit $LASTEXITCODE

# One-time environment setup (run from the project root in PowerShell)
#   powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
$ErrorActionPreference = "Stop"
if (-not (Test-Path ".venv")) { python -m venv .venv }
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e .
if (-not (Test-Path ".env")) { Copy-Item .env.example .env; Write-Host "created .env - fill in credentials" }
Write-Host "done. try:  .\.venv\Scripts\lr-verify.exe --help"

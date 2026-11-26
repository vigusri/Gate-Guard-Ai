$ErrorActionPreference = "Stop"

if (-not (Test-Path ".venv")) {
    python -m venv .venv
}

.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) {
    throw "Failed to upgrade pip"
}

pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) {
    throw "Failed to install requirements"
}

Write-Host "Setup complete. Run: .\scripts\run.ps1"

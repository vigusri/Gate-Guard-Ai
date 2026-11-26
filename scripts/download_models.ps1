$ErrorActionPreference = "Stop"

if (-not (Test-Path ".venv")) {
    Write-Host "Virtual environment not found. Run .\scripts\setup.ps1 first."
    exit 1
}

.\.venv\Scripts\Activate.ps1
python download_models.py
if ($LASTEXITCODE -ne 0) {
    throw "Model download failed"
}

Write-Host "Model download complete. You can now run .\scripts\run.ps1"

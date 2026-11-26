@echo off
if not exist .venv (
  echo Virtual environment not found. Run scripts\setup.bat first.
  exit /b 1
)
call .venv\Scripts\activate.bat
python download_models.py
if errorlevel 1 exit /b 1
echo Model download complete. You can now run scripts\run.bat

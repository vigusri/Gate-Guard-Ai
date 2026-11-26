@echo off
if not exist .venv (
  echo Virtual environment not found. Run scripts\setup.bat first.
  exit /b 1
)
call .venv\Scripts\activate.bat
python build_embeddings.py

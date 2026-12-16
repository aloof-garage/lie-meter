@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\activate.bat (
  echo Not installed yet - running install.bat first...
  call install.bat
)
call .venv\Scripts\activate.bat
python -m app.main
if errorlevel 1 pause

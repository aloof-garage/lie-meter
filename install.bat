@echo off
setlocal
cd /d "%~dp0"
echo ==============================================
echo  HOW GOOD ARE YOU AT LYING?  -  installer
echo ==============================================

set PY=
for %%V in (3.12 3.11 3.10) do (
  if not defined PY ( py -%%V -c "import sys" >nul 2>&1 && set PY=py -%%V )
)
if not defined PY (
  echo Python 3.10, 3.11 or 3.12 was not found. Install one from https://www.python.org/downloads/
  echo ^(tick "Add python.exe to PATH"^), then run this file again.
  pause & exit /b 1
)
echo Using: %PY%

if not exist .venv (
  %PY% -m venv .venv || ( echo Could not create virtual environment & pause & exit /b 1 )
)
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip || goto :fail

echo.
echo [1/3] Installing PyTorch (CPU build)...
python -m pip install torch==2.4.1 torchaudio==2.4.1 --index-url https://download.pytorch.org/whl/cpu || goto :fail

echo.
echo [2/3] Installing remaining packages...
python -m pip install -r requirements.txt || goto :fail

echo.
echo [3/3] Downloading and verifying pretrained models (one time)...
python -m app.setup_models || goto :fail

echo.
echo Done. Start the app with run.bat
pause
exit /b 0

:fail
echo.
echo Installation failed - see the messages above. Re-running install.bat retries safely.
pause
exit /b 1

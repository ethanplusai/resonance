@echo off
setlocal
set "PYTHONUTF8=1"
set "R=%LOCALAPPDATA%\Resonance"
if not exist "%R%\.venv\Scripts\resonance-studio.exe" (
  echo Install Resonance first using the Windows instructions in README.md.
  pause
  exit /b 1
)
cd /d "%R%" || exit /b 1
"%R%\.venv\Scripts\resonance-studio.exe" --models "%R%\models"
if errorlevel 1 pause

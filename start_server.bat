@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Run setup_once.bat once first.
  pause
  exit /b 1
)
if not exist "node_modules" (
  echo Run setup_once.bat once first.
  pause
  exit /b 1
)
npm start
pause

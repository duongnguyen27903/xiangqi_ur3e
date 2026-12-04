@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" goto missing
if not exist "config\a0_commissioning.yaml" copy "config\a0_commissioning.example.yaml" "config\a0_commissioning.yaml" >nul
if "%~1"=="" goto menu
set "MODE=%~1"
goto run
:menu
echo A0 commissioning - close all other robot control clients first.
echo 1. Read-only connection and A0 target preview
echo 2. Save current safe Cartesian Home (no movement)
echo 3. Supervised REAL A0 hover test
choice /c 123 /n /m "Select 1/2/3: "
if errorlevel 3 (
  set "MODE=run"
  goto run
)
if errorlevel 2 (
  set "MODE=teach-home"
  goto run
)
set "MODE=preview"
:run
".venv\Scripts\python.exe" -m robot_controller.test_a0_motion %MODE%
set "RC=%errorlevel%"
pause
exit /b %RC%
:missing
echo Run setup_once.bat first.
pause
exit /b 1

@echo off
setlocal
set "PYTHONUTF8=1"
cd /d "%~dp0"
echo V7.33 - Supervised game bridge (commissioned route required)
if not exist "config\project_datum.json" goto missing
if not exist "ui\image_viewer.js" goto missing
if not exist "ui\dashboard.css" goto missing
if not exist "config\gripper_ui_presets.json" goto missing
if not exist "config\grasp_profile_defaults.json" goto missing
if not exist "tests\fixtures\v727\taught.json" goto missing
if not exist "tests\fixtures\v727\last_preview.json" goto missing
if not exist ".setup_v7_complete" goto missing
if not exist ".venv\Scripts\python.exe" goto missing
if not exist "node_modules\express\package.json" goto missing
".venv\Scripts\python.exe" -c "from robot_controller.piece_spec import PIECE_DIAMETER_MM; from robot_controller.hardware_cycle import HardwareCycle; from robot_controller.game_cycle import execute_game_move; from robot_controller.supervised_game import SupervisedGameBridge; from robot_controller.cycle_preflight import review, feedback_after_move; from vision.project_datum import reference_z_mm; assert reference_z_mm() == 5.75; from vision.contact_reference import fit_contact_reference; from robot_controller.live_grasp_evidence import capture; from robot_controller.alternative_preview import AlternativePlanner; from robot_controller.offline_planner import Planner; from robot_controller.adaptive_motion import choose_route; from robot_controller.adaptive_board_test import AdaptiveBoardTest; from robot_controller.adaptive_corner_test import AdaptiveCornerTest; import serial; from robot_controller.gripper_session import GripperSession; from robot_controller.pick_place import PickPlace; from robot_controller.cycle_preview import begin, advance; from robot_controller.grasp_verification import classify; from robot_controller.precision_preview import PrecisionPreview; from vision.dashboard_camera import camera_health, locked_camera_view" || goto missing
".venv\Scripts\python.exe" prepare_models.py || goto missing
rem RTDEControl only opens on explicit supervised motion actions in local UI.
start "V7 Game Server" "%~dp0start_server.bat"
timeout /t 2 /nobreak >nul
start "V7 Single Camera Workbench" "%~dp0start_vision.bat"
start "" "http://localhost:3000"
start "" "http://localhost:7860"
echo V7: one camera in the shared observation panel. Use top navigation for calibration, robot, gripper and preview. Game tasks require local confirmation and a commissioned route authority.
echo Close server and vision consoles to stop.
pause
exit /b 0
:missing
echo Run setup_once.bat first.
pause
exit /b 1

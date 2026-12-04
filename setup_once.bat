@echo off
setlocal
set "PYTHONUTF8=1"
cd /d "%~dp0"
echo V7.33 - Supervised game bridge (commissioned route required)
echo Xiangqi UR3e V7 - one-time setup (Python 3.12 x64 and Node.js LTS required)
if not exist "config\project_datum.json" goto fail
if not exist "ui\image_viewer.js" goto fail
if not exist "ui\dashboard.css" goto fail
if not exist "config\gripper_ui_presets.json" goto fail
if not exist "config\grasp_profile_defaults.json" goto fail
if not exist "tests\fixtures\v727\taught.json" goto fail
if not exist "tests\fixtures\v727\last_preview.json" goto fail
where node >nul 2>&1 || goto fail
where npm >nul 2>&1 || goto fail
if not exist ".venv\Scripts\python.exe" (
  py -3.12 -m venv .venv || goto fail
)
set "PY=.venv\Scripts\python.exe"
"%PY%" -c "import sys,struct; assert sys.version_info[:2]==(3,12) and struct.calcsize('P')==8" || goto fail
"%PY%" prepare_models.py || goto fail
"%PY%" -m pip install --upgrade pip || goto fail
"%PY%" -m pip install -r requirements-v7.txt || goto fail
"%PY%" -m pip install -r requirements-planner.txt || goto fail
call npm ci --no-audit --no-fund || goto fail
if not exist ".env" copy ".env.example" ".env" >nul
if not exist "robot_controller\.env.robot" copy "robot_controller\.env.robot.example" "robot_controller\.env.robot" >nul
"%PY%" -c "import cv2,numpy,pandas,onnxruntime,gradio,rtde_receive,rtde_control,ultralytics,yaml,scipy; from robot_controller.piece_spec import PIECE_DIAMETER_MM; from robot_controller.hardware_cycle import HardwareCycle; from robot_controller.game_cycle import execute_game_move; from robot_controller.supervised_game import SupervisedGameBridge; from robot_controller.cycle_preflight import review, feedback_after_move; from vision.project_datum import reference_z_mm; assert reference_z_mm() == 5.75; from vision.contact_reference import fit_contact_reference; from robot_controller.live_grasp_evidence import capture; from robot_controller.alternative_preview import AlternativePlanner; from robot_controller.offline_planner import Planner; from robot_controller.adaptive_motion import choose_route; from robot_controller.adaptive_board_test import AdaptiveBoardTest; from robot_controller.adaptive_corner_test import AdaptiveCornerTest; import serial; from robot_controller.gripper_session import GripperSession; from robot_controller.pick_place import PickPlace; from robot_controller.cycle_preview import begin, advance; from robot_controller.grasp_verification import classify; from robot_controller.precision_preview import PrecisionPreview; from vision.dashboard_camera import camera_health, locked_camera_view" || goto fail
if not exist "onnx\pose\4_v6-0301.onnx" goto fail
if not exist "onnx\layout_recognition\nano_v3-0319.onnx" goto fail
if not exist "models\xiangqi_piece_yolo.pt" goto fail
call npm run check || goto fail
echo Dependencies and syntax checks completed. No physical validation performed. Start run_all.bat.
> .setup_v7_complete echo OK
pause
exit /b 0
:fail
echo Setup failed. Check model files and errors above; Python 3.12 x64 and Node.js LTS required.
if exist .setup_v7_complete del .setup_v7_complete
pause
exit /b 1

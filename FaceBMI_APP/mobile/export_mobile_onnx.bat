@echo off
setlocal
cd /d "%~dp0"

set "APP_PYTHON=.venv\Scripts\python.exe"
if not exist "%APP_PYTHON%" (
    echo [ERROR] Run setup_pc.bat first.
    pause
    exit /b 1
)

if not exist "best_inference.pt" (
    "%APP_PYTHON%" export_inference_model.py
    if errorlevel 1 goto :failed
)

"%APP_PYTHON%" -m pip install -r requirements-mobile-export.txt
if errorlevel 1 goto :failed
"%APP_PYTHON%" export_mobile_onnx.py
if errorlevel 1 goto :failed

echo Mobile BMI model created in mobile\bmi_resnet101_eca.onnx
pause
exit /b 0

:failed
echo [ERROR] ONNX export failed.
pause
exit /b 1

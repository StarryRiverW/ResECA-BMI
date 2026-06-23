@echo off
setlocal
cd /d "%~dp0"

set "APP_PYTHON=.venv\Scripts\python.exe"

if not exist "%APP_PYTHON%" (
    echo [ERROR] The project environment was not found.
    echo Run setup_pc.bat first, then run this file again.
    pause
    exit /b 1
)

"%APP_PYTHON%" -c "import PySide6, torch, torchvision, facenet_pytorch, PIL, numpy" >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Project dependencies are incomplete.
    echo Run setup_pc.bat to install or repair them.
    pause
    exit /b 1
)

"%APP_PYTHON%" bmi_app.py
if errorlevel 1 (
    echo.
    echo [ERROR] FaceBMI exited with an error. See the message above.
    pause
    exit /b 1
)

endlocal

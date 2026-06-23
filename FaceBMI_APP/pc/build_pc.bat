@echo off
setlocal
cd /d "%~dp0"

set "APP_PYTHON=.venv\Scripts\python.exe"

if not exist "%APP_PYTHON%" (
    echo [ERROR] The project environment was not found.
    echo Run setup_pc.bat first.
    pause
    exit /b 1
)

if not exist "best.pt" (
    echo [ERROR] best.pt was not found in the project folder.
    pause
    exit /b 1
)

if exist "release\FaceBMI" (
    echo [ERROR] release\FaceBMI already exists.
    echo Rename or remove that folder before creating another build.
    pause
    exit /b 1
)

echo [1/3] Preparing the inference-only model...
if not exist "best_inference.pt" (
    "%APP_PYTHON%" export_inference_model.py
    if errorlevel 1 goto :failed
) else (
    echo Reusing best_inference.pt
)

echo [2/3] Installing the packaging tool...
"%APP_PYTHON%" -m pip install -r requirements-build.txt
if errorlevel 1 goto :failed

echo [3/3] Building FaceBMI. This can take several minutes...
"%APP_PYTHON%" -m PyInstaller --distpath release --workpath build FaceBMI.spec
if errorlevel 1 goto :failed

echo.
echo Build completed: release\FaceBMI\FaceBMI.exe
echo Keep the entire FaceBMI folder together when copying it to another PC.
pause
exit /b 0

:failed
echo.
echo [ERROR] Build failed. Review the message above.
pause
exit /b 1

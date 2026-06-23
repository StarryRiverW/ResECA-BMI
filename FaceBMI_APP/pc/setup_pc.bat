@echo off
setlocal
cd /d "%~dp0"

echo [1/3] Checking for Python 3.11...
py -3.11 --version >nul 2>&1
if errorlevel 1 (
    echo.
    echo [ERROR] Python 3.11 was not found.
    echo Install 64-bit Python 3.11 from https://www.python.org/downloads/
    echo Make sure the Python Launcher is selected during installation.
    echo Your current Python 3.13 environment is not used by this project.
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo [2/3] Creating the project environment...
    py -3.11 -m venv .venv
    if errorlevel 1 goto :failed
) else (
    echo [2/3] Reusing the existing project environment...
)

echo [3/3] Installing project dependencies. This may take several minutes...
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto :failed
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto :failed

echo.
echo Setup completed successfully. Starting FaceBMI...
call run_pc.bat
exit /b %ERRORLEVEL%

:failed
echo.
echo [ERROR] Setup failed. Review the pip error above.
pause
exit /b 1

@echo off
setlocal
cd /d "%~dp0"

if not exist "release\FaceBMI\FaceBMI.exe" (
    echo [ERROR] The packaged application was not found.
    echo Run build_pc.bat first.
    pause
    exit /b 1
)

chcp 65001 >nul
set "ISCC=E:\安装\Inno Setup 6\ISCC.exe"
if not exist "%ISCC%" set "ISCC=%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe"
if not exist "%ISCC%" set "ISCC=%ProgramFiles%\Inno Setup 6\ISCC.exe"
if not exist "%ISCC%" (
    echo [ERROR] Inno Setup 6 was not found.
    echo Install it from https://jrsoftware.org/isdl.php
    pause
    exit /b 1
)

"%ISCC%" FaceBMI.iss
if errorlevel 1 (
    echo [ERROR] Installer build failed.
    pause
    exit /b 1
)

echo.
echo Installer completed in release\installer
pause
endlocal

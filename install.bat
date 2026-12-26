@echo off
rem Double-click to install Socratide (creates .venv here and installs requirements).
rem Safe to run again: it repairs or updates the existing environment.
setlocal
cd /d "%~dp0"
title Install Socratide

set "PY="
py -3 -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul && set "PY=py -3"
if not defined PY python -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul && set "PY=python"
if not defined PY (
    echo.
    echo  Python 3.10 or newer was not found on this computer.
    echo  1. Download it from https://www.python.org/downloads/
    echo  2. In the installer, tick "Add python.exe to PATH".
    echo  3. Run install.bat again.
    echo.
    start "" "https://www.python.org/downloads/"
    pause
    exit /b 1
)

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -c "import sys" >nul 2>nul || rmdir /s /q ".venv"
)
if not exist ".venv\Scripts\python.exe" (
    echo Creating the virtual environment in .venv ...
    %PY% -m venv .venv
    if errorlevel 1 goto :fail
)

echo Installing requirements. This can take a few minutes the first time (needs internet)...
".venv\Scripts\python.exe" -m pip install --upgrade pip --disable-pip-version-check -q
".venv\Scripts\python.exe" -m pip install -r requirements.txt --disable-pip-version-check
if errorlevel 1 goto :fail

echo.
echo  Installed. Double-click run.bat to start Socratide.
echo.
if not "%~1"=="--quiet" pause
exit /b 0

:fail
echo.
echo  Installation failed. Check your internet connection and try again.
echo  If the error mentions "Long Path", move this folder somewhere shorter, for example C:\projects\
echo.
if not "%~1"=="--quiet" pause
exit /b 1

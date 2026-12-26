@echo off
setlocal
cd /d "%~dp0"
title Socratide (menu)

set "PY="
where py >nul 2>&1 && set "PY=py"
if not defined PY where python >nul 2>&1 && set "PY=python"
if not defined PY (
    echo Python was not found. Install Python 3.9 or newer from https://www.python.org/downloads/
    echo and tick "Add python.exe to PATH" in the installer.
    pause
    exit /b 1
)

:menu
echo.
echo  Socratide
echo  ---------------
echo   1. Web page (opens in your browser)
echo   2. Chat in this window
echo   3. Demo
echo   4. Run the tests
echo   5. Show retrieval scores
echo   6. Quit
echo.
set "choice="
set /p "choice=Choose 1-6: "
if "%choice%"=="1" goto web
if "%choice%"=="2" goto chat
if "%choice%"=="3" goto demo
if "%choice%"=="4" goto tests
if "%choice%"=="5" goto eval
if "%choice%"=="6" exit /b 0
echo Please type a number from 1 to 6.
goto menu

:web
start "" http://127.0.0.1:8000/
echo Close this window or press Ctrl+C to stop the tutor.
%PY% socratide.py serve
goto menu

:chat
%PY% socratide.py chat
goto menu

:demo
%PY% socratide.py demo
pause
goto menu

:tests
%PY% -m unittest test_socratide
pause
goto menu

:eval
%PY% socratide.py eval
pause
goto menu

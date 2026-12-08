@echo off
setlocal
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" scripts\install_textures.py --gui
    if errorlevel 1 pause
    exit /b %errorlevel%
)

where py >nul 2>&1
if %errorlevel%==0 (
    set "PY_CMD=py -3"
) else (
    where python >nul 2>&1
    if errorlevel 1 (
        echo Python 3.10 or newer is required to run the installer.
        echo Install Python from https://www.python.org/downloads/ and re-run this file.
        pause
        exit /b 1
    )
    set "PY_CMD=python"
)

echo Creating repo-local environment for the installer...
%PY_CMD% -m venv .venv
if errorlevel 1 (
    echo Failed to create .venv environment.
    pause
    exit /b 1
)

".venv\Scripts\python.exe" -m pip install --quiet --cache-dir .cache\pip -r requirements.txt
if errorlevel 1 (
    echo Failed to install dependencies from requirements.txt.
    pause
    exit /b 1
)

".venv\Scripts\python.exe" scripts\install_textures.py --gui
if errorlevel 1 pause
exit /b %errorlevel%

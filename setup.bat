@echo off
title MaskGuard setup
cd /d "%~dp0"
echo.
echo  MaskGuard setup - this takes 1-3 minutes the first time.
echo.
where python >nul 2>nul || (echo  Python was not found. Install it from https://www.python.org/downloads/ and tick "Add python.exe to PATH". & pause & exit /b 1)
if not exist ".venv\Scripts\python.exe" (
  echo  [1/2] Creating a private Python environment in .venv ...
  python -m venv .venv || (echo  Could not create the environment. & pause & exit /b 1)
)
echo  [2/2] Installing packages ...
".venv\Scripts\python.exe" -m pip install --upgrade pip --quiet
".venv\Scripts\python.exe" -m pip install -r requirements.txt --quiet || (echo  Installing packages failed. Check your internet connection and run setup.bat again. & pause & exit /b 1)
echo.
echo  Done! Double-click start.bat to open MaskGuard.
echo.
pause

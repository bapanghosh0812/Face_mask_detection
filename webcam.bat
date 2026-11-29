@echo off
title MaskGuard camera
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" call setup.bat
".venv\Scripts\python.exe" -m maskguard webcam %*
pause

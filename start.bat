@echo off
title MaskGuard
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo  First run: setting things up ...
  call setup.bat
)
".venv\Scripts\python.exe" -m maskguard serve %*
pause

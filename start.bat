@echo off
title RoadTwin-GAN Launcher
echo ===============================================================
echo   Starting RoadTwin-GAN (Frontend + Backend) ...
echo ===============================================================
cd /d "%~dp0"

if exist "backend\.venv\Scripts\python.exe" (
    "backend\.venv\Scripts\python.exe" run.py
) else if exist "venv\Scripts\python.exe" (
    "venv\Scripts\python.exe" run.py
) else (
    python run.py
)

pause

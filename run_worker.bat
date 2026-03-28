@echo off
if exist myenv\Scripts\huey_consumer.exe (
    set VENV_PATH=myenv
) else if exist venv\Scripts\huey_consumer.exe (
    set VENV_PATH=venv
) else (
    echo Error: Virtual environment not found.
    pause
    exit /b
)

:: Ensure current directory is in PYTHONPATH so Huey can find tasks.py
set PYTHONPATH=%CD%;%PYTHONPATH%

echo Starting Huey Consumer using %VENV_PATH%...
%VENV_PATH%\Scripts\huey_consumer.exe tasks.huey
pause

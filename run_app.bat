@echo off
if exist myenv\Scripts\streamlit.exe (
    set VENV_PATH=myenv
) else if exist venv\Scripts\streamlit.exe (
    set VENV_PATH=venv
) else (
    echo Error: Virtual environment not found.
    pause
    exit /b
)

echo Starting Streamlit App using %VENV_PATH%...
%VENV_PATH%\Scripts\streamlit.exe run app.py
pause

@echo off
setlocal
cd /d "%~dp0"
set "DIGIT_PYTHON=%~dp0.venv\Scripts\python.exe"
if not exist "%DIGIT_PYTHON%" set "DIGIT_PYTHON=%LOCALAPPDATA%\DigitsFinalProject\runtime\Scripts\python.exe"
if not exist "%DIGIT_PYTHON%" (
    echo Create the .venv environment using the instructions in README.md.
    pause
    exit /b 1
)
"%DIGIT_PYTHON%" -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
if errorlevel 1 pause

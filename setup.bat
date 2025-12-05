@echo off
REM Windows setup script for Dialogue Chatbot API

echo.
echo ========================================
echo Dialogue Chatbot API Setup
echo ========================================
echo.

REM Check Python
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo Error: Python is not installed
    pause
    exit /b 1
)

echo Python found
echo.

REM Install requirements
echo Installing dependencies...
pip install -r requirements.txt -q

if %errorlevel% neq 0 (
    echo Error: Failed to install requirements
    pause
    exit /b 1
)

echo Dependencies installed
echo.

REM Generate visualizations
echo Generating project visualizations...
python dashboard.py

echo.
echo ========================================
echo Setup Complete!
echo ========================================
echo.
echo To start the API server, run:
echo    python api.py
echo.
echo Then open: http://localhost:5000
echo.
echo API Documentation:
echo    http://localhost:5000/api/docs
echo.
echo ========================================
echo.
pause

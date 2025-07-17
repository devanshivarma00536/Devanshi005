@echo off
echo Starting Fake Review Detection & Generation App...

REM Check if Python is installed
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo Python is not installed or not in PATH. Please install Python 3.8 or higher.
    pause
    exit /b 1
)

echo Installing required packages...
pip install -r requirements.txt

echo Installing additional packages...
pip install plotly

echo Starting Streamlit application...
streamlit run app.py

echo.
echo Application started!
echo - Streamlit application running at: http://localhost:8501
echo.
echo Note: Keep this window open while using the application.
echo Press Ctrl+C in the Streamlit window to stop the application.

pause

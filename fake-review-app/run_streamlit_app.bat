@echo off
echo Starting Fake Review Detection and Generation Streamlit Application...

cd streamlit_app

echo.
echo Step 1: Setting up Python virtual environment...
if not exist venv (
    python -m venv venv
)

echo.
echo Step 2: Activating virtual environment and installing dependencies...
call venv\Scripts\activate
pip install -r requirements.txt

echo.
echo Step 3: Starting Streamlit application...
streamlit run app.py

pause

@echo off
cd /d "%~dp0"
echo Installing libraries (first time only)...
python -m pip install -r requirements.txt
echo.
echo Starting DIP Studio at http://127.0.0.1:5000
python app.py
pause

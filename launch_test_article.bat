@echo off
title Fake News Robustness - Test Article Launcher
echo ======================================================================
echo  Launching Fake News Robustness Framework: Test a News Article
echo ======================================================================
echo.

cd /d "C:\Users\Hp\.gemini\antigravity\scratch\fake_news_robustness"

netstat -ano | findstr :5000 | findstr LISTENING >nul
if %errorlevel% equ 0 (
    echo [OK] Flask web server is already running on port 5000.
) else (
    echo [INFO] Starting Flask web server in the background...
    start /min "FakeNewsServer" "C:\Users\Hp\AppData\Local\Python\pythoncore-3.14-64\python.exe" app.py
    timeout /t 2 /nobreak >nul
)

echo [INFO] Opening Test a News Article in your default browser...
start "" "http://localhost:5000/test-article"

echo [DONE] Dashboard launched at http://localhost:5000/test-article
timeout /t 3 >nul

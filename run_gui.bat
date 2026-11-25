@echo off
setlocal
cd /d "%~dp0"
set "PY_EXE=C:\Users\Hp\AppData\Local\Python\pythoncore-3.14-64\python.exe"
if not exist "%PY_EXE%" (
    set "PY_EXE=python"
)
echo ================================================================================
echo  Starting Fake News Robustness Research Dashboard (R0 to R3)
echo  Local URLs:
echo    - http://localhost:5000
echo    - http://127.0.0.1:5000
echo ================================================================================
start "" cmd /c "timeout /t 2 /nobreak >nul & start http://localhost:5000"
"%PY_EXE%" app.py
pause

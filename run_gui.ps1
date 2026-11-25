$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $projectRoot

$pyExe = "C:\Users\Hp\AppData\Local\Python\pythoncore-3.14-64\python.exe"
if (-not (Test-Path $pyExe)) {
    $pyExe = "python"
}

Write-Host "================================================================================" -ForegroundColor Cyan
Write-Host " Starting Fake News Robustness Research Dashboard" -ForegroundColor Green
Write-Host " Local URL: http://127.0.0.1:5000" -ForegroundColor Yellow
Write-Host "================================================================================" -ForegroundColor Cyan

& $pyExe app.py

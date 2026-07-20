@echo off
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0start-lan.ps1" %*
set "cubeExitCode=%ERRORLEVEL%"
if not "%cubeExitCode%"=="0" pause
endlocal & exit /b %cubeExitCode%

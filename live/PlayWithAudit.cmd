@echo off
setlocal
cd /d "%~dp0.." || exit /b 1
".venv\Scripts\python.exe" -B -m live.play --audit --plan-route
set "result=%errorlevel%"
if "%result%"=="0" echo Decision logs are in "%LOCALAPPDATA%\SpireSlayer\observer"
pause
exit /b %result%

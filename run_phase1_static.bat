@echo off
setlocal EnableExtensions
cd /d "%~dp0"

set "OPEN_BROWSER=1"
if /I "%~1"=="--no-browser" set "OPEN_BROWSER=0"
if /I "%~2"=="--no-browser" set "OPEN_BROWSER=0"

set "PY_EXE="
if exist ".venv\Scripts\python.exe" set "PY_EXE=.venv\Scripts\python.exe"
if not defined PY_EXE (
    where python >nul 2>&1 && set "PY_EXE=python"
)
if not defined PY_EXE (
    where py >nul 2>&1 && set "PY_EXE=py -3"
)

if not defined PY_EXE (
    echo [INFO] Python not found. Opening static UI directly in default browser...
    start "" "%~dp0docs\index.html"
    exit /b 0
)

echo ==============================================================
echo   TongueScan AI - Stage I Static Research Workspace UI
echo   URL: http://127.0.0.1:8080
echo   Press Ctrl+C to stop the server.
echo ==============================================================

if "%OPEN_BROWSER%"=="1" (
    start "" cmd /c "timeout /t 2 /nobreak >nul && start "" http://127.0.0.1:8080"
)

%PY_EXE% -m http.server 8080 --bind 127.0.0.1 --directory docs
exit /b %ERRORLEVEL%

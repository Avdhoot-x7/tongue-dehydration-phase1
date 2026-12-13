@echo off
setlocal EnableExtensions
cd /d "%~dp0"

set "MODE=full"
set "OPEN_BROWSER=1"
set "RELEASE_BASE=https://github.com/Avdhoot-x7/tongue-dehydration-phase1/releases/download/v1.0.0"

:parse_args
if "%~1"=="" goto after_args
if /I "%~1"=="static" set "MODE=static"
if /I "%~1"=="full" set "MODE=full"
if /I "%~1"=="--no-browser" set "OPEN_BROWSER=0"
shift
goto parse_args
:after_args

if /I "%MODE%"=="static" (
    call "%~dp0run_phase1_static.bat" %*
    exit /b %ERRORLEVEL%
)

set "PY_CMD="
where python >nul 2>&1 && set "PY_CMD=python"
if not defined PY_CMD (
    where py >nul 2>&1 && set "PY_CMD=py -3"
)

if not exist ".venv\Scripts\python.exe" (
    if not defined PY_CMD (
        echo [ERROR] Python 3 is not installed or not on PATH.
        echo Install Python 3.10+ from https://www.python.org/downloads/ and check "Add Python to PATH".
        echo Or double-click run_phase1_static.bat to open the browser-only Stage I UI without Python.
        pause
        exit /b 1
    )
    echo [1/3] Creating local Python virtual environment ^(.venv^)...
    %PY_CMD% -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create .venv.
        pause
        exit /b 1
    )
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    echo [2/3] Installing PyTorch and runtime dependencies...
    where nvidia-smi >nul 2>&1
    if errorlevel 1 (
        echo [INFO] No NVIDIA GPU detected via nvidia-smi. Installing CPU PyTorch...
        ".venv\Scripts\pip.exe" install torch torchvision
    ) else (
        echo [INFO] NVIDIA GPU detected. Installing CUDA 12.6 PyTorch...
        ".venv\Scripts\pip.exe" install torch torchvision --index-url https://download.pytorch.org/whl/cu126
        if errorlevel 1 (
            echo [WARN] CUDA PyTorch install failed, falling back to CPU PyTorch...
            ".venv\Scripts\pip.exe" install torch torchvision
        )
    )
    if exist "requirements-app.txt" (
        ".venv\Scripts\pip.exe" install -r requirements-app.txt
    ) else (
        ".venv\Scripts\pip.exe" install -r requirements.txt
    )
    if errorlevel 1 (
        echo [ERROR] Failed to install dependencies.
        pause
        exit /b 1
    )
)

if not exist "models" mkdir models

if not exist "models\diabetes_best.pt" (
    echo [3/3] Downloading pretrained diabetes_best.pt from GitHub Release v1.0.0...
    ".venv\Scripts\python.exe" -c "import os,requests; r=requests.get('%RELEASE_BASE%/diabetes_best.pt', stream=True, timeout=180); r.raise_for_status(); f=open(r'models\diabetes_best.pt.part','wb'); [f.write(c) for c in r.iter_content(1048576) if c]; f.close(); os.replace(r'models\diabetes_best.pt.part', r'models\diabetes_best.pt')"
    if errorlevel 1 (
        echo [ERROR] Could not download models\diabetes_best.pt. Check your internet connection.
        pause
        exit /b 1
    )
)

if not exist "models\dehydration_best.pt" (
    echo [3/3] Downloading pretrained dehydration_best.pt from GitHub Release v1.0.0...
    ".venv\Scripts\python.exe" -c "import os,requests; r=requests.get('%RELEASE_BASE%/dehydration_best.pt', stream=True, timeout=180); r.raise_for_status(); f=open(r'models\dehydration_best.pt.part','wb'); [f.write(c) for c in r.iter_content(1048576) if c]; f.close(); os.replace(r'models\dehydration_best.pt.part', r'models\dehydration_best.pt')"
    if errorlevel 1 (
        echo [ERROR] Could not download models\dehydration_best.pt. Check your internet connection.
        pause
        exit /b 1
    )
)

echo ==============================================================
echo   TongueScan AI - Full Dual-Model FastAPI Application
echo   Diabetes + Dehydration Detection with Grad-CAM
echo   URL: http://127.0.0.1:8000
echo   Press Ctrl+C to stop the server.
echo ==============================================================

if "%OPEN_BROWSER%"=="1" (
    start "" cmd /c "timeout /t 12 /nobreak >nul && start "" http://127.0.0.1:8000"
)

".venv\Scripts\python.exe" -m uvicorn app.main:app --host 127.0.0.1 --port 8000
exit /b %ERRORLEVEL%

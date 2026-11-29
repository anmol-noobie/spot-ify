@echo off
setlocal
cd /d "%~dp0"

echo [1/5] Checking Python...
where py >nul 2>&1
if errorlevel 1 (
    where python >nul 2>&1
    if errorlevel 1 (
        echo ERROR: Python was not found. Install Python 3.10-3.12 and enable "Add Python to PATH".
        exit /b 1
    )
    set PYTHON=python
) else (
    set PYTHON=py
)

echo [2/5] Creating the virtual environment...
if not exist ".venv\Scripts\python.exe" (
    %PYTHON% -m venv .venv
    if errorlevel 1 (
        echo ERROR: Could not create .venv.
        exit /b 1
    )
)

echo [3/5] Installing dependencies...
call ".venv\Scripts\activate.bat"
python -m pip install --upgrade pip setuptools wheel
python -m pip install "numpy==1.26.4"
python -m pip install -r requirements.txt
if errorlevel 1 (
    echo ERROR: Dependency installation failed.
    exit /b 1
)
where nvidia-smi >nul 2>&1
if errorlevel 1 goto cuda_done
choice /C YN /M "NVIDIA GPU detected. Install CUDA 12.8 PyTorch wheels for GPU training"
if errorlevel 2 goto cuda_done
python -m pip install --upgrade "torch==2.11.0+cu128" "torchvision==0.26.0+cu128" --index-url https://download.pytorch.org/whl/cu128
if errorlevel 1 echo CUDA PyTorch install failed; the CPU-compatible PyTorch remains installed.
:cuda_done

echo [4/5] Creating project folders...
if not exist "dataset\raw" mkdir "dataset\raw"
if not exist "dataset\processed" mkdir "dataset\processed"
if not exist "models" mkdir "models"
if not exist "results" mkdir "results"
if not exist "unused\manual_test_images" mkdir "unused\manual_test_images"

echo [5/5] Running syntax and test checks...
python -m compileall -q config.py preprocessing training application tests main.py
python -m pytest -q
if errorlevel 1 (
    echo ERROR: One or more setup tests failed.
    exit /b 1
)

echo.
echo Setup completed successfully.
echo Run "run.bat" to preprocess, optionally train, evaluate, and launch Spot-ify.
if exist "dataset\raw\PKLot.tar.gz" (
    python -c "import os,sys; sys.exit(0 if os.path.getsize(r'dataset\raw\PKLot.tar.gz') >= 4898276304 else 1)"
    if not errorlevel 1 goto finish
)
choice /C YN /M "Download the official PKLot archive now (~4.6 GB)"
if errorlevel 2 goto finish
where curl.exe >nul 2>&1
if errorlevel 1 (
    echo ERROR: curl.exe is unavailable. Download this file manually:
    echo https://www.inf.ufpr.br/vri/databases/PKLot.tar.gz
    echo Save it as dataset\raw\PKLot.tar.gz
    goto finish
)
echo Downloading official PKLot archive. This may take a while...
curl.exe -L --fail --retry 3 --retry-delay 5 --continue-at - --progress-bar -o dataset\raw\PKLot.tar.gz https://www.inf.ufpr.br/vri/databases/PKLot.tar.gz
if errorlevel 1 (
    echo ERROR: Download failed. Rerun setup.bat to resume, or download manually from:
    echo https://www.inf.ufpr.br/vri/databases/PKLot.tar.gz
    exit /b 1
)

:finish
echo.
echo Setup complete. Use run.bat to start the project.
endlocal

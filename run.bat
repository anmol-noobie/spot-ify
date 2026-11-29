@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo The virtual environment was not found. Running setup.bat first...
    call setup.bat
    if errorlevel 1 exit /b 1
)

call ".venv\Scripts\activate.bat"

echo [1/5] Checking dataset...
where /r "dataset\raw" *.xml >nul 2>&1
set HAS_XML=%errorlevel%

if not "%HAS_XML%"=="0" if exist "dataset\raw\PKLot.tar.gz" (
    echo Extracting a date-diverse subset from the official PKLot archive...
    python preprocessing\extract_pklot_subset.py --archive dataset\raw\PKLot.tar.gz --output dataset\raw --limit 100 --per-group 25 --max-groups 12
    if errorlevel 1 (
        echo ERROR: PKLot subset extraction failed. Check that the archive finished downloading.
        exit /b 1
    )
    set HAS_XML=0
)

if "%HAS_XML%"=="0" (
    echo [2/5] Preprocessing dataset...
    python preprocessing\extract_spaces.py --raw dataset\raw --output dataset\processed --limit 100
    if errorlevel 1 (
        echo ERROR: Dataset preprocessing failed.
        exit /b 1
    )
) else (
    echo [2/5] No dataset XML files found. Skipping preprocessing.
)

if exist "dataset\processed\manifest.csv" (
    echo [3/5] Checking trained model...
    if not exist "models\parking_cnn.pth" (
        echo Training the CNN - CUDA when available, otherwise CPU...
        python training\train.py --epochs 12 --batch-size 32
        if errorlevel 1 (
            echo ERROR: Training failed. Check the dataset and manifest.
            exit /b 1
        )
    )
    if not exist "models\space_detector.pth" (
        echo Training automatic parking-space detection from PKLot annotations...
        python training\train_space_detector.py --epochs 30 --batch-size 4
        if errorlevel 1 (
            echo ERROR: Automatic parking-space detection training failed.
            exit /b 1
        )
    )
    echo [4/5] Evaluating model...
    python training\evaluate.py
    if errorlevel 1 (
        echo ERROR: Model evaluation failed.
        exit /b 1
    )
) else (
    echo [3/5] No processed manifest found. Skipping training and evaluation.
    echo [4/5] Skipping evaluation.
)

echo [5/5] Starting Spot-ify...
set APP_PORT=8501
:find_app_port
netstat -ano -p tcp | findstr /R /C:":%APP_PORT% .*LISTENING" >nul
if errorlevel 1 goto start_app
set /a APP_PORT+=1
if %APP_PORT% GTR 8510 (
    echo ERROR: Ports 8501 through 8510 are all in use.
    exit /b 1
)
goto find_app_port

:start_app
echo Opening Spot-ify at http://127.0.0.1:%APP_PORT%
python -m streamlit run application\app.py --server.address=127.0.0.1 --server.port=%APP_PORT%
if errorlevel 1 exit /b 1
endlocal

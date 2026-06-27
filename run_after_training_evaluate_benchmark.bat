@echo off
setlocal
cd /d %~dp0

if exist .venv\Scripts\activate.bat call .venv\Scripts\activate.bat

python src\check_gpu.py
if errorlevel 1 goto :error

REM Evaluasi otomatis mengambil best_checkpoint dari cnn_results\v2_optimized\training_summary.csv
python src\evaluate_models.py --selection best
if errorlevel 1 goto :error

REM Benchmark memakai hasil evaluasi best checkpoint 3 class
python src\benchmark_architectures.py
if errorlevel 1 goto :error

echo.
echo Selesai. Cek folder cnn_results\evaluation dan cnn_results\benchmark_architectures.
goto :end

:error
echo.
echo Terjadi error. Baca pesan di atas untuk detail.
exit /b 1

:end
endlocal

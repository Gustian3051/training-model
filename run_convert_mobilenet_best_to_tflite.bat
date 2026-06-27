@echo off
setlocal
cd /d %~dp0

if exist .venv\Scripts\activate.bat call .venv\Scripts\activate.bat

python src\check_tflite_deps.py
if errorlevel 1 goto :deps_error

REM Otomatis mengambil best checkpoint MobileNetV3-Small dari cnn_results\v2_optimized\training_summary.csv
python src\convert_to_tflite.py --checkpoint auto --model-name mobilenetv3_small --dataset-dir "D:\project\cnn_training\dataset\train"
if errorlevel 1 goto :error

echo.
echo Selesai. Cek folder cnn_results\exported_models.
goto :end

:deps_error
echo.
echo Dependency TFLite belum lengkap. Jalankan:
echo install_tflite_deps.bat
echo atau:
echo python -m pip install -r requirements-tflite.txt
echo Jika error onnx_graphsurgeon, jalankan:
echo python -m pip install onnx_graphsurgeon --extra-index-url https://pypi.ngc.nvidia.com
exit /b 1

:error
echo.
echo Terjadi error saat convert. Baca pesan di atas untuk detail.
exit /b 1

:end
endlocal

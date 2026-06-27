@echo off
setlocal
cd /d %~dp0

if exist .venv\Scripts\activate.bat call .venv\Scripts\activate.bat

python -m pip install --upgrade pip
python -m pip install -r requirements-tflite.txt
if errorlevel 1 goto :error

python src\check_tflite_deps.py
if errorlevel 1 goto :error

echo.
echo Dependency TFLite lengkap.
goto :end

:error
echo.
echo Gagal install/check dependency TFLite. Coba jalankan manual:
echo python -m pip install onnx_graphsurgeon --extra-index-url https://pypi.ngc.nvidia.com
echo python -m pip install -r requirements-tflite.txt
exit /b 1

:end
endlocal

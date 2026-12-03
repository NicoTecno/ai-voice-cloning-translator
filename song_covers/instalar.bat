@echo off
setlocal
cd /d "%~dp0"
echo ========================================
echo   Song Covers - Instalacion del entorno aislado
echo ========================================
echo.
echo Crea song_covers\venv (Python 3.11 + PyTorch CUDA 12.8 + audio-separator[gpu]).
echo NO toca rvc_env, rvc_engine, chatter ni venv del proyecto raiz.
echo.
if exist "venv\Scripts\python.exe" (
    echo El entorno ya existe. Borra song_covers\venv si queres reinstalar.
    pause
    exit /b 0
)
py -3.11 -m venv venv || python -m venv venv || goto :error
venv\Scripts\python.exe -m pip install --upgrade pip || goto :error
venv\Scripts\python.exe -m pip install "audio-separator[gpu]==0.49.1" || goto :error
REM audio-separator arrastra un torch solo-CPU: se reemplaza por el build CUDA 12.8 (RTX 50xx / sm_120)
venv\Scripts\python.exe -m pip install --force-reinstall --no-deps torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu128 || goto :error
REM onnxruntime-gpu 1.23.x es build CUDA 12 (coincide con torch cu128; 1.24+ pide CUDA 13)
venv\Scripts\python.exe -m pip install "onnxruntime-gpu==1.23.2" "setuptools<82" || goto :error
venv\Scripts\python.exe -c "import torch; assert torch.cuda.is_available(), 'CUDA no disponible'; print('OK', torch.__version__, torch.cuda.get_device_name(0))" || goto :error
echo.
echo Instalacion completa. Usa separar.bat
pause
exit /b 0
:error
echo.
echo ERROR durante la instalacion.
pause
exit /b 1

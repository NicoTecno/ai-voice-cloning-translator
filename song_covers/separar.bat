@echo off
setlocal
cd /d "%~dp0"
echo ========================================
echo   Song Covers - 1) Separar stems
echo ========================================
echo.
if not exist "venv\Scripts\python.exe" (
    echo ERROR: No se encontro el entorno "song_covers\venv".
    echo Ejecuta primero instalar.bat
    pause
    exit /b 1
)
echo Canciones de: %~dp0input
echo Resultados en: %~dp0output\^<cancion^>\
echo (la primera vez descarga los modelos a song_covers\models, despues funciona offline)
echo.
venv\Scripts\python.exe separar.py %*
echo.
pause

@echo off
setlocal
cd /d "%~dp0"
echo ========================================
echo   Song Covers - 3) Mezcla final del cover
echo ========================================
echo.
if not exist "venv\Scripts\python.exe" (
    echo ERROR: No se encontro el entorno "song_covers\venv". Ejecuta instalar.bat
    pause
    exit /b 1
)
if not "%~1"=="" (
    venv\Scripts\python.exe mezclar_cover.py %*
    goto :fin
)
dir /b /ad output
echo.
set /p CANCION=Cancion (carpeta en output\): 
set VOZDB=0
set /p VOZDB=Ganancia de la voz en dB [0]: 
venv\Scripts\python.exe mezclar_cover.py "%CANCION%" --voz-db %VOZDB%
:fin
echo.
pause

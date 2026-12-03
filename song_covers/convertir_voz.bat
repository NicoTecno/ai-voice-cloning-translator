@echo off
setlocal
cd /d "%~dp0"
echo ========================================
echo   Song Covers - 2) Convertir voz con RVC
echo ========================================
echo.
if not exist "venv\Scripts\python.exe" (
    echo ERROR: No se encontro el entorno "song_covers\venv". Ejecuta instalar.bat
    pause
    exit /b 1
)
if not "%~1"=="" (
    venv\Scripts\python.exe convertir_voz.py %*
    goto :fin
)
venv\Scripts\python.exe convertir_voz.py --listar
echo.
set /p CANCION=Cancion (carpeta en output\): 
set /p MODELO=Modelo RVC: 
set PITCH=0
set /p PITCH=Pitch en semitonos [0]: 
venv\Scripts\python.exe convertir_voz.py "%CANCION%" --modelo "%MODELO%" --pitch %PITCH%
:fin
echo.
pause

@echo off
echo ========================================
echo   AI Voice Cloning Translator
echo ========================================
echo.

REM Verificar que el entorno virtual existe
if not exist "chatter\Scripts\python.exe" (
    echo ERROR: No se encontro el entorno virtual "chatter".
    echo Seguí los pasos de instalación del README.md
    pause
    exit /b 1
)

REM Verificar VB-Audio Cable
echo Verificando VB-Audio Virtual Cable...
chatter\Scripts\python.exe -c "import sounddevice as sd; devs=[d['name'] for d in sd.query_devices()]; print('OK' if any('CABLE Input' in d for d in devs) else 'NO_CABLE')" 2>nul | find "NO_CABLE" >nul
if %errorlevel% == 0 (
    echo.
    echo ADVERTENCIA: No se detecto VB-Audio Virtual Cable.
    echo Descargalo en: https://vb-audio.com/Cable/
    echo La app se abrira igual pero no habrá salida de audio.
    echo.
    pause
)

echo Iniciando la aplicacion...
echo La interfaz se abrira en tu navegador en http://localhost:7860
echo.
echo Para cerrar la app, cerrá esta ventana o presioná Ctrl+C
echo.

chatter\Scripts\python.exe app.py

pause

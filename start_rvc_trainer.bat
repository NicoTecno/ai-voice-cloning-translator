@echo off
echo ========================================
echo   Entrenador RVC v2 (Applio)
echo ========================================
echo.
echo Se abrira la interfaz de entrenamiento de Applio en tu navegador.
echo.
echo Pasos recomendados para entrenar con tus audios de 2 a 5 min:
echo   1. Coloca tus audios limpios en: datasets\nombre_voz\
echo   2. En Applio anda a la pestana "Train":
echo      - Model Name: ej. messi
echo      - Dataset Path: ..\datasets\messi
echo      - Preprocess -^> Extract (F0: rmvpe) -^> Train (150-300 epochs)
echo   3. Cuando termine, copia el .pth y .index a: rvc_models\messi\
echo      (o nuestra app tambien los detecta en rvc_engine\logs\)
echo.

cd /d "%~dp0rvc_engine"
..\rvc_env\Scripts\python.exe app.py --open

pause

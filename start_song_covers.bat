@echo off
setlocal
cd /d "%~dp0song_covers"
:menu
cls
echo ========================================
echo   AI Song Covers (RVC v2 + Roformer)
echo ========================================
echo.
echo   1. Separar canciones de song_covers\input
echo   2. Convertir voz principal con RVC
echo   3. Mezclar cover final
echo   4. Abrir carpeta output
echo   5. Instalar entorno (solo la primera vez)
echo   0. Salir
echo.
set OPCION=
set /p OPCION=Elegi una opcion: 
if "%OPCION%"=="1" call separar.bat
if "%OPCION%"=="2" call convertir_voz.bat
if "%OPCION%"=="3" call mezclar_cover.bat
if "%OPCION%"=="4" start "" explorer "%~dp0song_covers\output"
if "%OPCION%"=="5" call instalar.bat
if "%OPCION%"=="0" exit /b 0
goto menu

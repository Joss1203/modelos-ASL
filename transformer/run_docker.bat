@echo off


REM Crear directorios
if not exist "data" mkdir data
if not exist "models" mkdir models
if not exist "output" mkdir output

REM Verificar CSV
if not exist "data\dataset_35.csv" (
    echo ERROR: No se encuentra data\dataset_35.csv
    echo Coloca tu archivo CSV en esa ubicacion
    pause
    exit /b 1
)

echo CSV encontrado: data\dataset_35.csv
echo.

REM Construir imagen
echo Construyendo imagen Docker...
docker build -t sign-transformer .

REM Ejecutar
echo.
echo Iniciando entrenamiento...
docker run --rm ^
    -v "%cd%\data:/app/data" ^
    -v "%cd%\models:/app/models" ^
    -v "%cd%\output:/app/output" ^
    sign-transformer

echo.
echo ==============================================
echo PROCESO COMPLETADO
echo ==============================================
echo Resultados en:
echo   - output\training_history.png
echo   - output\confusion_matrix.png
echo   - output\confusion_matrix.csv
echo   - output\results.json
echo   - models\best_model.pt
pause
@echo off
echo ============================================================
echo    TALLER DE IA - LANZADOR DE TABLA DE CLASIFICACION
echo ============================================================
echo.
echo Esto iniciara AMBOS servidores necesarios para la competencia:
echo   1. Servidor Flask (Puerto 5000) - Acepta envios de estudiantes
echo   2. Aplicacion Streamlit (Puerto 8501) - Muestra tabla de clasificacion
echo.
echo IMPORTANTE: Mantén esta ventana abierta durante la competencia!
echo.
pause

echo.
echo Iniciando Servidor Flask...
echo.
start "Servidor Flask Tabla de Clasificacion" cmd /k python leaderboard_server_es.py

timeout /t 3 /nobreak >nul

echo.
echo Iniciando Aplicacion Streamlit...
echo.
start "Visualizacion Streamlit Tabla de Clasificacion" cmd /k "cd deployment && streamlit run app_es.py --server.address 0.0.0.0"

echo.
echo ============================================================
echo Ambos servidores se estan iniciando!
echo.
echo Servidor Flask: Revisa la ventana Flask para tu direccion IP
echo Aplicacion Streamlit: Se abrira en tu navegador automaticamente
echo.
echo Para ver la tabla de clasificacion en la TV:
echo   1. Abre el navegador en http://localhost:8501
echo   2. Haz clic en "Tabla de Clasificacion de la Competencia" en la barra lateral
echo   3. Proyecta tu pantalla
echo.
echo Presiona cualquier tecla para cerrar esta ventana de lanzador...
echo (Los servidores seguiran ejecutandose en sus propias ventanas)
echo ============================================================
pause >nul

@echo off
echo ============================================================
echo    AI WORKSHOP - LEADERBOARD LAUNCHER
echo ============================================================
echo.
echo This will start BOTH servers needed for the competition:
echo   1. Flask Server (Port 5000) - Accepts student submissions
echo   2. Streamlit App (Port 8501) - Displays leaderboard
echo.
echo IMPORTANT: Keep this window open during the competition!
echo.
pause

echo.
echo Starting Flask Server...
echo.
start "Flask Leaderboard Server" cmd /k python leaderboard_server.py

timeout /t 3 /nobreak >nul

echo.
echo Starting Streamlit App...
echo.
start "Streamlit Leaderboard Display" cmd /k "cd deployment && streamlit run app.py --server.address 0.0.0.0"

echo.
echo ============================================================
echo Both servers are starting!
echo.
echo Flask Server: Check the Flask window for your IP address
echo Streamlit App: Will open in your browser automatically
echo.
echo To view leaderboard on TV:
echo   1. Open browser to http://localhost:8501
echo   2. Click "Competition Leaderboard" in sidebar
echo   3. Project your screen
echo.
echo Press any key to close this launcher window...
echo (The servers will keep running in their own windows)
echo ============================================================
pause >nul

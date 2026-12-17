@echo off
cd /d "%~dp0"
echo ============================================
echo   FlashNotes Studio Starting...
echo   PC Browser : http://127.0.0.1:8000
echo   (Close this window or press Ctrl+C to stop)
echo ============================================
start "" cmd /c "timeout /t 2 /nobreak >nul && start http://127.0.0.1:8000"
uv run uvicorn app.main:app --host 0.0.0.0 --port 8000
pause

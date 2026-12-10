@echo off
setlocal
cd /d "%~dp0" || exit /b 1
if not exist ".venv\Scripts\python.exe" (
    echo Python environment missing. Follow the setup steps in README.md.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m uvicorn --version >nul 2>&1 || (
    echo Install the project requirements first.
    pause
    exit /b 1
)
echo Starting Waveprint at http://127.0.0.1:8010/
start "" /b powershell -NoProfile -Command "for ($i=0; $i -lt 30; $i++) { try { $r=Invoke-RestMethod 'http://127.0.0.1:8010/openapi.json' -TimeoutSec 1; if ($r.info.title -eq 'Waveprint') { Start-Process 'http://127.0.0.1:8010/'; exit } } catch {}; Start-Sleep -Seconds 1 }"
".venv\Scripts\python.exe" -m uvicorn app:app --host 127.0.0.1 --port 8010
if errorlevel 1 pause

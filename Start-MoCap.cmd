@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "HF_HOME=%CD%\.cache\huggingface"
set "HF_HUB_OFFLINE=1"
set "HF_HUB_DISABLE_TELEMETRY=1"
set "GRADIO_ANALYTICS_ENABLED=False"
set "GRADIO_TEMP_DIR=%CD%\.cache\gradio"
set "MPLCONFIGDIR=%CD%\.cache\matplotlib"
set "APP_HOST=127.0.0.1"
set "APP_PORT=7860"
set "NO_PROXY=localhost,127.0.0.1,::1"
".venv\Scripts\python.exe" -u demo\app.py
if errorlevel 1 pause

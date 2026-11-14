@echo off
REM Zenmart support assistant: window 1 starts the FastAPI on port 8010, window 2 the Streamlit UI on port 8511
start "Zenmart API" cmd /k "cd /d %~dp0 && uv run uvicorn api:app --port 8010 --app-dir app"
start "Zenmart UI" cmd /k "cd /d %~dp0 && uv run streamlit run app\ui.py --server.port 8511 --server.headless true"

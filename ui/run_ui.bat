@echo off
rem Double-click to open the test UI in your browser (http://localhost:8501).
cd /d "%~dp0.."
".venv\Scripts\python.exe" -m streamlit run ui\app.py

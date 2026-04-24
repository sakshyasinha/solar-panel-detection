@echo off
setlocal

set "ROOT=%~dp0"

if exist "%ROOT%.venv-tf\Scripts\python.exe" (
    "%ROOT%.venv-tf\Scripts\python.exe" -m streamlit run "%ROOT%app.py" %*
    exit /b %errorlevel%
)

if exist "%ROOT%.venv\Scripts\python.exe" (
    "%ROOT%.venv\Scripts\python.exe" -m streamlit run "%ROOT%app.py" %*
    exit /b %errorlevel%
)

echo Could not find a project virtual environment.
echo Expected .venv-tf or .venv in the project root.
exit /b 1
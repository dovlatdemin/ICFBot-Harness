@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "runtime=.venv\Scripts\python.exe"
if exist "%runtime%" goto install
if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" (
    "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" -m venv .venv
) else (
    python -m venv .venv
)
if errorlevel 1 exit /b 1
:install
"%runtime%" -m pip install --disable-pip-version-check -q -r requirements.txt
if errorlevel 1 exit /b 1
if /i "%~1"=="--legacy" goto legacy
"%runtime%" -X utf8 librechat\launch.py %*
exit /b %errorlevel%
:legacy
"%runtime%" -m streamlit run app.py --server.address 127.0.0.1 --server.headless true --browser.gatherUsageStats false
exit /b %errorlevel%


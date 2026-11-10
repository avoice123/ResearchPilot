@echo off
chcp 65001 >nul
setlocal
title ResearchPilot
cd /d "%~dp0"

set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" goto :novenv

if not defined DB_PATH set "DB_PATH=data\results_demo.db"
set "PORT=8501"

"%PY%" -c "import streamlit" 2>nul
if errorlevel 1 goto :nostreamlit

netstat -ano | findstr /r /c:":%PORT% .*LISTENING" >nul
if not errorlevel 1 goto :running

echo [ResearchPilot] 正在启动图形界面 ...
echo   数据库: %DB_PATH%
echo   地址:   http://127.0.0.1:%PORT%
echo   关闭这个窗口即可停止服务。
echo.
if not defined RP_NO_BROWSER start "" /min cmd /c "timeout /t 5 /nobreak >nul & start http://127.0.0.1:%PORT%"
"%PY%" -m streamlit run ui_app.py --server.port %PORT% --server.address 127.0.0.1 --server.headless true --browser.gatherUsageStats false --client.toolbarMode viewer
echo.
echo [ResearchPilot] 服务已退出。如果上面有报错，请截图保存。
pause
exit /b 0

:running
echo [ResearchPilot] 端口 %PORT% 已被占用，可能界面已经在运行，直接打开浏览器。
start "" http://127.0.0.1:%PORT%
timeout /t 3 >nul
exit /b 0

:novenv
echo [ResearchPilot] 没有找到虚拟环境: %PY%
echo 请在本目录打开 PowerShell 依次运行:
echo   python -m venv .venv
echo   .venv\Scripts\python.exe -m pip install -r requirements.txt
pause
exit /b 1

:nostreamlit
echo [ResearchPilot] 虚拟环境里没有安装 streamlit。请在本目录运行:
echo   .venv\Scripts\python.exe -m pip install -r requirements.txt
pause
exit /b 1

@echo off
setlocal
cd /d %~dp0

if not exist .venv (
  py -3 -m venv .venv
)

call .venv\Scripts\python.exe -m pip install --upgrade pip
call .venv\Scripts\python.exe -m pip install -r requirements.txt

if not exist config.yaml (
  copy /Y config.example.yaml config.yaml >nul
  echo 已生成 config.yaml，请先按需修改后再次运行。
  exit /b 0
)

call .venv\Scripts\python.exe proxy.py
endlocal

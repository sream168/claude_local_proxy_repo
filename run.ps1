$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot

if (-not (Test-Path .venv)) {
  py -3 -m venv .venv
}

& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt

if (-not (Test-Path config.yaml)) {
  Copy-Item config.example.yaml config.yaml
  Write-Host '已生成 config.yaml，请先按需修改后再次运行。'
  exit 0
}

& .\.venv\Scripts\python.exe .\proxy.py

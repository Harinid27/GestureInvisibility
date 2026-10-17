@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" main.py %*
) else (
    echo [ERROR] Virtual environment .venv not found.
    echo Please create it first: py -3.11 -m venv .venv
    pause
)

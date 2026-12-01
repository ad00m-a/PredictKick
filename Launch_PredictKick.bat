@echo off
setlocal
cd /d "%~dp0"
set "PY=python"
where python >nul 2>&1
if errorlevel 1 set "PY=py -3"
%PY% -c "import sys" >nul 2>&1
if errorlevel 1 (echo Install Python first. & pause & exit /b 1)
%PY% -c "import streamlit,pandas,numpy,sklearn" >nul 2>&1
if errorlevel 1 (
  %PY% -m pip install -r requirements.txt
  if errorlevel 1 (echo Installation failed. & pause & exit /b 1)
)
if not exist E0.csv (echo Copy your existing E0.csv into this folder first. & pause & exit /b 1)
%PY% -m streamlit run App.py --server.address localhost --server.headless false
pause

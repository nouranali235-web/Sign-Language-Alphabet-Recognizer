@echo off
setlocal
cd /d "%~dp0"
title SignSpell

if not exist .venv (
  call :find_py
  if "%PY%"=="" (
    echo [ERROR] No working Python 3.9+ was found.
    echo Install it from https://www.python.org/downloads/ ^(tick "Add python.exe to PATH"^).
    pause
    exit /b 1
  )
  echo First run: installing libraries ^(one time, needs internet^)...
  %PY% -m venv .venv || goto :fail
  call .venv\Scripts\activate.bat || goto :fail
  python -m pip install --upgrade pip
  python -m pip install -r requirements.txt || goto :fail
) else (
  call .venv\Scripts\activate.bat || goto :fail
)
python signspell.py
pause
exit /b 0

:find_py
set PY=
for %%C in (
  "py -3.12"
  "py -3.11"
  "py -3.10"
  "\"%LOCALAPPDATA%\Programs\Python\Python312\python.exe\""
  "\"%LOCALAPPDATA%\Programs\Python\Python311\python.exe\""
  "\"%LOCALAPPDATA%\Programs\Python\Python310\python.exe\""
  "py -3"
  "python"
) do (
  if not defined PY (
    %%~C -c "import sys; raise SystemExit(0 if (3,10)<=sys.version_info[:2]<=(3,13) else 1)" >nul 2>nul && set PY=%%~C
  )
)
if defined PY exit /b 0
for %%C in ("py -3" "python") do (
  if not defined PY (
    %%~C -c "import sys; raise SystemExit(0 if sys.version_info>=(3,9) else 1)" >nul 2>nul && set PY=%%~C
  )
)
exit /b 0

:fail
echo [ERROR] Installation failed. Check your internet connection.
pause
exit /b 1

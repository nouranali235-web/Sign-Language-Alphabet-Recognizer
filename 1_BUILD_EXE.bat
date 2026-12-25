@echo off
setlocal
cd /d "%~dp0"
title SignSpell - Build Windowed EXE
echo ==================================================
echo   SignSpell - building SignSpell.exe (Desktop GUI)
echo   (uses Python 3.10-3.12, ~3-5 min)
echo ==================================================
echo.

call :find_py
if "%PY%"=="" (
  echo [ERROR] No working Python 3.9+ was found.
  echo Install Python 3.10-3.12 from https://www.python.org/downloads/ and tick "Add python.exe to PATH".
  pause
  exit /b 1
)
echo Using Python: %PY%

echo [1/4] Creating private environment...
%PY% -m venv .venv || goto :fail
call .venv\Scripts\activate.bat || goto :fail

echo [2/4] Installing libraries...
python -m pip install --upgrade pip || goto :fail
python -m pip install -r requirements.txt pyinstaller || goto :fail

echo [3/4] Self-test (checks AI + MediaPipe + GUI)...
python signspell.py selftest || goto :fail

echo [4/4] Building windowed SignSpell.exe ...
pyinstaller --noconfirm --clean --onefile --windowed --name SignSpell ^
  --add-data "assets;assets" ^
  --hidden-import core --hidden-import landmarks --hidden-import gui ^
  --hidden-import PIL._tkinter_finder ^
  --collect-binaries mediapipe --collect-data mediapipe ^
  --collect-submodules sklearn --collect-data sklearn ^
  --exclude-module PyQt5 --exclude-module PyQt6 --exclude-module PySide6 ^
  --exclude-module torch --exclude-module torchvision --exclude-module IPython --exclude-module pytest ^
  --exclude-module jax --exclude-module tensorflow ^
  signspell.py || goto :fail

copy /y dist\SignSpell.exe "%~dp0SignSpell.exe" >nul
echo.
echo ==================================================
echo   DONE!  Double-click SignSpell.exe in this folder.
echo ==================================================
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
echo.
echo [ERROR] Something failed - read the messages above.
pause
exit /b 1

@echo off
cd /d "%~dp0"
echo Installing AI Plays Mario dependencies...
py -3.14 -m pip install --upgrade pip
if errorlevel 1 py -3.13 -m pip install --upgrade pip
if errorlevel 1 goto :failed
py -3.14 -m pip install -r requirements.txt
if errorlevel 1 py -3.13 -m pip install -r requirements.txt
if errorlevel 1 goto :failed
echo.
echo Installation complete. Run start.bat next.
pause
exit /b 0
:failed
echo.
echo Installation failed. Install Python 3.13 or 3.14 and try again.
pause
exit /b 1

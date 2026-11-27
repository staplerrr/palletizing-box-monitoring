@echo off
rem Launcher for the course project panel (box monitoring at the palletizing cell).
rem Double-click this file to open the panel without a console window.
cd /d "%~dp0"
start "" "%~dp0kursach\.venv\Scripts\pythonw.exe" "%~dp0panel.py"
exit /b 0

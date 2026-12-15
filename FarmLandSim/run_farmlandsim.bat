@echo off
setlocal
cd /d "%~dp0"
echo Preparing GIS meshes for FarmLandSim...
python "%~dp0prepare_field.py"
if errorlevel 1 exit /b 1
echo Starting Isaac Sim 6.2...
call "D:\is\_build\windows-x86_64\release\python.bat" "%~dp0farmland_sim.py" %*
exit /b %ERRORLEVEL%

@echo off
setlocal
cd /d "%~dp0"
echo Preparing GIS meshes for FarmLandSim...
python "%~dp0prepare_field.py"
if errorlevel 1 exit /b 1
if not defined ISAACSIM_PYTHON set "ISAACSIM_PYTHON=D:\is\_build\windows-x86_64\release\python.bat"
if not exist "%ISAACSIM_PYTHON%" (
  echo Set ISAACSIM_PYTHON to the python.bat shipped with Isaac Sim 6.2.0
  exit /b 1
)
echo Starting Isaac Sim 6.2...
call "%ISAACSIM_PYTHON%" "%~dp0farmland_sim.py" %*
exit /b %ERRORLEVEL%

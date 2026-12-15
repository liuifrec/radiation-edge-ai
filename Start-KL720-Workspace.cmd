@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\windows\start_radedge_desktop.ps1" %*
if errorlevel 1 (
  echo Workspace launch failed. Check the local Python and data root in docs\WINDOWS_LOCAL_SETUP.md.
  if "%~1"=="" pause
  exit /b 1
)

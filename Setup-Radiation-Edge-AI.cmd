@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\windows\setup_local_npu.ps1" -Launch
if errorlevel 1 (
  echo Setup did not complete. Keep the message above for troubleshooting.
  pause
  exit /b 1
)

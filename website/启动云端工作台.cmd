@echo off
cd /d "%~dp0"
chcp 65001 >nul
where node.exe >nul 2>nul || (echo Please install Node.js 22 or 24. & pause & exit /b 1)
if not exist "node_modules\three\build\three.module.js" (
  call npm.cmd ci --no-audit --no-fund
  if errorlevel 1 (pause & exit /b 1)
)
node scripts/start-cloud.mjs %*
if errorlevel 1 pause

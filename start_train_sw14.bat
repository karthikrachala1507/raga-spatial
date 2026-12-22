@echo off
rem Raga Spatial - teach the pretrained 6-stem model our 14 stems (core\sw14.py).
rem Saves every 250 steps and restarts by itself after a crash.
rem Pause with Ctrl+C; run this file again to continue where it stopped.
call "%~dp0env.bat"
if errorlevel 1 exit /b 1
cd /d "%~dp0backend"
if not exist "%~dp0data\processed\pack12.json" python data_tools\pack_clips.py
set PYTHONIOENCODING=utf-8
set PYTHONUNBUFFERED=1
set RAGA_PACK=pack12
if "%RAGA_RUN_NAME%"=="" set RAGA_RUN_NAME=sw14
if "%RAGA_STEPS%"=="" set RAGA_STEPS=16000
set RAGA_WORKERS=2
set RAGA_COHERENT_PROB=0.6
set RAGA_MASTER_PROB=0.7
set RAGA_ORIGIN_BALANCE=0.5
set RAGA_LOSS_NORM=0.5
set RAGA_ABSENT_W=0.2
set RAGA_DROP_PROB=0.2
set RAGA_TRIES=0
:again
python training\train_sw14.py >> "%~dp0data\logs\sw14_console.txt" 2>&1
if not errorlevel 1 exit /b 0
set /a RAGA_TRIES+=1
if %RAGA_TRIES% GEQ 8 exit /b 1
echo Training stopped, restarting in 60 s >> "%~dp0data\logs\sw14_console.txt"
ping -n 61 127.0.0.1 > nul
goto again

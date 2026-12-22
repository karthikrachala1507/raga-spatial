@echo off
rem Raga Spatial - fine-tune v9: 14 stems (guitar, brass, synth, organ, string section split off).
rem Starts from v8, reads the training clips from one packed file (much faster).
rem Saves after every round of 6000 mixes and restarts by itself after a crash.
rem Pause with Ctrl+C; run this file again to continue from the last round.
call "%~dp0env.bat"
if errorlevel 1 exit /b 1
cd /d "%~dp0backend"
if not exist "%~dp0data\processed\pack12.json" python data_tools\pack_clips.py
set PYTHONIOENCODING=utf-8
set RAGA_PACK=pack12
set RAGA_RUN_NAME=separator_v9
set RAGA_INIT_FROM=separator_v8_best.pt
if "%RAGA_EPOCHS%"=="" set RAGA_EPOCHS=12
set RAGA_LR=0.0004
set RAGA_LR_DECAY=0.84
set RAGA_COHERENT_PROB=0.6
set RAGA_MASTER_PROB=0.7
set RAGA_ORIGIN_BALANCE=0.5
set RAGA_SAVE_EVERY=1
set RAGA_LOSS_NORM=0.5
set RAGA_ABSENT_W=0.2
set RAGA_DROP_PROB=0.2
set RAGA_MIXES=6000
set RAGA_WORKERS=3
set RAGA_TRIES=0
:again
python training\train_separator.py >> "%~dp0data\logs\v9_console.txt" 2>&1
if not errorlevel 1 exit /b 0
set /a RAGA_TRIES+=1
if %RAGA_TRIES% GEQ 5 exit /b 1
echo Training stopped, restarting in 60 s >> "%~dp0data\logs\v9_console.txt"
ping -n 61 127.0.0.1 > nul
goto again

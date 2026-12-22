@echo off
rem Raga Spatial - fine-tune v9: 14 stems (guitar, brass, synth, organ, string section split off).
rem Starts from v8, reads the training clips from one packed file (much faster).
rem Pause with Ctrl+C; run this file again to continue from the last epoch.
call "%~dp0env.bat"
if errorlevel 1 exit /b 1
cd /d "%~dp0backend"
if not exist "%~dp0data\processed\pack12.json" python data_tools\pack_clips.py
set PYTHONIOENCODING=utf-8
set RAGA_PACK=pack12
set RAGA_RUN_NAME=separator_v9
set RAGA_INIT_FROM=separator_v8_best.pt
if "%RAGA_EPOCHS%"=="" set RAGA_EPOCHS=6
set RAGA_LR=0.0004
set RAGA_LR_DECAY=0.7
set RAGA_COHERENT_PROB=0.6
set RAGA_MASTER_PROB=0.7
set RAGA_ORIGIN_BALANCE=0.5
set RAGA_SAVE_EVERY=1
set RAGA_LOSS_NORM=0.5
set RAGA_ABSENT_W=0.2
set RAGA_DROP_PROB=0.2
python training\train_separator.py >> "%~dp0data\logs\v9_console.txt" 2>&1

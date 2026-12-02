@echo off
rem Day 1 on the GPU: auto-label the sampled frames, check them, fine-tune the detector.
rem Double-click to run. Progress goes to logs\*.txt; the window can stay open in the background.
cd /d %~dp0
if not exist logs mkdir logs
set PY=%USERPROFILE%\sports\.venv\Scripts\python.exe
if not exist "%PY%" (
  echo Could not find the sports environment at %PY% > logs\error.txt
  echo Could not find the sports environment at %PY%
  pause
  exit /b 1
)
echo [%time%] checking the GPU
"%PY%" -c "import torch, ultralytics; print('torch', torch.__version__, 'CUDA', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no GPU')" > logs\env.txt 2>&1
type logs\env.txt
echo [%time%] labelling frames with the big model (yolo11x)
"%PY%" claddagh.py label > logs\label.txt 2>&1
type logs\label.txt
"%PY%" claddagh.py review > logs\review.txt 2>&1
echo [%time%] fine-tuning yolo11s on the flag footage (this is the long one)
"%PY%" claddagh.py train > logs\train.txt 2>&1
echo [%time%] done
echo done > logs\done.txt
